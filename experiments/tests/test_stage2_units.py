#!/usr/bin/env python3
"""
Stage 2 Pre-Flight Unit, Gradient-Equivalence & Fairness Verification Suite (`tests/test_stage2_units.py`).

Verifies on CPU (zero GPU required):
  1. `test_s2_1_step_leaf_cache_equivalence_ckpt_and_oom`:
     - Exact `< 1e-6` loss, gradient, and multi-step parameter equivalence of `A_eff_leaf` cache vs.
       uncached `effective_A()` across micro-batches, gradient checkpointing (`use_reentrant=False` & `True`),
       and BF16/FP32 mixed precision, reducing `right_whiten` calls from `M` (or `2M`) per step to `1`.
     - Clean OOM mid-step exception recovery (`_step_A_eff_leaf` & `_step_A_eff_graph` freed with zero drift).
  2. `test_s2_2_causal_interventions_kaiming_and_clip_curves`:
     - `diag_only` (`k=0`): bit-identical `v_sum_cpu` to `vr_fd`, exact `d_in * 4` state bytes, FP64 isometry `< 1e-12`.
     - `vr_fd_shuffled_rho`: identical `gamma0`, `c_ref`, `residual_diag_var_ratio`, and multiset of `d_{<t}`,
       coordinate permutation verified, and exact FP64 surrogate isometry `< 1e-12`.
     - `vr_down_only_adamw`: `down_in` uses `vr_fd` while `attn_in/o_in/mlp_in` use `iso_fd` across both
       `wrap_causal_lm_for_cl` and `reset_continual_model`.
     - `vr_whiten_kaiming_adamw`: deterministic local-generator seeding (zero global RNG side effects) & bounds.
     - `clip_mult in {1.5, 3.0, 5.0, 0.0}` monotonic variance retention on outlier activations.
  3. `test_s2_3_vr_whiten_muon_and_skip_mmlu_mini_rng_invariance`:
     - `vr_whiten_muon` single-variable NS5 optimizer integration with forward right-whitening.
     - Bit-for-bit trajectory invariance (`0.0` drift on `OP/LA/BWT/Fgt/MMLU_5shot/dW_fro`) when toggling
       `--skip-mmlu-mini-traj` in `run_sequence`.
  4. `test_s2_4_surrogate_diag_and_stage2_batch_dry_run`:
     - End-to-end CPU execution of `run_surrogate_fidelity_diagnostics` on synthetic tasks.
     - End-to-end `--dry-run` verification of `run_stage2_batch.py` (17 items across Batches 1..5 + SHA-256 lock).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(EXP_DIR / "tests"))

from lora_layers import (  # noqa: E402
    ContinualLoRALinear,
    begin_adapters_step_cache,
    clear_adapters_step_cache,
    finalize_adapters_step_cache,
    reset_continual_model,
    wrap_causal_lm_for_cl,
)
from optimizers import MUON_FAMILY_METHODS, ContinualOptimizer  # noqa: E402
from plot_utils import METHOD_STYLE  # noqa: E402
from run_experiment import execute_effective_step, method_to_sketch_mode, run_sequence  # noqa: E402
from run_stage2_batch import build_stage2_queue  # noqa: E402
from run_surrogate_fidelity_diag import run_surrogate_fidelity_diagnostics  # noqa: E402
from sketches import StreamSubspaceSketch  # noqa: E402
from test_claims import _DummyTok, _MockCausalLM, _MockOut  # noqa: E402


class _CheckpointedMockCausalLM(_MockCausalLM):
    def __init__(self, vocab: int = 64, d: int = 32, use_reentrant: bool = False):
        super().__init__(vocab=vocab, d=d)
        self.use_reentrant = use_reentrant
        self.is_gradient_checkpointing = True

        orig_layers = self.model.layers
        emb = self.model.embed_tokens

        def _ckpt_forward(input_ids: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False) -> _MockOut:
            h = emb(input_ids) * attention_mask.unsqueeze(-1).float()
            if use_reentrant:
                h = h.requires_grad_(True)
            for blk in orig_layers:
                def _run_blk(inp_h: torch.Tensor, b: nn.Module = blk) -> torch.Tensor:
                    return b(inp_h) * attention_mask.unsqueeze(-1).float()
                h = checkpoint(_run_blk, h, use_reentrant=use_reentrant)
            return _MockOut(last_hidden_state=h)

        self.model.forward = _ckpt_forward  # type: ignore[method-assign]


def _seed_sketches_for_mock(sks: Dict[Any, StreamSubspaceSketch], seed: int = 123) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    for sk in sks.values():
        sk.S_cpu = torch.randn((sk.k, sk.d_in), generator=g, dtype=torch.float32) * 2.0
        sk.v_sum_cpu = torch.sum(sk.S_cpu * sk.S_cpu, dim=0) + torch.rand(sk.d_in, generator=g) * 8.0 + 0.5
        sk.num_tasks = 2
        sk.build_whitener(device=torch.device("cpu"), dtype=torch.float32)


def test_s2_1_step_leaf_cache_equivalence_ckpt_and_oom() -> None:
    tok = _DummyTok()
    examples = [
        {"p_ids": [1, 4, 5, 6], "a_ids": [9 + ((i + j) % 11) for j in range(i + 2)] + [2]}
        for i in range(8)
    ]

    def _run_3_steps(use_cache: bool, ckpt_mode: str = "none") -> tuple[List[float], List[torch.Tensor], int]:
        torch.manual_seed(2026)
        if ckpt_mode == "none":
            m: nn.Module = _MockCausalLM(vocab=64, d=32)
        elif ckpt_mode == "non_reentrant":
            m = _CheckpointedMockCausalLM(vocab=64, d=32, use_reentrant=False)
        else:
            m = _CheckpointedMockCausalLM(vocab=64, d=32, use_reentrant=True)

        ads, sks, _ = wrap_causal_lm_for_cl(m, r=4, alpha=8.0, sketch_k=6, sketch_mode="vr_fd")
        _seed_sketches_for_mock(sks, seed=555)
        for idx, ad in enumerate(ads):
            ad.init_for_task("vr_whiten_adamw", task_idx=2, seed=100 + idx)
            ad.lora_B.data.normal_(0.0, 0.05)
            if not use_cache:
                ad.begin_step_cache = lambda: None  # type: ignore[method-assign]

        # Count unique StreamSubspaceSketch.right_whiten invocations across 3 steps (4 micro-batches each)
        rw_calls = 0
        for sk in sks.values():
            orig_rw = sk.right_whiten

            def _wrapped_rw(a_t: torch.Tensor, _fn=orig_rw) -> torch.Tensor:
                nonlocal rw_calls
                rw_calls += 1
                return _fn(a_t)

            sk.right_whiten = _wrapped_rw  # type: ignore[method-assign]

        opt = ContinualOptimizer(ads, method="vr_whiten_adamw", lr=3e-3, total_steps=10)
        losses: List[float] = []
        for _ in range(3):
            loss_v = execute_effective_step(
                m, ads, opt, examples, tok, micro_bs=2, max_source_len=64, max_target_len=32,
                method="vr_whiten_adamw", task_idx=2, olora_l1=0.0, olora_l2=0.0, ewc_lambda=0.0,
                device=torch.device("cpu"),
            )
            losses.append(loss_v)
            assert all(ad._step_A_eff_leaf is None and ad._step_A_eff_graph is None for ad in ads)

        final_params = [ad.lora_A.detach().clone() for ad in ads] + [ad.lora_B.detach().clone() for ad in ads]
        return losses, final_params, rw_calls

    losses_unc, params_unc, calls_unc = _run_3_steps(use_cache=False, ckpt_mode="none")
    losses_cac, params_cac, calls_cac = _run_3_steps(use_cache=True, ckpt_mode="none")
    losses_ck0, params_ck0, calls_ck0 = _run_3_steps(use_cache=True, ckpt_mode="non_reentrant")
    losses_ck1, params_ck1, calls_ck1 = _run_3_steps(use_cache=True, ckpt_mode="reentrant")

    # 14 adapters x 3 steps = 42 calls with cache vs. 14 x 4 micro-batches x 3 steps = 168 calls without cache!
    assert calls_cac == 42 and calls_ck0 == 42 and calls_ck1 == 42 and calls_unc == 168, (
        f"Unexpected right_whiten call counts: cached={calls_cac}, ck0={calls_ck0}, ck1={calls_ck1}, uncached={calls_unc}"
    )
    for tag, l_cmp, p_cmp in [
        ("std_cached", losses_cac, params_cac),
        ("ckpt_non_reentrant", losses_ck0, params_ck0),
        ("ckpt_reentrant", losses_ck1, params_ck1),
    ]:
        max_l_diff = max(abs(a - b) for a, b in zip(losses_unc, l_cmp))
        max_p_rel = max(
            float(torch.linalg.norm(p1 - p2) / (torch.linalg.norm(p1) + 1e-12))
            for p1, p2 in zip(params_unc, p_cmp)
        )
        assert max_l_diff < 1e-6 and max_p_rel < 1e-6, (
            f"A_eff_leaf mismatch in {tag}: loss_diff={max_l_diff:.2e}, param_rel={max_p_rel:.2e}"
        )

    # Verify BF16 forward activation casting + FP32 parameter gradient equivalence
    sk_bf = StreamSubspaceSketch(d_in=48, k=8, mode="vr_fd")
    sk_bf.S_cpu = torch.randn((8, 48))
    sk_bf.v_sum_cpu = torch.sum(sk_bf.S_cpu ** 2, dim=0) + torch.rand(48) * 4.0 + 0.5
    sk_bf.num_tasks = 1
    sk_bf.build_whitener(device=torch.device("cpu"))

    base_bf = nn.Linear(48, 32, bias=False).to(torch.bfloat16)
    ad1 = ContinualLoRALinear(base_bf, sk_bf, r=4, alpha=8.0)
    ad2 = ContinualLoRALinear(base_bf, sk_bf, r=4, alpha=8.0)
    ad1.init_for_task("vr_whiten_adamw", 1, seed=77)
    ad2.init_for_task("vr_whiten_adamw", 1, seed=77)
    ad1.lora_B.data.normal_(0.0, 0.1)
    ad2.lora_B.data.copy_(ad1.lora_B.data)

    x_mbs = [torch.randn((6, 48), dtype=torch.bfloat16) for _ in range(4)]
    g_mbs = [torch.randn((6, 32), dtype=torch.bfloat16) for _ in range(4)]
    for xb, gb in zip(x_mbs, g_mbs):
        (ad1(xb) * gb).float().sum().backward()

    begin_adapters_step_cache([ad2])
    for xb, gb in zip(x_mbs, g_mbs):
        (ad2(xb) * gb).float().sum().backward()
    finalize_adapters_step_cache([ad2])
    clear_adapters_step_cache([ad2])

    bf_grad_err = float(torch.linalg.norm(ad1.lora_A.grad - ad2.lora_A.grad) / torch.linalg.norm(ad1.lora_A.grad))
    assert bf_grad_err < 1e-6, f"BF16 mixed-precision A_eff_leaf grad mismatch: {bf_grad_err}"

    # Verify mid-step OutOfMemoryError cleanup & retry safety
    torch.manual_seed(2026)
    m_oom = _MockCausalLM(vocab=64, d=32)
    ads_oom, sks_oom, _ = wrap_causal_lm_for_cl(m_oom, r=4, alpha=8.0, sketch_k=6, sketch_mode="vr_fd")
    _seed_sketches_for_mock(sks_oom, seed=555)
    for idx, ad in enumerate(ads_oom):
        ad.init_for_task("vr_whiten_adamw", task_idx=2, seed=100 + idx)
        ad.lora_B.data.normal_(0.0, 0.05)
    opt_oom = ContinualOptimizer(ads_oom, method="vr_whiten_adamw", lr=3e-3, total_steps=10)

    orig_model_fwd = m_oom.model.forward
    call_idx = 0

    def _flaky_fwd(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            raise torch.cuda.OutOfMemoryError("Simulated mid-step OOM on micro-batch 2")
        return orig_model_fwd(*args, **kwargs)

    m_oom.model.forward = _flaky_fwd  # type: ignore[method-assign]
    knobs: Dict[str, Any] = {"micro_bs": 4, "grad_checkpointing": False}
    loss_oom = execute_effective_step(
        m_oom, ads_oom, opt_oom, examples, tok, micro_bs=4, max_source_len=64, max_target_len=32,
        method="vr_whiten_adamw", task_idx=2, olora_l1=0.0, olora_l2=0.0, ewc_lambda=0.0,
        device=torch.device("cpu"), runtime_knobs=knobs,
    )
    assert knobs["micro_bs"] == 2
    assert abs(loss_oom - losses_unc[0]) < 1e-6
    assert all(ad._step_A_eff_leaf is None and ad._step_A_eff_graph is None for ad in ads_oom)
    print(f"[PASS] S2-Test 1: A_eff_leaf Cache (calls 168->42, BF16 err={bf_grad_err:.2e}), Checkpointing & OOM Cleanup Verified")


def test_s2_2_causal_interventions_kaiming_and_clip_curves() -> None:
    torch.manual_seed(808)
    d_in, k = 96, 12
    X_raw = torch.randn((1500, d_in), dtype=torch.float64) * 0.6
    X_raw[:, :4] *= 7.0
    X_raw[:15, 25] *= 80.0  # Heavy token-norm + coordinate outlier (>6x median norm)!

    # 2A. `diag_only` vs `vr_fd`
    sk_vr = StreamSubspaceSketch(d_in=d_in, k=k, beta0=0.05, clip_mult=3.0, mode="vr_fd", max_sketch_tokens_per_batch=0)
    sk_dg = StreamSubspaceSketch(d_in=d_in, k=k, beta0=0.05, clip_mult=3.0, mode="diag_only", max_sketch_tokens_per_batch=0)
    for sk in (sk_vr, sk_dg):
        sk.begin_task_accumulation(device=torch.device("cpu"), dtype=torch.float64)
        sk.accumulate_batch(X_raw[:1100], valid_mask=None)
        sk.accumulate_batch(X_raw[1100:], valid_mask=None)
        sk.end_task_accumulation()

    assert torch.max(torch.abs(sk_dg.v_sum_cpu - sk_vr.v_sum_cpu)).item() == 0.0, "diag_only v_sum_cpu diverged from vr_fd!"
    assert sk_dg.persistent_nbytes() == d_in * 4 and sk_dg.S_cpu.shape[0] == 0
    info_dg = sk_dg.build_whitener(device=torch.device("cpu"), dtype=torch.float64)
    W_dg = sk_dg.materialize_whitener_for_test()
    Sigma_dg = torch.diag(sk_dg.v_sum_cpu.to(torch.float64) + info_dg["gamma0"])
    iso_dg = float(
        torch.linalg.norm(W_dg @ Sigma_dg @ W_dg.T - info_dg["c_ref"] * torch.eye(d_in, dtype=torch.float64))
        / (info_dg["c_ref"] * math.sqrt(d_in))
    )
    assert iso_dg < 1e-12, f"diag_only FP64 isometry error: {iso_dg}"
    diag_w = torch.diagonal(W_dg)
    assert float(torch.min(torch.abs(diag_w - 1.0)).item()) < 1e-12 and 0.99 <= float(torch.median(diag_w).item()) <= 1.01

    # 2B. `vr_fd_shuffled_rho`
    sk_sh = StreamSubspaceSketch(d_in=d_in, k=k, beta0=0.05, clip_mult=3.0, mode="vr_fd_shuffled_rho", perm_seed=2077)
    sk_sh.S_cpu = sk_vr.S_cpu.clone()
    sk_sh.v_sum_cpu = sk_vr.v_sum_cpu.clone()
    sk_sh.cum_delta_fd = sk_vr.cum_delta_fd
    sk_sh.num_tasks = sk_vr.num_tasks

    info_vr = sk_vr.build_whitener(device=torch.device("cpu"), dtype=torch.float64)
    info_sh = sk_sh.build_whitener(device=torch.device("cpu"), dtype=torch.float64)
    assert abs(info_vr["gamma0"] - info_sh["gamma0"]) < 1e-12
    assert abs(info_vr["c_ref"] - info_sh["c_ref"]) < 1e-12
    assert abs(info_vr["residual_diag_var_ratio"] - info_sh["residual_diag_var_ratio"]) < 1e-12
    assert not torch.allclose(sk_vr.inv_sqrt_d, sk_sh.inv_sqrt_d)  # type: ignore[arg-type]
    assert torch.allclose(
        torch.sort(sk_vr.inv_sqrt_d)[0],  # type: ignore[arg-type]
        torch.sort(sk_sh.inv_sqrt_d)[0],  # type: ignore[arg-type]
        atol=1e-12,
    )
    F_lt = sk_sh.S_cpu.to(torch.float64)
    v_lt = sk_sh.v_sum_cpu.to(torch.float64)
    rho_raw = torch.clamp(v_lt - torch.sum(F_lt * F_lt, dim=0), min=0.0)
    p_idx = torch.randperm(d_in, generator=torch.Generator(device="cpu").manual_seed(2077))
    Sigma_sh = F_lt.T @ F_lt + torch.diag(rho_raw[p_idx] + info_sh["gamma0"])
    W_sh = sk_sh.materialize_whitener_for_test()
    iso_sh = float(
        torch.linalg.norm(W_sh @ Sigma_sh @ W_sh.T - info_sh["c_ref"] * torch.eye(d_in, dtype=torch.float64))
        / (info_sh["c_ref"] * math.sqrt(d_in))
    )
    assert iso_sh < 1e-12, f"vr_fd_shuffled_rho FP64 isometry error: {iso_sh}"

    # 2C. `vr_down_only_adamw` per-stream mode across wrap + reset
    m = _MockCausalLM(vocab=64, d=32)
    ads, sks, w0 = wrap_causal_lm_for_cl(m, r=4, alpha=8.0, sketch_k=6, sketch_mode="vr_down_only")
    reset_continual_model(ads, sks, w0, sketch_mode="vr_down_only")
    _seed_sketches_for_mock(sks, seed=919)
    for (_li, sname), sk in sks.items():
        gains = sk.inv_sqrt_d * sk.sqrt_c_ref  # type: ignore[operator]
        if sname == "down_in":
            assert sk.mode == "vr_fd"
            assert not torch.allclose(gains, torch.ones_like(gains), atol=1e-3)
        else:
            assert sk.mode == "iso_fd"
            assert torch.allclose(gains, torch.ones_like(gains), atol=1e-6)

    # 2D. `vr_whiten_kaiming_adamw` deterministic init & zero global RNG perturbation
    base = nn.Linear(256, 64, bias=False)
    ad_k1 = ContinualLoRALinear(base, StreamSubspaceSketch(256, mode="vr_fd"), r=8, alpha=16.0)
    ad_k2 = ContinualLoRALinear(base, StreamSubspaceSketch(256, mode="vr_fd"), r=8, alpha=16.0)
    torch.manual_seed(12345)
    r_before = torch.rand(3)
    torch.manual_seed(12345)
    ad_k1.init_for_task("vr_whiten_kaiming_adamw", task_idx=1, seed=42)
    r_after = torch.rand(3)
    ad_k2.init_for_task("vr_whiten_kaiming_adamw", task_idx=1, seed=42)
    assert torch.equal(r_before, r_after), "vr_whiten_kaiming_adamw mutated global torch RNG!"
    assert torch.equal(ad_k1.lora_A.data, ad_k2.lora_A.data)
    assert ad_k1.use_forward_whiten and ad_k1.lora_A.requires_grad
    bound = 1.0 / math.sqrt(256.0)
    assert float(ad_k1.lora_A.data.abs().max().item()) <= bound + 1e-6

    # 2E. `clip_mult in {1.5, 3.0, 5.0, 0.0}` monotonic post-clipping second-moment trace
    traces: List[float] = []
    for cm in (1.5, 3.0, 5.0, 0.0):
        sk_c = StreamSubspaceSketch(d_in=d_in, k=k, clip_mult=cm, mode="vr_fd")
        sk_c.begin_task_accumulation(device=torch.device("cpu"), dtype=torch.float64)
        sk_c.accumulate_batch(X_raw, valid_mask=None)
        sk_c.end_task_accumulation()
        traces.append(float(sk_c.v_sum_cpu.sum().item()))
    assert traces[0] < traces[1] < traces[2] < traces[3], f"Expected strict monotonic clip trace: {traces}"
    true_unclipped_tr = float(((X_raw * X_raw).sum() / X_raw.shape[0]).item())
    assert abs(traces[3] - true_unclipped_tr) / true_unclipped_tr < 1e-10
    print(f"[PASS] S2-Test 2: Diag-Only (iso={iso_dg:.1e}), Shuffled-rho (iso={iso_sh:.1e}), down_only, Kaiming & Clip Curve Verified")


def test_s2_3_vr_whiten_muon_and_skip_mmlu_mini_rng_invariance() -> None:
    assert "vr_whiten_muon" in MUON_FAMILY_METHODS
    assert method_to_sketch_mode("vr_whiten_muon") == "vr_fd"

    # 3A. Verify `vr_whiten_muon` updates B on step 0 and both (B, A) on step >= 1 with active right-whitening
    d_in, d_out, k, r = 64, 32, 8, 8
    sk = StreamSubspaceSketch(d_in=d_in, k=k, beta0=0.05, mode="vr_fd")
    sk.S_cpu = torch.eye(k, d_in) * 8.0
    sk.v_sum_cpu = torch.sum(sk.S_cpu ** 2, dim=0) + 1.0
    sk.v_sum_cpu[20] = 100.0
    sk.num_tasks = 1
    sk.build_whitener(device=torch.device("cpu"))

    ad = ContinualLoRALinear(nn.Linear(d_in, d_out, bias=False), sk, r=r, alpha=16.0)
    ad.init_for_task("vr_whiten_muon", task_idx=1, seed=42)
    assert ad.use_forward_whiten and ad.lora_A.requires_grad and ad.lora_B.requires_grad
    A0 = ad.lora_A.detach().clone()
    opt = ContinualOptimizer([ad], method="vr_whiten_muon", lr=1e-2, total_steps=4, use_bf16_ns5=False)

    X = torch.randn((32, d_in))
    Y = torch.randn((32, d_out))
    for s_idx in range(3):
        opt.zero_grad()
        loss = ((ad(X) - Y) ** 2).mean()
        loss.backward()
        opt.step()
        if s_idx == 0:
            assert torch.equal(ad.lora_A.data, A0), "Muon step 0 should update B first before A!"
        else:
            assert not torch.equal(ad.lora_A.data, A0), "Muon step >= 1 must update trainable A!"

    # 3B. Verify `--skip-mmlu-mini-traj` produces 0.0 trajectory/metric drift in `run_sequence`!
    class _GenMockTok(_DummyTok):
        def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
            return [10 + (ord(s[-1]) % 10)]

        def batch_decode(self, ids: torch.Tensor, **kwargs: Any) -> List[str]:
            return ["A" if int(row[0].item()) % 2 == 0 else "B" for row in ids]

    class _GenMockLM(_MockCausalLM):
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **kwargs: Any) -> torch.Tensor:
            h = self.model(input_ids=input_ids, attention_mask=kwargs["attention_mask"]).last_hidden_state[:, -1, :]
            nxt = torch.argmax(self.lm_head(h), dim=-1, keepdim=True)
            return torch.cat([input_ids, nxt], dim=1)

    tasks_syn = [
        {
            "name": "C-STANCE" if t == 0 else "FOMC",
            "metric": "acc",
            "epochs": 1,
            "max_source_len": 32,
            "max_new_tokens": 4,
            "train": [{"p_ids": [1, 5 + i, 6], "a_ids": [12, 2], "prompt": "p", "answer": "A", "source": ""} for i in range(12)],
            "test": [{"p_ids": [1, 7 + i, 8], "a_ids": [12, 2], "prompt": "p", "answer": "A", "source": ""} for i in range(6)],
        }
        for t in range(2)
    ]
    ret_syn = {
        "mmlu_mini": [{"p_ids": [1, 9, 10], "prompt": "Q", "answer": "A", "subject": "math"} for _ in range(4)],
        "mmlu_full": [{"p_ids": [1, 11, 12], "prompt": "Q", "answer": "A", "subject": "math"} for _ in range(4)],
        "gsm8k": [],
    }

    def _exec_seq(skip_mini: bool) -> Dict[str, Any]:
        torch.manual_seed(3030)
        gm = _GenMockLM(vocab=32, d=24)
        g_ads, g_sks, g_w0 = wrap_causal_lm_for_cl(gm, r=4, alpha=8.0, sketch_k=4, sketch_mode="vr_fd")
        return run_sequence(
            model=gm, tokenizer=_GenMockTok(), adapters=g_ads, sketches=g_sks, init_weights_cpu=g_w0,
            tasks=tasks_syn, retention_data=ret_syn, method="vr_whiten_adamw", base_lr=5e-3, schedule="const",
            seed=42, effective_bs=4, micro_bs=2, eval_bs=4, olora_l1=0.0, olora_l2=0.0, ewc_lambda=0.0,
            device=torch.device("cpu"), skip_mmlu_mini_traj=skip_mini,
        )

    r_with = _exec_seq(skip_mini=False)
    r_skip = _exec_seq(skip_mini=True)
    assert len(r_with["mmlu_mini_traj"]) == 3 and len(r_skip["mmlu_mini_traj"]) == 0
    for k_chk in ("AA", "OP", "LA", "BWT", "Fgt", "MMLU_5shot", "mean_global_dW_fro", "mean_erank_renyi2"):
        assert r_with[k_chk] == r_skip[k_chk], f"skip_mmlu_mini_traj altered {k_chk}: {r_with[k_chk]} vs {r_skip[k_chk]}"
    print("[PASS] S2-Test 3: VR-Whiten + Muon Single-Variable Control & Zero-Drift --skip-mmlu-mini-traj Verified")


def test_s2_4_surrogate_diag_and_stage2_batch_dry_run() -> None:
    torch.manual_seed(4040)
    m = _MockCausalLM(vocab=48, d=24)
    tok = _DummyTok()
    syn_tasks = [
        {
            "name": f"T_{t}",
            "max_source_len": 32,
            "max_new_tokens": 8,
            "train": [
                {"p_ids": [1, 3 + ((i + t) % 20), 4 + (i % 15)], "a_ids": [10 + (i % 9), 11, 2]}
                for i in range(20)
            ],
        }
        for t in range(3)
    ]
    diag = run_surrogate_fidelity_diagnostics(
        model=m,
        tokenizer=tok,
        trace_tasks=syn_tasks,
        long15_tasks=syn_tasks[:2],
        device=torch.device("cpu"),
        k_grid=(4, 8, 16),
        ncal_grid=(8, 16, 20),
        drift_train_steps=2,
        drift_tasks_count=3,
        hook_batch_size=8,
        train_micro_bs=2,
        effective_bs=4,
        sample_cap=20,
    )
    assert "trace_uncaptured_variance_by_clip_and_k" in diag
    assert "long15_uncaptured_variance_by_clip_and_k" in diag
    assert len(diag["surrogate_spectral_and_tail_trajectory"]) == 3
    knee_last = diag["calibration_sample_knee"][-1]
    assert knee_last["rel_diag_v_l2_err"] == 0.0 and knee_last["rel_whitener_op_fro_err"] == 0.0
    for meth in ("inclora_adamw", "hard_null_adamw", "iso_fd_adamw", "vr_whiten_adamw"):
        assert meth in diag["realized_drift_corollary_a1"]
    vr_eta = diag["realized_drift_corollary_a1"]["vr_whiten_adamw"]["eta_drift_clip_overall_mean"]
    assert vr_eta is not None and math.isfinite(vr_eta) and vr_eta > 0.0

    # Verify `run_stage2_batch.py` queue structure, unique IDs, styling, and CLI `--dry-run`
    q = build_stage2_queue()
    assert len(q) == 17, f"Expected 17 items across Batches 1..5, got {len(q)}"
    cids = [it["condition_id"] for it in q]
    outs = [it["output_file"] for it in q]
    assert len(cids) == len(set(cids)) == len(set(outs))
    for it in q:
        if it["mode"] != "diagnostic":
            assert it["method"] in METHOD_STYLE, f"Missing METHOD_STYLE for {it['method']}"

    res = subprocess.run(
        [sys.executable, str(EXP_DIR / "run_stage2_batch.py"), "--dry-run"],
        cwd=str(EXP_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    assert "VR-WhitenLoRA Stage 2 Queue" in res.stdout
    s2_man = json.loads((EXP_DIR / "stage2_manifest.json").read_text(encoding="utf-8"))
    orig_man = json.loads((EXP_DIR / "exp_manifest.json").read_text(encoding="utf-8"))
    assert s2_man["evaluator_sha256"] == orig_man["evaluator_sha256"]
    print(f"[PASS] S2-Test 4: Surrogate Fidelity Diagnostics (vr_eta={vr_eta:.4f}) & 17-Item Stage 2 Batch Dry-Run Verified")


def main() -> int:
    test_s2_1_step_leaf_cache_equivalence_ckpt_and_oom()
    test_s2_2_causal_interventions_kaiming_and_clip_curves()
    test_s2_3_vr_whiten_muon_and_skip_mmlu_mini_rng_invariance()
    test_s2_4_surrogate_diag_and_stage2_batch_dry_run()
    print("\nALL STAGE 2A LOCAL UNIT, EQUIVALENCE & FAIRNESS TESTS PASSED CLEANLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Atomic Single-Condition Continual Learning Runner (`run_experiment.py`).

Designed for Stage 7A/7B execution via `run_matrix.py`:
  - Strictly uses read-only SHA-256-locked `eval_harness.py` for data splits, prompts, and metrics.
  - Enforces exact conditional equivalence across `micro_bs * grad_accum == effective_bs` via
    effective-batch total supervised token normalization (`N_sup_total`) and step-boundary regularization.
  - Shares once-per-(backbone, benchmark, method, schedule) Task 1-2 IID Validation LR calibration
    atomically under `results/lr_calibrations/`.
  - Supports task-boundary checkpoint resumption (`task_ckpt.pt`) for long `TRACE` runs (>90 min).
  - Writes complete non-NaN `metrics.json`, `task_matrix.json`, `layer_telemetry.json`, and
    `mmlu_mini_traj.json` for zero-GPU Stage 7B figure/table slicing (`figures/figure_plan.md`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# `torch.cuda.set_per_process_memory_fraction` in `vram24g_cert` requires standard CUDA caching allocator
# (PyTorch `expandable_segments:True` is incompatible with `set_per_process_memory_fraction`).
if "vram24g_cert" in sys.argv:
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_harness import (
    LONG15_ORDERS,
    STD_CL_ORDERS,
    TRACE_ORDERS,
    collate_supervised_batch,
    compute_cl_summary_metrics,
    evaluate_gsm8k_cot,
    evaluate_mmlu_loglik,
    evaluate_task_split,
    load_benchmark_tasks,
    load_mmlu_and_gsm8k,
)
from lora_layers import (
    TARGET_STREAM_MAP,
    ContinualLoRALinear,
    begin_adapters_step_cache,
    clear_adapters_step_cache,
    finalize_adapters_step_cache,
    reset_continual_model,
    wrap_causal_lm_for_cl,
)
from optimizers import MUON_FAMILY_METHODS, ContinualOptimizer
from sketches import StreamSubspaceSketch, fast_fat_svd

torch.set_num_threads(4)

BACKBONE_SUBDIRS: Dict[str, List[str]] = {
    "llama3_1_8b": ["Meta-Llama-3.1-8B-Instruct", "LLM-Research/Meta-Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"],
    "qwen2_5_3b": ["Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
    "llama3_2_1b": ["Llama-3.2-1B-Instruct", "LLM-Research/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-1B-Instruct"],
}

ADAMW_LR_GRID = [1e-4, 2e-4]
LORAPLUS_LR_GRID = [5e-5, 1e-4, 2e-4]
MUON_LR_GRID = [5e-4, 1e-3, 3e-3]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def method_to_sketch_mode(method: str, bos_unclipped: bool = False, rfd_mode: bool = False) -> str:
    if method == "vr_whiten_adamw":
        if bos_unclipped:
            return "vr_fd_bos_unclipped"
        if rfd_mode:
            return "vr_rfd"
        return "vr_fd"
    if method in {"vr_whiten_kaiming_adamw", "vr_whiten_unclipped_adamw", "vr_whiten_muon"}:
        return "vr_fd"
    if method == "vr_diag_only_adamw":
        return "diag_only"
    if method == "vr_shuffled_rho_adamw":
        return "vr_fd_shuffled_rho"
    if method == "vr_down_only_adamw":
        return "vr_down_only"
    if method in {"vr_rfd_adamw"}:
        return "vr_rfd"
    if method in {"vr_whiten_bos_unclipped"}:
        return "vr_fd_bos_unclipped"
    if method == "iso_fd_adamw":
        return "iso_fd"
    if method == "hard_null_adamw":
        return "hard_null_fd"
    if method == "mlora_dense_oracle":
        return "dense_oracle"
    if method in {"vr_sketch_mlora_qr", "vr_tslora"}:
        return "vr_fd"
    if method == "inflora_clean":
        return "inflora_clean"
    if method == "inflora_orig":
        return "inflora_orig"
    return "none"


def resolve_model_path(backbone: str, models_root: Path) -> str:
    candidates = BACKBONE_SUBDIRS.get(backbone, [backbone])
    for cand in candidates:
        local_p = models_root / cand.replace("/", "--")
        if local_p.is_dir():
            snaps = list((local_p / "snapshots").glob("*")) if (local_p / "snapshots").is_dir() else []
            return str(snaps[0] if snaps else local_p)
        direct_p = models_root / Path(cand).name
        if direct_p.is_dir():
            return str(direct_p)
    return candidates[-1]


def compute_supervised_loss_sum(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Projects `lm_head` ONLY on non-(-100) answer tokens and returns exact unnormalized token-sum CE loss.
    Dividing by `N_sup_total` across the full effective batch guarantees exact `grad_accum` invariance!
    """
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    sup_mask = shift_labels.ne(-100)
    if not sup_mask.any():
        return hidden.sum() * 0.0
    sup_logits = model.lm_head(shift_hidden[sup_mask]).float()
    return F.cross_entropy(sup_logits, shift_labels[sup_mask], reduction="sum")


def get_disk_free_gb(path: Path) -> float:
    probe = path.resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return round(shutil.disk_usage(probe).free / (1024**3), 2)


def write_live_heartbeat(out_dir: Optional[Path], payload: Dict[str, Any]) -> None:
    if out_dir is None:
        return
    try:
        vram_alloc = round(float(torch.cuda.memory_allocated() / (1024**3)), 2) if torch.cuda.is_available() else 0.0
        vram_peak = round(float(torch.cuda.max_memory_allocated() / (1024**3)), 2) if torch.cuda.is_available() else 0.0
        hb = {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "out_dir": out_dir.name,
            "vram_alloc_gb": vram_alloc,
            "vram_peak_gb": vram_peak,
            "disk_free_gb": get_disk_free_gb(out_dir),
            **payload,
        }
        txt = json.dumps(hb, indent=2, ensure_ascii=False) + "\n"
        local_hb = out_dir / "heartbeat.json.tmp"
        local_hb.write_text(txt, encoding="utf-8")
        os.replace(local_hb, out_dir / "heartbeat.json")
        if out_dir.parent.name == "runs":
            global_hb = out_dir.parent.parent / "live_heartbeat.json.tmp"
            global_hb.write_text(txt, encoding="utf-8")
            os.replace(global_hb, out_dir.parent.parent / "live_heartbeat.json")
    except Exception:
        pass


def call_eval_oom_safe(fn: Callable[..., Any], initial_bs: int, *args: Any, **kwargs: Any) -> Any:
    params = inspect.signature(fn).parameters
    bs_kw = "eval_batch_size" if "eval_batch_size" in params else "batch_size"
    cur_bs = max(1, int(initial_bs))
    while True:
        try:
            return fn(*args, **{bs_kw: cur_bs}, **kwargs)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"[Eval OOM Self-Heal] Reduced {fn.__name__} {bs_kw} -> {cur_bs} (outputs invariant)", flush=True)


def execute_effective_step(
    model: nn.Module,
    adapters: List[ContinualLoRALinear],
    opt: ContinualOptimizer,
    eff_examples: Sequence[Dict[str, Any]],
    tokenizer: Any,
    micro_bs: int,
    max_source_len: int,
    max_target_len: int,
    method: str,
    task_idx: int,
    olora_l1: float,
    olora_l2: float,
    ewc_lambda: float,
    device: torch.device,
    runtime_knobs: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Executes ONE mathematically exact effective batch step (`len(eff_examples) <= effective_bs`):
      1. Pre-collates micro-batches to obtain exact global `N_sup_total`.
      2. Accumulates `(loss_sum_mb / N_sup_total).backward()` across micro-batches.
      3. Applies parameter-space regularizers (`O-LoRA` or Prop-3 `EWC-LoRA`) ONCE at the step boundary!
      4. Conditionally-equivalent OOM self-healing: if an activation spike triggers `OutOfMemoryError`,
         clears partial grads, enables `gradient_checkpointing`, halves `micro_bs`, and re-executes
         the exact same `eff_examples` step with zero gradient or loss drift!
    """
    cur_mbs = int(runtime_knobs.get("micro_bs", micro_bs)) if runtime_knobs is not None else int(micro_bs)
    cur_mbs = max(1, cur_mbs)

    # Sort the effective-batch items by token length before slicing into micro-batches:
    # addition of micro-batch gradients divided by global `N_sup_total` is 100% commutative,
    # eliminating 30%-40% intra-step padding FLOPs and lowering peak VRAM with zero trajectory drift!
    sorted_eff = sorted(
        eff_examples,
        key=lambda ex: len(ex.get("p_ids") or str(ex.get("prompt", ""))) + len(ex.get("a_ids") or str(ex.get("answer", ""))),
        reverse=True,
    )

    while True:
        try:
            opt.zero_grad()
            micro_batches = []
            n_sup_total = 0
            for st in range(0, len(sorted_eff), cur_mbs):
                mb_enc = collate_supervised_batch(
                    sorted_eff[st : st + cur_mbs],
                    tokenizer=tokenizer,
                    max_source_len=max_source_len,
                    max_target_len=max_target_len,
                )
                n_sup_total += mb_enc["n_sup_tokens"]
                micro_batches.append(mb_enc)

            denom = float(max(n_sup_total, 1))
            total_ce_val = 0.0

            begin_adapters_step_cache(adapters)
            try:
                for mb_enc in micro_batches:
                    inp = mb_enc["input_ids"].to(device, non_blocking=True)
                    msk = mb_enc["attention_mask"].to(device, non_blocking=True)
                    lbl = mb_enc["labels"].to(device, non_blocking=True)
                    loss_sum = compute_supervised_loss_sum(model, inp, msk, lbl)
                    total_ce_val += float(loss_sum.detach().item())
                    (loss_sum / denom).backward()
                finalize_adapters_step_cache(adapters)
            finally:
                clear_adapters_step_cache(adapters)

            # Step-boundary parameter regularization (NEVER scaled per micro-batch!)
            if method in {"olora_clean", "olora_orig"}:
                l2_coeff = olora_l2 if method == "olora_orig" else 0.0
                if (task_idx >= 1 and olora_l1 > 0.0) or l2_coeff > 0.0:
                    reg_terms = [ad.compute_olora_loss(olora_l1 if task_idx >= 1 else 0.0, l2_coeff) for ad in adapters]
                    reg_loss = torch.stack(reg_terms).sum()
                    reg_loss.backward()
            elif method == "ewclora_clean" and task_idx >= 1:
                for ad in adapters:
                    ad.add_ewc_closed_form_grads(ewc_lambda)

            step_ce = total_ce_val / denom
            if not math.isfinite(step_ce):
                opt.zero_grad()
                raise FloatingPointError(f"[NAN_LOSS_GUARD] Non-finite CE loss={step_ce} on method={method} task={task_idx}")

            opt.step()
            opt.zero_grad()
            return step_ce
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad()
            model.zero_grad(set_to_none=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            was_ckpt = bool(getattr(model, "is_gradient_checkpointing", False))
            if not was_ckpt and hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            if cur_mbs > 1:
                cur_mbs = max(1, cur_mbs // 2)
            elif was_ckpt:
                raise
            if runtime_knobs is not None:
                runtime_knobs["micro_bs"] = cur_mbs
                runtime_knobs["grad_checkpointing"] = True
            print(
                f"[Step OOM Self-Heal] Enabled gradient_checkpointing & set micro_bs={cur_mbs} "
                f"(effective_bs={len(eff_examples)} preserved; retrying step cleanly)",
                flush=True,
            )


@torch.no_grad()
def run_stream_hook_pass(
    model: nn.Module,
    sketches: Dict[Tuple[int, str], StreamSubspaceSketch],
    examples: Sequence[Dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    mode: str,
    r: int = 8,
    batch_size: int = 48,
    max_source_len: int = 512,
    max_target_len: int = 128,
    probe_layers: Optional[Sequence[int]] = None,
    _explicit_keys: Optional[List[Tuple[int, str]]] = None,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """
    Length-bucketed forward pass (`model.model`, skipping `lm_head`) over `examples` (`<= 2000` subsample).
    Splits full-covariance modes (`dense_oracle`, `inflora_*`) across 2 layer-halves so peak host CPU RAM
    stays < 29 GiB on 60 GB machines!
    """
    model.eval()
    if len(examples) > 384:
        rng_sk = random.Random(2026)
        shuf_ex = list(examples)
        rng_sk.shuffle(shuf_ex)
        raw_sub = shuf_ex[:384]
    else:
        raw_sub = list(examples)
    sub_examples = sorted(
        raw_sub,
        key=lambda ex: len(ex.get("p_ids") or str(ex.get("prompt", ""))) + len(ex.get("a_ids") or str(ex.get("answer", ""))),
        reverse=True,
    )

    target_keys: List[Tuple[int, str]] = []
    if _explicit_keys is not None:
        target_keys = list(_explicit_keys)
    elif mode == "true_topr":
        pset = set(probe_layers or [0])
        target_keys = [(li, sn) for (li, sn) in sketches.keys() if li in pset]
    else:
        target_keys = list(sketches.keys())

    layers = model.model.layers
    if (
        _explicit_keys is None
        and mode in {"update_sketch", "inflora_init"}
        and len(layers) > 8
        and any(sketches[k].mode in {"dense_oracle", "inflora_clean", "inflora_orig"} for k in target_keys)
    ):
        # Process 8 layers at a time so `_sess_cov_sum` takes <=7.6 GiB in DDR5 RAM (total RSS <=39 GiB < 60 GiB, zero HDD mmap!)
        merged_out: Dict[Tuple[int, str], torch.Tensor] = {}
        for l_start in range(0, len(layers), 8):
            chunk_k = [k for k in target_keys if l_start <= k[0] < l_start + 8]
            if not chunk_k:
                continue
            part = run_stream_hook_pass(
                model, sketches, sub_examples, tokenizer, device, mode, r, batch_size, max_source_len, max_target_len, probe_layers, chunk_k
            )
            merged_out.update(part)
            gc.collect()
        return merged_out

    cov_gpu_ok = False
    if device.type == "cuda" and len(target_keys) <= 36:
        tot_b = torch.cuda.get_device_properties(device).total_memory
        if _VRAM_CAP_BYTES is not None:
            tot_b = min(tot_b, _VRAM_CAP_BYTES)
        # Safe when GPU >= 40 GB and not under 24GB certification cap (`B0`): 8 layers = 8.18 GiB FP32 on GPU!
        cov_gpu_ok = (tot_b >= 40 * (1024**3)) and ((tot_b - torch.cuda.memory_allocated(device)) >= 22 * (1024**3))

    if mode in {"update_sketch", "inflora_init"}:
        for key in target_keys:
            sketches[key].begin_task_accumulation(device=device, dtype=torch.float32, cov_on_gpu=cov_gpu_ok)

    temp_sketch: Dict[Tuple[int, str], StreamSubspaceSketch] = {}
    if mode in {"rrs_basis", "true_topr"}:
        for key in target_keys:
            sk_tmp = StreamSubspaceSketch(d_in=sketches[key].d_in, k=max(32, 2 * r), clip_mult=0.0, mode="iso_fd")
            sk_tmp.begin_task_accumulation(device=device, dtype=torch.float32)
            temp_sketch[key] = sk_tmp

    cur_valid_mask: Optional[torch.Tensor] = None
    cur_bos_mask: Optional[torch.Tensor] = None
    handles = []

    class _EarlyLayerExit(Exception):
        pass

    def make_pre_hook(key: Tuple[int, str]):
        def _hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
            x = inputs[0]
            if mode in {"update_sketch", "inflora_init"}:
                sketches[key].accumulate_batch(x, valid_mask=cur_valid_mask, bos_mask=cur_bos_mask)
            elif mode == "rrs_basis":
                X_tok = x[cur_valid_mask].float()
                X_w = sketches[key].whiten_row_activations(X_tok)
                temp_sketch[key].accumulate_batch(X_w, valid_mask=None, bos_mask=None)
            elif mode == "true_topr":
                temp_sketch[key].accumulate_batch(x, valid_mask=cur_valid_mask, bos_mask=None)
        return _hook

    layers = model.model.layers
    key_set = set(target_keys)
    max_needed_layer = max((li for (li, _) in target_keys), default=len(layers) - 1)
    for li, block in enumerate(layers):
        if (li, "attn_in") in key_set:
            handles.append(block.self_attn.q_proj.register_forward_pre_hook(make_pre_hook((li, "attn_in"))))
        if (li, "o_in") in key_set:
            handles.append(block.self_attn.o_proj.register_forward_pre_hook(make_pre_hook((li, "o_in"))))
        if (li, "mlp_in") in key_set:
            handles.append(block.mlp.gate_proj.register_forward_pre_hook(make_pre_hook((li, "mlp_in"))))
        if (li, "down_in") in key_set:
            handles.append(block.mlp.down_proj.register_forward_pre_hook(make_pre_hook((li, "down_in"))))
    if 0 <= max_needed_layer < len(layers) - 1:
        def _stop_after_layer(_mod: nn.Module, _inp: Any, _out: Any) -> None:
            raise _EarlyLayerExit()
        handles.append(layers[max_needed_layer].register_forward_hook(_stop_after_layer))

    cur_bs = max(1, int(batch_size))
    try:
        while True:
            try:
                for st in range(0, len(sub_examples), cur_bs):
                    enc = collate_supervised_batch(
                        sub_examples[st : st + cur_bs],
                        tokenizer=tokenizer,
                        max_source_len=max_source_len,
                        max_target_len=max_target_len,
                    )
                    inp = enc["input_ids"].to(device, non_blocking=True)
                    msk = enc["attention_mask"].to(device, non_blocking=True)
                    cur_valid_mask = msk.bool()
                    cur_bos_mask = enc["bos_mask"].to(device, non_blocking=True)
                    try:
                        _ = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
                    except _EarlyLayerExit:
                        pass
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cur_bs <= 1 and not cov_gpu_ok:
                    raise
                cov_gpu_ok = False
                cur_bs = max(1, cur_bs // 2)
                print(f"[Hook OOM Self-Heal] Reduced stream hook batch_size -> {cur_bs}; restarting pass cleanly", flush=True)
                if mode in {"update_sketch", "inflora_init"}:
                    for key in target_keys:
                        sketches[key].begin_task_accumulation(device=device, dtype=torch.float32, cov_on_gpu=False)
                elif mode in {"rrs_basis", "true_topr"}:
                    for key in target_keys:
                        temp_sketch[key].begin_task_accumulation(device=device, dtype=torch.float32)
    finally:
        for h in handles:
            h.remove()

    out_basis: Dict[Tuple[int, str], torch.Tensor] = {}
    if mode == "update_sketch":
        for key in target_keys:
            sketches[key].end_task_accumulation()
        return out_basis

    if mode == "inflora_init":
        for key in target_keys:
            cov_t = sketches[key].finalize_task_covariance_only()
            out_basis[key] = sketches[key].compute_inflora_init_basis(cov_t, r=r, device=device)
        return out_basis

    for key, sk_tmp in temp_sketch.items():
        sk_tmp.end_task_accumulation()
        S_mat = sk_tmp.S_cpu.to(device=device, dtype=torch.float32)
        if S_mat.shape[0] > 0:
            _, Vt = fast_fat_svd(S_mat, r)
            out_basis[key] = Vt[:r].T.contiguous()
        else:
            out_basis[key] = torch.eye(sk_tmp.d_in, r, device=device, dtype=torch.float32)
    return out_basis


def update_ewc_diagonal_fisher(
    model: nn.Module,
    adapters: List[ContinualLoRALinear],
    examples: Sequence[Dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    micro_bs: int = 8,
    max_source_len: int = 512,
    max_target_len: int = 128,
    keep_on_gpu: bool = True,
) -> None:
    """
    Computes empirical diagonal Fisher in merged weight space via exact batch outer-product gradients
    (`2026_ewclora/repo/methods/ewclora.py:L160-185`) 100% on GPU Tensor Cores in 2 layer-halves
    (<=13.0 GiB FP32 GPU accumulator per half, zero per-batch `.cpu()` PCIe stalls!).
    """
    model.train()
    if len(examples) > 384:
        rng_ewc = random.Random(2026)
        shuf_ex = list(examples)
        rng_ewc.shuffle(shuf_ex)
        raw_sub = shuf_ex[:384]
    else:
        raw_sub = list(examples)
    sub = sorted(
        raw_sub,
        key=lambda ex: len(ex.get("p_ids") or str(ex.get("prompt", ""))) + len(ex.get("a_ids") or str(ex.get("answer", ""))),
        reverse=True,
    )

    # Temporarily offload previous cumulative Fisher (13.0 GiB BF16) to CPU RAM so GPU has >32 GiB free VRAM
    for ad in adapters:
        if ad.ewc_fisher_W is not None and ad.ewc_fisher_W.is_cuda:
            ad.ewc_fisher_W = ad.ewc_fisher_W.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    was_grad_ckpt = bool(getattr(model, "is_gradient_checkpointing", False))
    if not was_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    layers = model.model.layers
    num_layers = len(layers)
    half_layers = max(1, (num_layers + 1) // 2) if (device.type == "cuda" and num_layers > 4) else max(1, num_layers)
    emb = model.model.embed_tokens
    orig_emb_req = emb.weight.requires_grad

    try:
        for l_start in range(0, num_layers, half_layers):
            l_end = min(num_layers, l_start + half_layers)
            chunk_ads = [ad for ad in adapters if l_start <= ad.layer_idx < l_end]
            if not chunk_ads:
                continue

            acc_dev = device if device.type == "cuda" else torch.device("cpu")
            fisher_acc: Dict[str, torch.Tensor] = {
                ad.adapter_key: torch.zeros((ad.d_out, ad.d_in), dtype=torch.float32, device=acc_dev)
                for ad in chunk_ads
            }
            saved_in: Dict[str, torch.Tensor] = {}
            handles = []

            def make_fwd_hook(ad: ContinualLoRALinear):
                def _fwd(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor) -> None:
                    if not out.requires_grad:
                        return
                    saved_in[ad.adapter_key] = inp[0].detach()

                    def _bwd_hook(grad_out: torch.Tensor) -> None:
                        x_in = saved_in.pop(ad.adapter_key, None)
                        if x_in is None:
                            return
                        g_2d = grad_out.reshape(-1, ad.d_out)
                        x_2d = x_in.reshape(-1, ad.d_in)
                        if g_2d.dtype != x_2d.dtype:
                            g_2d = g_2d.float()
                            x_2d = x_2d.float()
                        g_W = (g_2d.T @ x_2d).float()
                        fisher_acc[ad.adapter_key].addcmul_(g_W, g_W)

                    out.register_hook(_bwd_hook)
                return _fwd

            # Anchor grad graph at `layers[l_start].input_layernorm` when `l_start > 0` to skip lower-half backward!
            anchor_param: nn.Parameter
            if l_start > 0 and hasattr(layers[l_start], "input_layernorm") and hasattr(layers[l_start].input_layernorm, "weight"):
                anchor_param = layers[l_start].input_layernorm.weight
            else:
                anchor_param = emb.weight
            orig_anchor_req = anchor_param.requires_grad
            anchor_param.requires_grad_(True)

            for ad in chunk_ads:
                handles.append(ad.register_forward_hook(make_fwd_hook(ad)))

            n_batches = 0
            try:
                for st in range(0, len(sub), micro_bs):
                    model.zero_grad(set_to_none=True)
                    enc = collate_supervised_batch(sub[st : st + micro_bs], tokenizer, max_source_len, max_target_len)
                    inp = enc["input_ids"].to(device, non_blocking=True)
                    msk = enc["attention_mask"].to(device, non_blocking=True)
                    lbl = enc["labels"].to(device, non_blocking=True)
                    n_sup = max(enc["n_sup_tokens"], 1)
                    loss = compute_supervised_loss_sum(model, inp, msk, lbl) / float(n_sup)
                    loss.backward()
                    n_batches += 1
            finally:
                for h in handles:
                    h.remove()
                anchor_param.requires_grad_(orig_anchor_req)
                model.zero_grad(set_to_none=True)
                saved_in.clear()

            denom = float(max(n_batches, 1))
            for ad in chunk_ads:
                f_acc = fisher_acc.pop(ad.adapter_key)
                f_new_cpu = (f_acc / denom).to(dtype=torch.bfloat16).cpu()
                del f_acc
                if ad.ewc_fisher_W is None:
                    ad.ewc_fisher_W = f_new_cpu
                else:
                    ad.ewc_fisher_W = (ad.ewc_fisher_W.float() + f_new_cpu.float()).to(torch.bfloat16)
                del f_new_cpu
            del fisher_acc
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        emb.weight.requires_grad_(orig_emb_req)
        if not was_grad_ckpt and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()

    if keep_on_gpu and device.type == "cuda":
        for ad in adapters:
            if ad.ewc_fisher_W is not None:
                ad.ewc_fisher_W = ad.ewc_fisher_W.to(device=device, dtype=torch.bfloat16)
    gc.collect()


def probe_layers_for_model(num_layers: int) -> List[int]:
    if num_layers >= 32:
        return [0, 7, 15, 23, 31]  # 1-indexed {1, 8, 16, 24, 32}
    if num_layers >= 24:
        return [0, 5, 11, 17, num_layers - 1]
    return [0, num_layers // 3, (2 * num_layers) // 3, num_layers - 1]


def run_sequence(
    model: nn.Module,
    tokenizer: Any,
    adapters: List[ContinualLoRALinear],
    sketches: Dict[Tuple[int, str], StreamSubspaceSketch],
    init_weights_cpu: Dict[str, torch.Tensor],
    tasks: List[Dict[str, Any]],
    retention_data: Dict[str, List[Dict[str, Any]]],
    method: str,
    base_lr: float,
    schedule: str,
    seed: int,
    effective_bs: int,
    micro_bs: int,
    eval_bs: int,
    olora_l1: float,
    olora_l2: float,
    ewc_lambda: float,
    device: torch.device,
    eval_split: str = "test",
    eval_mode: str = "diag_last",
    max_tasks_to_run: Optional[int] = None,
    out_dir: Optional[Path] = None,
    norm_match_profile: Optional[List[Dict[str, float]]] = None,
    ewc_keep_on_gpu: bool = True,
    clip_mult: Optional[float] = None,
    skip_mmlu_mini_traj: bool = False,
) -> Dict[str, Any]:
    """Runs a continual task sequence (or 2-task validation calibration when `max_tasks_to_run=2, eval_split='val'`)."""
    sk_mode = method_to_sketch_mode(method)
    eff_cm = 0.0 if method == "vr_whiten_unclipped_adamw" else clip_mult
    reset_continual_model(adapters, sketches, init_weights_cpu, sketch_mode=sk_mode, clip_mult=eff_cm)
    if eval_split == "test" and method in {"mlora_dense_oracle", "ewclora_clean"}:
        # Free the 13.0 GiB CPU backup copy ONLY for heavy host-RAM methods (Dense-Oracle 30.5G / EWC Fisher 26G)
        # so all other methods retain `init_weights_cpu` for clean multi-attempt OOM retry!
        init_weights_cpu.clear()
        for ad in adapters:
            ad.init_W0_cpu = None
        gc.collect()
    set_all_seeds(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    T_total = len(tasks)
    T_run = min(T_total, max_tasks_to_run) if max_tasks_to_run is not None else T_total
    num_layers = len(model.model.layers)
    p_layers = probe_layers_for_model(num_layers)

    # Multi-Task Upper Bound (`mtl_adamw`): pool all training examples jointly and train once!
    if method == "mtl_adamw":
        t0 = time.perf_counter()
        pooled_train: List[Dict[str, Any]] = []
        max_src = max(int(t["max_source_len"]) for t in tasks[:T_run])
        max_tgt = max(int(t["max_new_tokens"]) for t in tasks[:T_run])
        for t in tasks[:T_run]:
            for _ in range(int(t["epochs"])):
                pooled_train.extend(t["train"])
        rng_m = random.Random(seed)
        rng_m.shuffle(pooled_train)

        for ad in adapters:
            ad.init_for_task(method=method, task_idx=0, seed=seed + ad.layer_idx * 17)
        total_steps = max(1, math.ceil(len(pooled_train) / float(effective_bs)))
        opt = ContinualOptimizer(adapters, method=method, lr=base_lr, total_steps=total_steps)
        model.train()
        step_latencies = []
        mtl_knobs: Dict[str, Any] = {
            "micro_bs": micro_bs,
            "grad_checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
        }
        for s_idx, st in enumerate(range(0, len(pooled_train), effective_bs)):
            ts = time.perf_counter()
            execute_effective_step(
                model, adapters, opt, pooled_train[st : st + effective_bs], tokenizer,
                int(mtl_knobs["micro_bs"]), max_src, max_tgt, method, 0, olora_l1, olora_l2, ewc_lambda, device,
                runtime_knobs=mtl_knobs,
            )
            if s_idx >= 5:
                step_latencies.append((time.perf_counter() - ts) * 1000.0)
        merge_stats = [ad.merge_and_collect_stats(method=method, task_idx=0) for ad in adapters]
        scores_end = []
        for j in range(T_run):
            tj = tasks[j]
            sc, _ = call_eval_oom_safe(
                evaluate_task_split, eval_bs, model, tokenizer, tj[eval_split], tj["metric"], device,
                max_source_len=tj["max_source_len"], max_new_tokens=tj["max_new_tokens"],
            )
            scores_end.append(sc)
        R_mat: List[List[Optional[float]]] = [[None] * T_run for _ in range(T_run)]
        for j in range(T_run):
            R_mat[j][j] = scores_end[j]
            R_mat[T_run - 1][j] = scores_end[j]
        summ = compute_cl_summary_metrics(R_mat)
        mmlu_acc, gsm_acc = 0.0, 0.0
        if eval_split == "test" and retention_data.get("mmlu_full") and T_run == len(TRACE_ORDERS["order_trace"]) and tasks[0]["name"] == "C-STANCE":
            mmlu_acc, _ = call_eval_oom_safe(evaluate_mmlu_loglik, max(16, eval_bs // 2), model, tokenizer, retention_data["mmlu_full"], device)
            gsm_acc, _ = call_eval_oom_safe(evaluate_gsm8k_cot, max(16, eval_bs // 3), model, tokenizer, retention_data["gsm8k"], device)
        peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if (device.type == "cuda" and torch.cuda.is_available()) else 0.0
        return {
            **summ,
            "MMLU_5shot": mmlu_acc,
            "GSM8K_cot": gsm_acc,
            "R_matrix": R_mat,
            "mean_global_dW_fro": round(math.sqrt(sum(float(x["fro"]) ** 2 for x in merge_stats)), 5),
            "mean_erank_renyi2": round(float(np.mean([float(x["erank_renyi2"]) for x in merge_stats])), 4),
            "persistent_state_mb": 0.0,
            "train_step_ms_median": round(float(np.median(step_latencies)) if step_latencies else 0.0, 2),
            "sketch_update_sec_mean": 0.0,
            "peak_vram_gb": round(peak_vram, 3),
            "wall_sec": round(time.perf_counter() - t0, 2),
            "layer_telemetry": {},
            "mmlu_mini_traj": [],
        }

    # Check task-boundary checkpoint resume (`task_ckpt.pt`) for long test runs
    ckpt_path = (out_dir / "task_ckpt.pt") if (out_dir is not None and eval_split == "test") else None
    start_task = 0
    R_matrix: List[List[Optional[float]]] = [[None for _ in range(T_run)] for _ in range(T_run)]
    step_latencies_ms: List[float] = []
    sketch_secs: List[float] = []
    thin_svd_ms_tasks: List[float] = []
    per_task_fro: List[float] = []
    per_task_spec: List[float] = []
    per_task_erank: List[float] = []
    per_task_svals: List[List[float]] = []
    per_task_adapter_fros: List[Dict[str, float]] = []
    residual_var_traj: Dict[str, List[float]] = {s: [] for s in ("attn_in", "o_in", "mlp_in", "down_in")}
    stale_capture_by_task: Dict[str, Dict[str, float]] = {}
    mmlu_mini_traj: List[Dict[str, float]] = []
    t_wall_start = time.perf_counter()

    is_trace_test = (eval_split == "test" and tasks[0]["name"] == "C-STANCE" and T_run == len(tasks))
    track_mmlu_mini = (not skip_mmlu_mini_traj) and is_trace_test and method in {
        "vr_whiten_adamw", "iso_fd_adamw", "hard_null_adamw", "vr_sketch_mlora_qr", "inclora_adamw"
    }
    if track_mmlu_mini and retention_data.get("mmlu_mini") and not (ckpt_path and ckpt_path.is_file()):
        base_mini, _ = call_eval_oom_safe(evaluate_mmlu_loglik, eval_bs, model, tokenizer, retention_data["mmlu_mini"], device)
        mmlu_mini_traj.append({"task_done": 0, "mmlu_mini_acc": base_mini})

    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_task = int(ck["completed_task_idx"]) + 1
        for ad in adapters:
            ad.base_layer.weight.data.copy_(ck["merged_weights"][ad.adapter_key].to(device=device, dtype=ad.base_layer.weight.dtype))
            ad.olora_hist_A = ck["olora_hist_A"].get(ad.adapter_key, [])
            if ck["ewc_fisher"].get(ad.adapter_key) is not None:
                f_t = ck["ewc_fisher"][ad.adapter_key]
                ad.ewc_fisher_W = f_t.to(device if ewc_keep_on_gpu else torch.device("cpu"))
            ad.slao_B_merge = ck["slao_state"].get(ad.adapter_key, {}).get("Bm")
            ad.slao_A_merge = ck["slao_state"].get(ad.adapter_key, {}).get("Am")
            ad.slao_B_last_ft = ck["slao_state"].get(ad.adapter_key, {}).get("Bf")
            ad.slao_A_last_ft = ck["slao_state"].get(ad.adapter_key, {}).get("Af")
        for key_str, sdict in ck["sketches"].items():
            li_s, sn_s = key_str.split("::")
            sketches[(int(li_s), sn_s)].load_state_dict_cpu(sdict)
        R_matrix = ck["R_matrix"]
        per_task_fro = ck["per_task_fro"]
        per_task_spec = ck["per_task_spec"]
        per_task_erank = ck["per_task_erank"]
        per_task_svals = ck["per_task_svals"]
        per_task_adapter_fros = ck["per_task_adapter_fros"]
        residual_var_traj = ck["residual_var_traj"]
        stale_capture_by_task = ck["stale_capture_by_task"]
        mmlu_mini_traj = ck["mmlu_mini_traj"]
        print(f"[Resume] Loaded task checkpoint at start_task={start_task}/{T_run}", flush=True)

    # Zero-Shot Base evaluation mode (`method == 'zeroshot_base'`)
    if method == "zeroshot_base":
        for j in range(T_run):
            tj = tasks[j]
            sc, _ = call_eval_oom_safe(
                evaluate_task_split, eval_bs, model, tokenizer, tj[eval_split], tj["metric"], device,
                max_source_len=tj["max_source_len"], max_new_tokens=tj["max_new_tokens"],
            )
            R_matrix[j][j] = sc
            R_matrix[T_run - 1][j] = sc
        summ = compute_cl_summary_metrics(R_matrix)
        mmlu_acc, gsm_acc = 0.0, 0.0
        if is_trace_test and retention_data.get("mmlu_full"):
            mmlu_acc, _ = call_eval_oom_safe(evaluate_mmlu_loglik, max(16, eval_bs // 2), model, tokenizer, retention_data["mmlu_full"], device)
            gsm_acc, _ = call_eval_oom_safe(evaluate_gsm8k_cot, max(16, eval_bs // 3), model, tokenizer, retention_data["gsm8k"], device)
        return {
            **summ,
            "MMLU_5shot": mmlu_acc,
            "GSM8K_cot": gsm_acc,
            "R_matrix": R_matrix,
            "mean_global_dW_fro": 0.0,
            "mean_erank_renyi2": 0.0,
            "persistent_state_mb": 0.0,
            "train_step_ms_median": 0.0,
            "sketch_update_sec_mean": 0.0,
            "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / (1024**3)) if (device.type == "cuda" and torch.cuda.is_available()) else 0.0, 3),
            "wall_sec": round(time.perf_counter() - t_wall_start, 2),
            "layer_telemetry": {},
            "mmlu_mini_traj": mmlu_mini_traj,
        }

    # Main Sequential Continual Loop t = start_task .. T_run - 1
    for t_idx in range(start_task, T_run):
        task = tasks[t_idx]
        train_data = list(task["train"])

        # 1. Build active whiteners from historical sketches (t_idx >= 1) and record residual variance ratio
        if t_idx >= 1 and sk_mode not in {"none", "inflora_clean", "inflora_orig"}:
            by_stype: Dict[str, List[float]] = {s: [] for s in ("attn_in", "o_in", "mlp_in", "down_in")}
            task_svd_ms = 0.0
            for (li, sname), sk in sketches.items():
                info = sk.build_whitener(device=device, dtype=torch.float32)
                by_stype[sname].append(float(info.get("residual_diag_var_ratio", 0.0)))
                task_svd_ms += float(info.get("thin_svd_ms", 0.0))
            thin_svd_ms_tasks.append(round(task_svd_ms, 3))
            for sname, vals in by_stype.items():
                if vals:
                    residual_var_traj[sname].append(round(float(np.mean(vals)), 5))

        # 2. Pre-task basis extraction for `InfLoRA` or `VR-Sketch-MLoRA-QR`
        inflora_bases: Dict[Tuple[int, str], torch.Tensor] = {}
        rrs_bases: Dict[Tuple[int, str], torch.Tensor] = {}
        if method in {"inflora_clean", "inflora_orig"}:
            ts0 = time.perf_counter()
            inflora_bases = run_stream_hook_pass(
                model, sketches, train_data, tokenizer, device, mode="inflora_init",
                r=adapters[0].r, max_source_len=task["max_source_len"], max_target_len=task["max_new_tokens"],
            )
            sketch_secs.append(time.perf_counter() - ts0)
        elif method == "vr_sketch_mlora_qr":
            ts0 = time.perf_counter()
            rrs_bases = run_stream_hook_pass(
                model, sketches, train_data, tokenizer, device, mode="rrs_basis",
                r=adapters[0].r, max_source_len=task["max_source_len"], max_target_len=task["max_new_tokens"],
            )
            sketch_secs.append(time.perf_counter() - ts0)

        # 3. Initialize adapters for Task t_idx
        for ad_i, ad in enumerate(adapters):
            _, sname = TARGET_STREAM_MAP[ad.proj_name]
            key = (ad.layer_idx, sname)
            ad.init_for_task(
                method=method,
                task_idx=t_idx,
                seed=seed + t_idx * 1009 + ad_i * 13,
                rrs_V_tilde=rrs_bases.get(key),
                inflora_A_init=inflora_bases.get(key),
            )

        # 4. Effective Learning Rate Schedule
        if method == "olora_orig" and t_idx >= 1:
            # Official O-LoRA `scripts_llama/order_1.sh:L24,L60`: 10x LR drop on tasks >= 2!
            lr_t = base_lr * 0.1
        elif schedule == "tdecay":
            lr_t = base_lr / math.sqrt(float(t_idx + 1))
        else:
            lr_t = base_lr

        n_epochs = int(task["epochs"])
        steps_per_ep = math.ceil(len(train_data) / float(effective_bs))
        total_task_steps = max(1, n_epochs * steps_per_ep)
        opt = ContinualOptimizer(adapters, method=method, lr=lr_t, total_steps=total_task_steps)

        # 5. Train Task t_idx with exact effective-batch token normalization & live OOM/NaN/heartbeat guards
        model.train()
        rng_ep = random.Random(seed + t_idx * 313)
        global_step_in_task = 0
        runtime_knobs: Dict[str, Any] = {
            "micro_bs": micro_bs,
            "grad_checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
        }
        ema_loss: Optional[float] = None
        for ep in range(n_epochs):
            ep_items = list(train_data)
            rng_ep.shuffle(ep_items)
            for st in range(0, len(ep_items), effective_bs):
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t_step0 = time.perf_counter()
                step_loss = execute_effective_step(
                    model=model,
                    adapters=adapters,
                    opt=opt,
                    eff_examples=ep_items[st : st + effective_bs],
                    tokenizer=tokenizer,
                    micro_bs=int(runtime_knobs["micro_bs"]),
                    max_source_len=task["max_source_len"],
                    max_target_len=task["max_new_tokens"],
                    method=method,
                    task_idx=t_idx,
                    olora_l1=olora_l1,
                    olora_l2=olora_l2,
                    ewc_lambda=ewc_lambda,
                    device=device,
                    runtime_knobs=runtime_knobs,
                )
                ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                if global_step_in_task >= 5:
                    step_latencies_ms.append((time.perf_counter() - t_step0) * 1000.0)
                if eval_split == "test" and (global_step_in_task % 20 == 0 or global_step_in_task == total_task_steps - 1):
                    write_live_heartbeat(
                        out_dir,
                        {
                            "phase": "train_task",
                            "method": method,
                            "task": f"{t_idx + 1}/{T_run} ({task['name']})",
                            "epoch": f"{ep + 1}/{n_epochs}",
                            "step": f"{global_step_in_task + 1}/{total_task_steps}",
                            "step_ce_loss": round(step_loss, 4),
                            "ema_ce_loss": round(ema_loss, 4),
                            "active_micro_bs": int(runtime_knobs["micro_bs"]),
                            "grad_checkpointing": bool(runtime_knobs["grad_checkpointing"]),
                        },
                    )
                global_step_in_task += 1
        micro_bs = int(runtime_knobs["micro_bs"])

        # 6. Statically merge adapter into base weights & collect exact singular spectrum telemetry
        target_map = norm_match_profile[t_idx] if (norm_match_profile is not None and t_idx < len(norm_match_profile)) else None
        task_fros_sq = 0.0
        task_specs, task_eranks, task_sval_vecs = [], [], []
        ad_fro_dict: Dict[str, float] = {}
        for ad in adapters:
            tgt_f = target_map.get(ad.adapter_key) if target_map is not None else None
            st_m = ad.merge_and_collect_stats(method=method, task_idx=t_idx, target_fro_norm=tgt_f)
            f_val = float(st_m["fro"])  # type: ignore[arg-type]
            ad_fro_dict[ad.adapter_key] = round(f_val, 6)
            task_fros_sq += f_val * f_val
            if f_val > 1e-9:
                task_specs.append(float(st_m["spec"]))  # type: ignore[arg-type]
                task_eranks.append(float(st_m["erank_renyi2"]))  # type: ignore[arg-type]
                task_sval_vecs.append(list(st_m["norm_svals"]))  # type: ignore[arg-type]

        per_task_adapter_fros.append(ad_fro_dict)
        per_task_fro.append(round(math.sqrt(task_fros_sq), 5))
        per_task_spec.append(round(float(np.mean(task_specs)) if task_specs else 0.0, 5))
        per_task_erank.append(round(float(np.mean(task_eranks)) if task_eranks else 0.0, 4))
        if task_sval_vecs:
            per_task_svals.append([round(float(x), 5) for x in np.mean(np.array(task_sval_vecs), axis=0).tolist()])

        # Release post-merge `dense_W_gpu` (15.25 GiB) before sketch/eval; rebuilt at start of next task
        if sk_mode == "dense_oracle":
            for sk in sketches.values():
                sk.dense_W_gpu = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 7. Update post-task historical memory (`VR-FD` / `DualGPM` / `EWC Fisher`) if more tasks remain
        if t_idx < T_run - 1:
            if sk_mode != "none":
                ts0 = time.perf_counter()
                run_stream_hook_pass(
                    model, sketches, train_data, tokenizer, device, mode="update_sketch",
                    r=adapters[0].r, max_source_len=task["max_source_len"], max_target_len=task["max_new_tokens"],
                )
                sketch_secs.append(time.perf_counter() - ts0)
            elif method == "ewclora_clean":
                ts0 = time.perf_counter()
                update_ewc_diagonal_fisher(
                    model, adapters, train_data, tokenizer, device,
                    micro_bs=min(micro_bs, 8), max_source_len=task["max_source_len"],
                    max_target_len=task["max_new_tokens"], keep_on_gpu=ewc_keep_on_gpu,
                )
                sketch_secs.append(time.perf_counter() - ts0)

        # 8. Evaluate row t_idx:
        #    `diag_last` evaluates ONLY newly learned diagonal R[t,t] for t < T-1 and full final row R[T-1, 0..T-1]
        #    (2T-1 total evals -> exact AA, OP, LA, BWT & Fgt!). `full_matrix` evaluates all T(T+1)/2 cells for Fig E1a/E5.
        eval_all_j = (eval_split == "test" and eval_mode == "full_matrix") or (t_idx == T_run - 1)
        j_indices = list(range(t_idx + 1)) if eval_all_j else [t_idx]
        for j in j_indices:
            tj = tasks[j]
            sc, _ = call_eval_oom_safe(
                evaluate_task_split, eval_bs, model, tokenizer, tj[eval_split], tj["metric"], device,
                max_source_len=tj["max_source_len"], max_new_tokens=tj["max_new_tokens"],
            )
            R_matrix[t_idx][j] = sc

        # 9. Stale-Sketch Subspace Capture Audit on Task-0 true activations (logged ONLY on canonical 8B `long15` `vr_whiten_adamw`)
        if (
            eval_split == "test"
            and eval_mode == "full_matrix"
            and t_idx >= 1
            and method == "vr_whiten_adamw"
            and sk_mode == "vr_fd"
            and len(tasks) == 15
        ):
            true_t0 = run_stream_hook_pass(
                model, sketches, tasks[0]["train"][:512], tokenizer, device, mode="true_topr",
                r=adapters[0].r, max_source_len=tasks[0]["max_source_len"],
                max_target_len=tasks[0]["max_new_tokens"], probe_layers=p_layers,
            )
            cap_row: Dict[str, float] = {}
            for li in p_layers:
                caps_l = [
                    sketches[(li, sn)].compute_subspace_energy_capture(true_t0[(li, sn)])
                    for sn in ("attn_in", "o_in", "mlp_in", "down_in")
                    if (li, sn) in true_t0
                ]
                cap_row[f"layer_{li + 1}"] = round(float(np.mean(caps_l)) if caps_l else 0.0, 4)
            stale_capture_by_task[f"task_{t_idx + 1}"] = cap_row

        # 10. Fast MMLU-mini Trajectory Probe during TRACE (`Figure E2c` 5-method ladder only)
        if track_mmlu_mini and retention_data.get("mmlu_mini"):
            m_mini, _ = call_eval_oom_safe(evaluate_mmlu_loglik, eval_bs, model, tokenizer, retention_data["mmlu_mini"], device)
            mmlu_mini_traj.append({"task_done": t_idx + 1, "mmlu_mini_acc": m_mini})

        if eval_split == "test":
            row_vals = [float(v) for v in R_matrix[t_idx][: t_idx + 1] if v is not None]
            write_live_heartbeat(
                out_dir,
                {
                    "phase": "task_eval_done",
                    "method": method,
                    "completed_task": f"{t_idx + 1}/{T_run} ({task['name']})",
                    "diag_plasticity_score": R_matrix[t_idx][t_idx],
                    "avg_acc_so_far": round(float(np.mean(row_vals)), 2) if row_vals else 0.0,
                    "latest_mmlu_mini": mmlu_mini_traj[-1]["mmlu_mini_acc"] if mmlu_mini_traj else None,
                    "last_task_dW_fro": per_task_fro[-1] if per_task_fro else 0.0,
                },
            )

        # 11. Save compact BF16 midpoint checkpoint (`t_idx == 3`) on long `TRACE` runs (avoids slow HDD write stalls!)
        if (
            is_trace_test
            and method != "mlora_dense_oracle"
            and ckpt_path is not None
            and t_idx == 3
            and get_disk_free_gb(ckpt_path) >= 30.0
        ):
            tmp_ck = ckpt_path.with_suffix(".pt.tmp")
            tmp_ck.unlink(missing_ok=True)
            torch.save(
                {
                    "completed_task_idx": t_idx,
                    "merged_weights": {
                        ad.adapter_key: ad.base_layer.weight.data.detach().to(dtype=torch.bfloat16, device="cpu")
                        for ad in adapters
                    },
                    "olora_hist_A": {ad.adapter_key: ad.olora_hist_A for ad in adapters if ad.olora_hist_A},
                    "ewc_fisher": {
                        ad.adapter_key: ad.ewc_fisher_W.detach().to(dtype=torch.bfloat16, device="cpu")
                        for ad in adapters
                        if ad.ewc_fisher_W is not None
                    },
                    "slao_state": {
                        ad.adapter_key: {"Bm": ad.slao_B_merge, "Am": ad.slao_A_merge, "Bf": ad.slao_B_last_ft, "Af": ad.slao_A_last_ft}
                        for ad in adapters
                        if ad.slao_B_merge is not None
                    },
                    "sketches": {f"{li}::{sn}": sk.state_dict_cpu() for (li, sn), sk in sketches.items()},
                    "R_matrix": R_matrix,
                    "per_task_fro": per_task_fro,
                    "per_task_spec": per_task_spec,
                    "per_task_erank": per_task_erank,
                    "per_task_svals": per_task_svals,
                    "per_task_adapter_fros": per_task_adapter_fros,
                    "residual_var_traj": residual_var_traj,
                    "stale_capture_by_task": stale_capture_by_task,
                    "mmlu_mini_traj": mmlu_mini_traj,
                },
                tmp_ck,
            )
            os.replace(tmp_ck, ckpt_path)

    # Final Post-Merge Retention Evaluation (`MMLU 5-shot` + `GSM8K 8-shot CoT`) on `TRACE`
    mmlu_5shot = 0.0
    mmlu_by_subj: Dict[str, float] = {}
    gsm8k_em = 0.0
    gsm8k_preds: List[Dict[str, Any]] = []
    if is_trace_test and retention_data.get("mmlu_full"):
        mmlu_5shot, mmlu_by_subj = call_eval_oom_safe(
            evaluate_mmlu_loglik, max(16, eval_bs // 2), model, tokenizer, retention_data["mmlu_full"], device
        )
        gsm8k_em, gsm8k_preds = call_eval_oom_safe(
            evaluate_gsm8k_cot, max(16, eval_bs // 3), model, tokenizer, retention_data["gsm8k"], device
        )

    # Compute exact persistent state size in MB across all streams + method-specific stores
    sketch_bytes = sum(sk.persistent_nbytes() for sk in sketches.values())
    extra_bytes = sum(ad.persistent_extra_nbytes(method) for ad in adapters)
    state_mb = round((sketch_bytes + extra_bytes) / (1024.0 * 1024.0), 3)

    summ = compute_cl_summary_metrics(R_matrix)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if (device.type == "cuda" and torch.cuda.is_available()) else 0.0
    mean_svals = (
        [round(float(x), 5) for x in np.mean(np.array(per_task_svals), axis=0).tolist()]
        if per_task_svals
        else [0.0] * adapters[0].r
    )

    if ckpt_path is not None and ckpt_path.is_file():
        ckpt_path.unlink(missing_ok=True)

    return {
        **summ,
        "MMLU_5shot": mmlu_5shot,
        "GSM8K_cot": gsm8k_em,
        "R_matrix": R_matrix,
        "mean_global_dW_fro": round(float(np.mean(per_task_fro)) if per_task_fro else 0.0, 5),
        "mean_dW_spec": round(float(np.mean(per_task_spec)) if per_task_spec else 0.0, 5),
        "mean_erank_renyi2": round(float(np.mean(per_task_erank)) if per_task_erank else 0.0, 4),
        "persistent_state_mb": state_mb,
        "train_step_ms_median": round(float(np.median(step_latencies_ms)) if step_latencies_ms else 0.0, 2),
        "sketch_update_sec_mean": round(float(np.mean(sketch_secs)) if sketch_secs else 0.0, 2),
        "thin_svd_ms_mean": round(float(np.mean(thin_svd_ms_tasks)) if thin_svd_ms_tasks else 0.0, 3),
        "peak_vram_gb": round(peak_vram, 3),
        "wall_sec": round(time.perf_counter() - t_wall_start, 2),
        "mmlu_by_subject": mmlu_by_subj,
        "gsm8k_preds": gsm8k_preds,
        "mmlu_mini_traj": mmlu_mini_traj,
        "layer_telemetry": {
            "per_task_global_dW_fro": per_task_fro,
            "per_task_mean_spec": per_task_spec,
            "per_task_mean_erank_renyi2": per_task_erank,
            "mean_norm_singular_spectrum": mean_svals,
            "residual_diag_var_ratio": residual_var_traj,
            "stale_sketch_capture_by_task_and_layer": stale_capture_by_task,
            "per_task_adapter_fros": per_task_adapter_fros,
        },
    }


def calibrate_or_load_lr(
    calib_dir: Path,
    backbone: str,
    benchmark: str,
    method: str,
    schedule: str,
    model: nn.Module,
    tokenizer: Any,
    adapters: List[ContinualLoRALinear],
    sketches: Dict[Tuple[int, str], StreamSubspaceSketch],
    init_weights_cpu: Dict[str, torch.Tensor],
    data_root: Path,
    effective_bs: int,
    micro_bs: int,
    eval_bs: int,
    olora_l1: float,
    olora_l2: float,
    ewc_lambda: float,
    device: torch.device,
    ewc_keep_on_gpu: bool = False,
    calib_suffix: str = "",
) -> float:
    """Selects `best_lr` once on canonical first order Tasks 1-2 IID Validation AA and caches to JSON."""
    if method == "zeroshot_base":
        return 0.0
    # `std_cl` and `long15` both draw 1k/task 1-epoch classification tasks from `CL_Benchmark` (`max_len=512`),
    # so sharing `cl_cls` calibration avoids duplicate sweeps while keeping `trace` and every method/rung independent!
    bench_family = "cl_cls" if benchmark in {"std_cl", "long15"} else benchmark
    calib_key = f"{backbone}__{bench_family}__{method}__{schedule}{calib_suffix}"
    calib_file = calib_dir / f"{calib_key}.json"
    calib_dir.mkdir(parents=True, exist_ok=True)
    if calib_file.is_file():
        return float(json.loads(calib_file.read_text(encoding="utf-8"))["best_lr"])

    first_order = "order_1" if bench_family == "cl_cls" else "order_trace"
    raw_cal_tasks = load_benchmark_tasks("std_cl" if bench_family == "cl_cls" else "trace", first_order, data_root=data_root)[:2]
    # Subsample Task 1-2 calibration splits to <=512 train (8 steps/ep) & <=128 IID val items per task
    cal_tasks: List[Dict[str, Any]] = []
    rng_cal = random.Random(2026)
    for ct in raw_cal_tasks:
        ct_copy = dict(ct)
        tr_sub = list(ct["train"])
        va_sub = list(ct["val"])
        if len(tr_sub) > 512:
            rng_cal.shuffle(tr_sub)
            tr_sub = tr_sub[:512]
        if len(va_sub) > 128:
            rng_cal.shuffle(va_sub)
            va_sub = va_sub[:128]
        ct_copy["train"] = tr_sub
        ct_copy["val"] = va_sub
        ct_copy["epochs"] = min(int(ct["epochs"]), 2)
        cal_tasks.append(ct_copy)
    if method in MUON_FAMILY_METHODS:
        grid = MUON_LR_GRID
    elif method == "loraplus_adamw":
        grid = LORAPLUS_LR_GRID
    else:
        grid = ADAMW_LR_GRID

    partial_file = calib_dir / f"{calib_key}.partial.json"
    grid_res: Dict[str, Dict[str, float]] = (
        json.loads(partial_file.read_text(encoding="utf-8")) if partial_file.is_file() else {}
    )

    print(f"[Calibration] {calib_key} on {first_order} Tasks 1-2 IID Val...", flush=True)
    for lr_cand in grid:
        k_str = f"{lr_cand:.0e}"
        if k_str in grid_res:
            continue
        try:
            res_c = run_sequence(
                model=model,
                tokenizer=tokenizer,
                adapters=adapters,
                sketches=sketches,
                init_weights_cpu=init_weights_cpu,
                tasks=cal_tasks,
                retention_data={},
                method=method,
                base_lr=lr_cand,
                schedule=schedule,
                seed=2026,
                effective_bs=effective_bs,
                micro_bs=micro_bs,
                eval_bs=eval_bs,
                olora_l1=olora_l1,
                olora_l2=olora_l2,
                ewc_lambda=ewc_lambda,
                device=device,
                eval_split="val",
                max_tasks_to_run=2,
                ewc_keep_on_gpu=ewc_keep_on_gpu,
            )
            grid_res[k_str] = {
                "lr": lr_cand,
                "val12_AA": res_c["AA"],
                "val12_LA": res_c["LA"],
                "val12_BWT": res_c["BWT"],
                "wall_sec": res_c["wall_sec"],
            }
            print(f"  lr={lr_cand:.0e} -> Val12 AA={res_c['AA']:.2f}% ({res_c['wall_sec']:.1f}s)", flush=True)
        except FloatingPointError as nan_exc:
            print(f"  lr={lr_cand:.0e} -> DIVERGED ({nan_exc}); marking Val12 AA=-1.0", flush=True)
            grid_res[k_str] = {"lr": lr_cand, "val12_AA": -1.0, "val12_LA": -1.0, "val12_BWT": -100.0, "wall_sec": 0.0}
        partial_file.write_text(json.dumps(grid_res, indent=2), encoding="utf-8")

    best_entry = max(grid_res.values(), key=lambda x: (x["val12_AA"], -x["lr"]))
    best_lr = float(best_entry["lr"])
    tmp_f = calib_file.with_suffix(".json.tmp")
    tmp_f.write_text(json.dumps({"best_lr": best_lr, "grid": grid_res}, indent=2), encoding="utf-8")
    os.replace(tmp_f, calib_file)
    partial_file.unlink(missing_ok=True)
    return best_lr


_VRAM_CAP_BYTES: Optional[int] = None


def run_vram24g_certification(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> None:
    """
    Executes `B0_vram24g_cert` (`Table 4`): physically caps CUDA allocator at 24.0 GB via
    `torch.cuda.set_per_process_memory_fraction(24.0 / total_gb)`, enables `gradient_checkpointing`,
    and measures exact `peak_vram_gb`, steady-state `step_ms`, `sketch_sec`, and pre/post-merge `infer_tok_s`.
    """
    global _VRAM_CAP_BYTES
    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        total_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**3)
        if total_gb > 24.0:
            _VRAM_CAP_BYTES = int(24.0 * (1024**3))
            torch.cuda.set_per_process_memory_fraction(min(1.0, 24.0 / total_gb), device=dev_idx)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = resolve_model_path(args.backbone, Path(args.models_root))
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to(device)

        # Special test: `mlora_dense_gpu_oom` attempts to hold 32.75 GB dense Gram covariances in GPU VRAM under 24GB cap!
        if args.method == "mlora_dense_gpu_oom":
            dense_grams = []
            for block in model.model.layers:
                for d_in in (
                    block.self_attn.q_proj.in_features,
                    block.self_attn.o_proj.in_features,
                    block.mlp.gate_proj.in_features,
                    block.mlp.down_proj.in_features,
                ):
                    dense_grams.append(torch.zeros((d_in, d_in), dtype=torch.float32, device=device))
            raise RuntimeError("Unexpectedly fit 32.75 GB + 16.1 GB inside 24 GB cap!")

        # Measure unwrapped base model throughput BEFORE wrapping (`min_new_tokens=64` avoids EOS length confounds)
        model.eval()
        prompt_ids = torch.randint(10, 1000, (8, 256), device=device)
        prompt_msk = torch.ones_like(prompt_ids)
        with torch.no_grad():
            _ = model.generate(
                input_ids=prompt_ids, attention_mask=prompt_msk, max_new_tokens=8, min_new_tokens=8, do_sample=False, use_cache=True
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        tb0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(
                input_ids=prompt_ids, attention_mask=prompt_msk, max_new_tokens=64, min_new_tokens=64, do_sample=False, use_cache=True
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        base_tok_s = round((8 * 64) / max(time.perf_counter() - tb0, 1e-6), 2)

        model.gradient_checkpointing_enable()

        sk_mode = method_to_sketch_mode(args.method)
        eff_cm_cert = 0.0 if args.method == "vr_whiten_unclipped_adamw" else float(args.clip_mult)
        adapters, sketches, _ = wrap_causal_lm_for_cl(
            model,
            r=args.lora_r,
            alpha=2.0 * args.lora_r,
            sketch_k=args.sketch_k,
            beta0=args.beta0,
            clip_mult=eff_cm_cert,
            sketch_mode=sk_mode,
        )
        tasks = load_benchmark_tasks("trace", "order_trace", data_root=Path(args.data_root))
        t0_data = tasks[0]["train"][:512]

        # Pre-populate non-empty historical state (simulating mid-stream Task t >= 2!)
        t_sk0 = time.perf_counter()
        thin_svd_ms_total = 0.0
        thin_svd_gflops_total = 0.0
        if sk_mode != "none":
            run_stream_hook_pass(
                model, sketches, t0_data, tokenizer, device, mode="update_sketch",
                r=args.lora_r, batch_size=8, max_source_len=896, max_target_len=128,
            )
            for sk in sketches.values():
                w_info = sk.build_whitener(device=device, dtype=torch.float32)
                thin_svd_ms_total += float(w_info.get("thin_svd_ms", 0.0))
                thin_svd_gflops_total += float(w_info.get("thin_svd_gflops", 0.0))
        sketch_sec = round(time.perf_counter() - t_sk0, 2)

        inflora_b = (
            run_stream_hook_pass(
                model, sketches, t0_data, tokenizer, device, mode="inflora_init",
                r=args.lora_r, batch_size=8, max_source_len=896, max_target_len=128,
            )
            if args.method in {"inflora_clean", "inflora_orig"}
            else {}
        )
        for i, ad in enumerate(adapters):
            _, sname = TARGET_STREAM_MAP[ad.proj_name]
            if args.method in {"olora_clean", "olora_orig"}:
                ad.olora_hist_A = [torch.randn((args.lora_r, ad.d_in), dtype=torch.float32) for _ in range(7)]
            ad.init_for_task(args.method, task_idx=1, seed=42 + i, inflora_A_init=inflora_b.get((ad.layer_idx, sname)))

        opt = ContinualOptimizer(adapters, method=args.method, lr=1e-4, total_steps=60)
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        step_ms_list = []
        pool = (t0_data * 10)[: 60 * args.effective_bs]
        for s_i in range(25):
            chunk = pool[s_i * args.effective_bs : (s_i + 1) * args.effective_bs]
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            execute_effective_step(
                model, adapters, opt, chunk, tokenizer, args.micro_bs, 896, 128,
                args.method, 1, args.olora_l1, 0.0, args.ewc_lambda, device,
            )
            torch.cuda.synchronize(device)
            if s_i >= 5:
                step_ms_list.append((time.perf_counter() - ts) * 1000.0)

        peak_gb = round(float(torch.cuda.max_memory_allocated(device) / (1024**3)), 3)

        # Statically merge into base weights, restore vanilla `nn.Linear`, and measure post-merge throughput
        model.gradient_checkpointing_disable()
        model.eval()
        for ad in adapters:
            ad.merge_and_collect_stats(method=args.method, task_idx=1)
            blk = model.model.layers[ad.layer_idx]
            parent = blk.self_attn if ad.proj_name in {"q_proj", "k_proj", "v_proj", "o_proj"} else blk.mlp
            setattr(parent, ad.proj_name, ad.base_layer)
        with torch.no_grad():
            _ = model.generate(
                input_ids=prompt_ids, attention_mask=prompt_msk, max_new_tokens=8, min_new_tokens=8, do_sample=False, use_cache=True
            )
        torch.cuda.synchronize(device)
        ti0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(
                input_ids=prompt_ids, attention_mask=prompt_msk, max_new_tokens=64, min_new_tokens=64, do_sample=False, use_cache=True
            )
        torch.cuda.synchronize(device)
        merged_tok_s = round((8 * 64) / max(time.perf_counter() - ti0, 1e-6), 2)
        overhead_pct = round(100.0 * (base_tok_s - merged_tok_s) / max(base_tok_s, 1e-6), 2)

        sketch_bytes = sum(sk.persistent_nbytes() for sk in sketches.values())
        extra_bytes = sum(ad.persistent_extra_nbytes(args.method) for ad in adapters)
        state_mb = round((sketch_bytes + extra_bytes) / (1024.0 * 1024.0), 3)

        prof = {
            "method": args.method,
            "oom_under_24gb": 0.0,
            "persistent_state_mb": state_mb,
            "peak_vram_24g_cap_gb": peak_gb,
            "train_step_ms_median": round(float(np.median(step_ms_list)), 2),
            "sketch_update_sec": sketch_sec,
            "thin_svd_ms_total": round(thin_svd_ms_total, 3),
            "thin_svd_gflops_total": round(thin_svd_gflops_total, 4),
            "base_infer_tok_per_s": base_tok_s,
            "merged_infer_tok_per_s": merged_tok_s,
            "infer_overhead_pct": overhead_pct,
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        prof = {
            "method": args.method,
            "oom_under_24gb": 1.0,
            "persistent_state_mb": 32750.0,
            "peak_vram_24g_cap_gb": 24.0,
            "train_step_ms_median": -1.0,
            "sketch_update_sec": -1.0,
            "base_infer_tok_per_s": 0.0,
            "merged_infer_tok_per_s": 0.0,
            "infer_overhead_pct": 0.0,
        }

    (out_dir / "system_profile_24gb.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="Atomic continual learning experiment runner.")
    p.add_argument("--condition-id", required=True)
    p.add_argument("--mode", default="train_eval", choices=["train_eval", "vram24g_cert"])
    p.add_argument("--backbone", default="llama3_1_8b")
    p.add_argument("--benchmark", default="std_cl", choices=["std_cl", "long15", "trace"])
    p.add_argument("--order", default="order_1")
    p.add_argument("--method", required=True)
    p.add_argument("--schedule", default="const", choices=["const", "tdecay"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--sketch-k", type=int, default=64)
    p.add_argument("--beta0", type=float, default=0.05)
    p.add_argument("--clip-mult", type=float, default=3.0, help="Soft token-norm clipping multiplier (<=0 disables clipping).")
    p.add_argument("--lr", type=float, default=-1.0, help="If <=0, auto-calibrates/loads on Task 1-2 IID Val.")
    p.add_argument("--effective-bs", type=int, default=64)
    p.add_argument("--micro-bs", type=int, default=16)
    p.add_argument("--eval-bs", type=int, default=128)
    p.add_argument("--eval-mode", default="diag_last", choices=["diag_last", "full_matrix"])
    p.add_argument("--skip-mmlu-mini-traj", action="store_true", help="Skip 9 intermediate MMLU-mini probes during TRACE.")
    p.add_argument("--olora-l1", type=float, default=0.5)
    p.add_argument("--olora-l2", type=float, default=0.0)
    p.add_argument("--ewc-lambda", type=float, default=1e4)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--norm-match-ref-dir", default="", help="Path to VR-WhitenLoRA run dir for Norm-Matched IncLoRA.")
    p.add_argument("--data-root", default="data")
    p.add_argument("--models-root", default="models")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    assert args.effective_bs % args.micro_bs == 0, (
        f"Conditional equivalence violation: effective_bs={args.effective_bs} not divisible by micro_bs={args.micro_bs}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disk space & stale temp-file hygiene guard
    if out_dir.parent.is_dir():
        for stale_tmp in out_dir.parent.rglob("*.pt.tmp"):
            stale_tmp.unlink(missing_ok=True)
    free_gb = get_disk_free_gb(out_dir)
    if free_gb < 10.0:
        raise RuntimeError(f"[DISK_LOW_GUARD] Only {free_gb:.2f} GiB free at {out_dir}; refusing to risk disk full!")

    # Load persisted conditionally-equivalent OOM backoff state if a prior attempt backed off
    backoff_file = out_dir / "oom_backoff.json"
    if backoff_file.is_file():
        bk = json.loads(backoff_file.read_text(encoding="utf-8"))
        args.micro_bs = max(1, min(args.micro_bs, int(bk.get("micro_bs", args.micro_bs))))
        args.eval_bs = max(4, min(args.eval_bs, int(bk.get("eval_bs", args.eval_bs))))
        if bk.get("grad_checkpointing"):
            args.grad_checkpointing = True
        print(
            f"[OOM Backoff Loaded] micro_bs={args.micro_bs}, eval_bs={args.eval_bs}, grad_ckpt={args.grad_checkpointing}",
            flush=True,
        )

    if args.mode == "vram24g_cert":
        run_vram24g_certification(args, out_dir, device)
        return 0

    data_root = Path(args.data_root)
    models_root = Path(args.models_root)
    model_path = resolve_model_path(args.backbone, models_root)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Run {args.condition_id}] Loading {model_path} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
        trust_remote_code=True,
    ).to(device)
    # `mlora_dense_oracle` (15.25 GiB BF16 whiteners) and `ewclora_clean` (13.0 GiB BF16 Fisher)
    # hold full-matrix state on GPU; activation checkpointing preserves exact gradients within 48GB!
    if args.grad_checkpointing or args.method in {"mlora_dense_oracle", "ewclora_clean"}:
        model.gradient_checkpointing_enable()

    tasks = load_benchmark_tasks(args.benchmark, args.order, data_root=data_root)
    retention_data = load_mmlu_and_gsm8k(data_root) if args.benchmark == "trace" else {}

    sk_mode = method_to_sketch_mode(args.method)
    eff_clip_mult = 0.0 if args.method == "vr_whiten_unclipped_adamw" else float(args.clip_mult)
    adapters, sketches, init_weights_cpu = wrap_causal_lm_for_cl(
        model,
        r=args.lora_r,
        alpha=2.0 * float(args.lora_r),
        sketch_k=args.sketch_k,
        beta0=args.beta0,
        clip_mult=eff_clip_mult,
        sketch_mode=sk_mode,
        total_tasks_hint=len(tasks),
    )

    # Keep 13.0 GiB BF16 EWC Fisher in GPU VRAM when GPU >= 42GB (with grad_ckpt enabled -> ~31.5 GiB peak VRAM, <10ms/step!)
    ewc_gpu_ok = False
    if device.type == "cuda":
        tot_vram = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        ewc_gpu_ok = tot_vram >= 42.0

    calib_dir = out_dir.parent.parent / "lr_calibrations"
    # Optimizer-family unified LR protocol:
    # - All standard AdamW continual LoRA methods share ONE unified base LR per (backbone, benchmark_family)
    #   (calibrated once on `inclora_adamw`, `const`), preventing noisy 200-sample per-method LR divergence.
    # - Distinct optimizer-scale families (`Muon` and `LoRA+`) retain independent calibration.
    def _canonical_calib_target(meth: str, sched: str) -> Tuple[str, str]:
        if meth in MUON_FAMILY_METHODS or meth in {"loraplus_adamw", "zeroshot_base"}:
            return meth, sched
        return "inclora_adamw", "const"

    calib_method_key, calib_sched_key = _canonical_calib_target(args.method, args.schedule)
    if args.lr > 0:
        best_lr = args.lr
    else:
        # Sensitivity sweeps (`r != 8` or `k != 64` or `beta0 != 0.05`) reuse canonical r=8, k=64 LR for pure single-factor isolation
        best_lr = calibrate_or_load_lr(
            calib_dir, args.backbone, args.benchmark, calib_method_key, calib_sched_key,
            model, tokenizer, adapters, sketches, init_weights_cpu, data_root,
            args.effective_bs, args.micro_bs, args.eval_bs,
            args.olora_l1, 0.0, args.ewc_lambda, device,
            ewc_keep_on_gpu=ewc_gpu_ok,
        )

    norm_profile: Optional[List[Dict[str, float]]] = None
    if args.method == "norm_matched_inclora" and args.norm_match_ref_dir:
        ref_tel = Path(args.norm_match_ref_dir) / "layer_telemetry.json"
        if ref_tel.is_file():
            norm_profile = json.loads(ref_tel.read_text(encoding="utf-8")).get("per_task_adapter_fros")

    run_method_exec = "inclora_adamw" if args.method == "norm_matched_inclora" else args.method
    res: Optional[Dict[str, Any]] = None
    for oom_attempt in range(3):
        try:
            res = run_sequence(
                model=model,
                tokenizer=tokenizer,
                adapters=adapters,
                sketches=sketches,
                init_weights_cpu=init_weights_cpu,
                tasks=tasks,
                retention_data=retention_data,
                method=run_method_exec,
                base_lr=best_lr,
                schedule=args.schedule,
                seed=args.seed,
                effective_bs=args.effective_bs,
                micro_bs=args.micro_bs,
                eval_bs=args.eval_bs,
                olora_l1=args.olora_l1,
                olora_l2=args.olora_l2,
                ewc_lambda=args.ewc_lambda,
                device=device,
                eval_split="test",
                eval_mode=args.eval_mode,
                out_dir=out_dir,
                norm_match_profile=norm_profile,
                ewc_keep_on_gpu=ewc_gpu_ok,
                clip_mult=eff_clip_mult,
                skip_mmlu_mini_traj=bool(args.skip_mmlu_mini_traj),
            )
            break
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            args.grad_checkpointing = True
            args.micro_bs = max(1, args.micro_bs // 2)
            args.eval_bs = max(4, args.eval_bs // 2)
            backoff_file.write_text(
                json.dumps({"micro_bs": args.micro_bs, "eval_bs": args.eval_bs, "grad_checkpointing": True}, indent=2),
                encoding="utf-8",
            )
            can_retry_cleanly = bool(init_weights_cpu) or (out_dir / "task_ckpt.pt").is_file()
            if oom_attempt == 2 or not can_retry_cleanly:
                raise
            print(
                f"[Outer OOM Resume {oom_attempt + 1}/3] Saved backoff (micro_bs={args.micro_bs}, eval_bs={args.eval_bs}, "
                f"grad_ckpt=True) and resuming from task_ckpt.pt!",
                flush=True,
            )
    assert res is not None

    metrics_payload = {
        "condition_id": args.condition_id,
        "backbone": args.backbone,
        "benchmark": args.benchmark,
        "order": args.order,
        "method": args.method,
        "schedule": args.schedule,
        "seed": args.seed,
        "lora_r": args.lora_r,
        "sketch_k": args.sketch_k,
        "beta0": args.beta0,
        "clip_mult": eff_clip_mult,
        "selected_lr": best_lr,
        "AA": res["AA"],
        "OP": res["OP"],
        "LA": res["LA"],
        "BWT": res["BWT"],
        "Fgt": res["Fgt"],
        "MMLU_5shot": res["MMLU_5shot"],
        "GSM8K_cot": res["GSM8K_cot"],
        "mean_global_dW_fro": res["mean_global_dW_fro"],
        "mean_dW_spec": res.get("mean_dW_spec", 0.0),
        "mean_erank_renyi2": res["mean_erank_renyi2"],
        "persistent_state_mb": res["persistent_state_mb"],
        "train_step_ms_median": res["train_step_ms_median"],
        "sketch_update_sec_mean": res["sketch_update_sec_mean"],
        "thin_svd_ms_mean": res.get("thin_svd_ms_mean", 0.0),
        "peak_vram_gb": res["peak_vram_gb"],
        "wall_sec": res["wall_sec"],
    }

    (out_dir / "task_matrix.json").write_text(
        json.dumps({"tasks": [t["name"] for t in tasks], "R_matrix": res["R_matrix"]}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "layer_telemetry.json").write_text(
        json.dumps(res["layer_telemetry"], indent=2),
        encoding="utf-8",
    )
    if res.get("mmlu_mini_traj"):
        (out_dir / "mmlu_mini_traj.json").write_text(
            json.dumps(res["mmlu_mini_traj"], indent=2),
            encoding="utf-8",
        )
    if res.get("mmlu_by_subject"):
        (out_dir / "mmlu_by_subject.json").write_text(
            json.dumps(res["mmlu_by_subject"], indent=2),
            encoding="utf-8",
        )
    if res.get("gsm8k_preds"):
        with (out_dir / "gsm8k_preds.jsonl").open("w", encoding="utf-8") as f:
            for row in res["gsm8k_preds"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    tmp_m = out_dir / "metrics.json.tmp"
    tmp_m.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    os.replace(tmp_m, out_dir / "metrics.json")

    print(
        f"[Completed {args.condition_id}] AA/OP={res['AA']:.2f}% | LA={res['LA']:.2f}% | "
        f"BWT={res['BWT']:+.2f}% | MMLU={res['MMLU_5shot']:.2f}% | GSM8K={res['GSM8K_cot']:.2f}% | "
        f"VRAM={res['peak_vram_gb']:.2f}GB ({res['wall_sec']:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

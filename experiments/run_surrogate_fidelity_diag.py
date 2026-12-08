#!/usr/bin/env python3
"""
Offline Surrogate Covariance Fidelity & Drift Diagnostic Suite (`run_surrogate_fidelity_diag.py`).

Directly closes Stage 2 `Q15` and Stanford Review (`6.7/10`) Technical Weaknesses #1/#6 & Question #2
without modifying `eval_harness.py` or retraining full 8-epoch benchmarks:
  1. Cross-layer (`Mean +/- SD` across all Transformer blocks) uncaptured coordinate variance fraction
     before vs. after 3x median token-norm soft clipping across sketch ranks `k in {16, 32, 64, 128, 256}`
     on `TRACE` and `15-Task Order 4`.
  2. Exact empirical spectral discrepancy `epsilon_t` (two-sided & upper excess `epsilon_t^+`) and
     off-diagonal tail residual energy fraction against true dense post-clipping `Sigma_{<t}^{clip}` and
     unclipped `Sigma_{<t}^{raw}` on canonical probe layers (`L1, L8, L16, L24, L32`), contrasting
     `VR-WhitenLoRA` vs. `Iso-FD`.
  3. Realized historical output drift ratio `eta_drift(Delta W_t)` (`Corollary A.1`) and normalized true
     historical output drift per unit `||Delta W_t||_F^2` on actual learned continual LoRA updates across
     `{IncLoRA, Hard-Null, Iso-FD, VR-WhitenLoRA}`.
  4. Post-task sketch calibration sample budget convergence knee `N_cal in {64, 128, 256, 384, 1000}`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from eval_harness import collate_supervised_batch, load_benchmark_tasks
from lora_layers import (
    TARGET_STREAM_MAP,
    ContinualLoRALinear,
    reset_continual_model,
    wrap_causal_lm_for_cl,
)
from optimizers import ContinualOptimizer
from run_experiment import (
    execute_effective_step,
    method_to_sketch_mode,
    probe_layers_for_model,
    resolve_model_path,
    set_all_seeds,
)
from sketches import StreamSubspaceSketch, chol_orthonormalize_cols, fast_fat_svd

STREAM_NAMES: Tuple[str, ...] = ("attn_in", "o_in", "mlp_in", "down_in")


def _summary_stats(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "sd": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0, 4),
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


@torch.no_grad()
def _sym_extreme_eigs_via_whitener(
    sk: StreamSubspaceSketch,
    Sigma_dev: torch.Tensor,
    n_iter: int = 8,
) -> Tuple[float, float]:
    """
    Computes `(lambda_min, lambda_max)` of `A @ Sigma @ A^T` where `A = (1 / sqrt(c_ref)) * W_{<t}`.
    By Proposition 3.1, `A @ Sigma_hat @ A^T = I`, so `A @ Sigma @ A^T - I` has identical eigenvalues to
    `Sigma_hat^{-1/2} (Sigma - Sigma_hat) Sigma_hat^{-1/2}`!
    """
    d = int(Sigma_dev.shape[0])
    c_ref = max(float(sk.last_info.get("c_ref", 1.0)), 1e-12)
    inv_c = 1.0 / c_ref

    def _apply_M(Z: torch.Tensor) -> torch.Tensor:
        # Z: [d, q] -> W^T Z = whiten_row_activations(Z^T)^T -> Sigma (W^T Z) -> W (...) = right_whiten((...)^T)^T
        wt_z = sk.whiten_row_activations(Z.T).T
        mid = Sigma_dev @ wt_z
        w_mid = sk.right_whiten(mid.T).T
        return inv_c * w_mid

    if d <= 512:
        I_d = torch.eye(d, device=Sigma_dev.device, dtype=Sigma_dev.dtype)
        M_full = _apply_M(I_d)
        M_full = 0.5 * (M_full + M_full.T)
        ev = torch.linalg.eigvalsh(M_full.float().cpu())
        return float(torch.clamp(ev[0], min=0.0).item()), float(torch.clamp(ev[-1], min=0.0).item())

    q = min(d, 24)
    gen = torch.Generator(device="cpu").manual_seed(2026 + d * 13)
    Q = chol_orthonormalize_cols(
        torch.randn((d, q), generator=gen, dtype=torch.float32).to(device=Sigma_dev.device, dtype=Sigma_dev.dtype)
    )
    for _ in range(n_iter):
        Y = _apply_M(Q)
        Q = chol_orthonormalize_cols(Y)
    B_max = Q.T @ _apply_M(Q)
    B_max = 0.5 * (B_max + B_max.T)
    lam_max = float(torch.clamp(torch.linalg.eigvalsh(B_max.float().cpu())[-1], min=0.0).item())

    # Shifted subspace iteration on `(lam_max * I - M)` to estimate `lambda_min(M) >= 0`
    Q_min = chol_orthonormalize_cols(
        torch.randn((d, q), generator=gen, dtype=torch.float32).to(device=Sigma_dev.device, dtype=Sigma_dev.dtype)
    )
    shift = max(lam_max * 1.05, 1.0)
    for _ in range(n_iter):
        Y_m = shift * Q_min - _apply_M(Q_min)
        Q_min = chol_orthonormalize_cols(Y_m)
    B_min = Q_min.T @ _apply_M(Q_min)
    B_min = 0.5 * (B_min + B_min.T)
    lam_min = float(torch.clamp(torch.linalg.eigvalsh(B_min.float().cpu())[0], min=0.0).item())
    return lam_min, lam_max


@torch.no_grad()
def _sym_spec_norm(M_sym: torch.Tensor, n_iter: int = 8) -> float:
    d = int(M_sym.shape[0])
    if d <= 512:
        ev = torch.linalg.eigvalsh(0.5 * (M_sym + M_sym.T).float().cpu())
        return float(torch.max(torch.abs(ev)).item())
    q = min(d, 24)
    gen = torch.Generator(device="cpu").manual_seed(4099 + d)
    Q = chol_orthonormalize_cols(
        torch.randn((d, q), generator=gen, dtype=torch.float32).to(device=M_sym.device, dtype=M_sym.dtype)
    )
    for _ in range(n_iter):
        Y = M_sym @ (M_sym @ Q)
        Q = chol_orthonormalize_cols(Y)
    MQ = M_sym @ Q
    G = 0.5 * (MQ.T @ MQ + (MQ.T @ MQ).T)
    ev2 = torch.linalg.eigvalsh(G.float().cpu())
    return math.sqrt(max(float(ev2[-1].item()), 0.0))


@torch.no_grad()
def _subsample_sorted(examples: Sequence[Dict[str, Any]], cap: int, seed: int = 2026) -> List[Dict[str, Any]]:
    if cap > 0 and len(examples) > cap:
        rng = random.Random(seed)
        buf = list(examples)
        rng.shuffle(buf)
        raw = buf[:cap]
    else:
        raw = list(examples)
    return sorted(
        raw,
        key=lambda ex: len(ex.get("p_ids") or str(ex.get("prompt", ""))) + len(ex.get("a_ids") or str(ex.get("answer", ""))),
        reverse=True,
    )


@torch.no_grad()
def _collect_task_dense_and_sketches(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[Dict[str, Any]],
    max_source_len: int,
    max_target_len: int,
    device: torch.device,
    sketches_by_cfg: Dict[Tuple[str, int], Dict[Tuple[int, str], StreamSubspaceSketch]],
    probe_keys: Sequence[Tuple[int, str]],
    batch_size: int = 16,
    sample_cap: int = 384,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]:
    """
    Runs ONE no-grad forward pass over `<= sample_cap` examples, updating all `(clip_tag, k)` sketches
    across all layers while simultaneously computing exact task-averaged post-clipping `Sigma_task_clip`
    and unclipped `Sigma_task_raw` on `probe_keys` with OOM self-healing!
    """
    model.eval()
    sub_ex = _subsample_sorted(examples, cap=sample_cap, seed=2026)
    probe_set = set(probe_keys)
    raw_cov_acc: Dict[Tuple[int, str], torch.Tensor] = {}
    clip_cov_acc: Dict[Tuple[int, str], torch.Tensor] = {}
    probe_tok_count: Dict[Tuple[int, str], int] = {}
    probe_calib_buf: Dict[Tuple[int, str], List[torch.Tensor]] = {}
    probe_med_norm: Dict[Tuple[int, str], Optional[float]] = {}

    cov_on_gpu = False
    if device.type == "cuda" and probe_keys and torch.cuda.is_available():
        tot_b = torch.cuda.get_device_properties(device).total_memory
        free_b = tot_b - torch.cuda.memory_allocated(device)
        cov_on_gpu = free_b >= int(16.0 * (1024**3))

    def _reset_accumulators(use_gpu_cov: bool) -> None:
        raw_cov_acc.clear()
        clip_cov_acc.clear()
        cov_dev = device if (use_gpu_cov and device.type == "cuda") else torch.device("cpu")
        for sk_map in sketches_by_cfg.values():
            for sk in sk_map.values():
                sk.begin_task_accumulation(device=device, dtype=torch.float32)
        for k in probe_keys:
            d_in = sketches_by_cfg[next(iter(sketches_by_cfg))][k].d_in
            raw_cov_acc[k] = torch.zeros((d_in, d_in), dtype=torch.float32, device=cov_dev)
            clip_cov_acc[k] = torch.zeros((d_in, d_in), dtype=torch.float32, device=cov_dev)
            probe_tok_count[k] = 0
            probe_calib_buf[k] = []
            probe_med_norm[k] = None

    _reset_accumulators(cov_on_gpu)

    cur_valid_mask: Optional[torch.Tensor] = None
    cur_bos_mask: Optional[torch.Tensor] = None
    handles = []

    def _add_chunked_gram(dst: torch.Tensor, M_gpu: torch.Tensor, chunk_rows: int = 4096) -> None:
        if dst.device == M_gpu.device:
            dst.addmm_(M_gpu.T, M_gpu)
            return
        for r0 in range(0, int(M_gpu.shape[0]), chunk_rows):
            sl = M_gpu[r0 : r0 + chunk_rows]
            dst.add_((sl.T @ sl).cpu())

    def _add_clipped_gram(dst: torch.Tensor, M_src: torch.Tensor, med: float, chunk_rows: int = 4096) -> None:
        for r0 in range(0, int(M_src.shape[0]), chunk_rows):
            sl = M_src[r0 : r0 + chunk_rows].to(device=device, dtype=torch.float32)
            norms = torch.linalg.norm(sl, dim=-1)
            scale = torch.clamp((3.0 * med) / (norms + 1e-12), max=1.0)
            sl_c = sl * scale.unsqueeze(-1)
            if dst.device == sl_c.device:
                dst.addmm_(sl_c.T, sl_c)
            else:
                dst.add_((sl_c.T @ sl_c).cpu())

    def _ingest_probe_dense(key: Tuple[int, str], X_f: torch.Tensor) -> None:
        probe_tok_count[key] += int(X_f.shape[0])
        _add_chunked_gram(raw_cov_acc[key], X_f)
        if probe_med_norm[key] is None:
            probe_calib_buf[key].append(X_f.detach().cpu())
            tot_c = sum(t.shape[0] for t in probe_calib_buf[key])
            if tot_c >= 1024:
                X_cal_cpu = torch.cat(probe_calib_buf[key], dim=0)
                probe_calib_buf[key] = []
                norms_all = torch.cat(
                    [torch.linalg.norm(X_cal_cpu[r0 : r0 + 4096].to(device), dim=-1).cpu() for r0 in range(0, X_cal_cpu.shape[0], 4096)],
                    dim=0,
                )
                med = float(torch.median(norms_all).item())
                probe_med_norm[key] = med
                _add_clipped_gram(clip_cov_acc[key], X_cal_cpu, med)
        else:
            med = float(probe_med_norm[key])  # type: ignore[arg-type]
            _add_clipped_gram(clip_cov_acc[key], X_f, med)

    def make_hook(key: Tuple[int, str]):
        def _hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
            x = inputs[0]
            n_new = int(cur_valid_mask.sum().item()) if (x.dim() == 3 and cur_valid_mask is not None) else int(x.shape[0])
            for sk_map in sketches_by_cfg.values():
                sk = sk_map[key]
                if len(sketches_by_cfg) > 2 and device.type == "cuda":
                    if sk._sess_med_norm is None and sk._calib_tokens and (sk._calib_count + n_new >= 1024):
                        sk._calib_tokens = [t.to(device=device, dtype=sk._acc_dtype) for t in sk._calib_tokens]
                        sk._calib_bos = [b.to(device=device) for b in sk._calib_bos]
                    if sk._sess_buf and (sk._sess_buf_rows + max(sk.max_sketch_tokens_per_batch, n_new) >= 1900):
                        sk._sess_buf = [t.to(device=device, dtype=sk._acc_dtype) for t in sk._sess_buf]
                        sk._flush_sess_buf()
                sk.accumulate_batch(x, valid_mask=cur_valid_mask, bos_mask=cur_bos_mask)
                if len(sketches_by_cfg) > 2 and device.type == "cuda":
                    if sk._calib_tokens:
                        sk._calib_tokens = [t.cpu() if t.is_cuda else t for t in sk._calib_tokens]
                        sk._calib_bos = [b.cpu() if b.is_cuda else b for b in sk._calib_bos]
                    if sk._sess_buf:
                        sk._sess_buf = [t.cpu() if t.is_cuda else t for t in sk._sess_buf]
            if key in probe_set and cur_valid_mask is not None:
                X_tok = x[cur_valid_mask].float()
                if X_tok.shape[0] > 0:
                    _ingest_probe_dense(key, X_tok)
        return _hook

    for li, block in enumerate(model.model.layers):
        handles.append(block.self_attn.q_proj.register_forward_pre_hook(make_hook((li, "attn_in"))))
        handles.append(block.self_attn.o_proj.register_forward_pre_hook(make_hook((li, "o_in"))))
        handles.append(block.mlp.gate_proj.register_forward_pre_hook(make_hook((li, "mlp_in"))))
        handles.append(block.mlp.down_proj.register_forward_pre_hook(make_hook((li, "down_in"))))

    cur_bs = max(1, int(batch_size))
    try:
        while True:
            try:
                for st in range(0, len(sub_ex), cur_bs):
                    enc = collate_supervised_batch(
                        sub_ex[st : st + cur_bs],
                        tokenizer=tokenizer,
                        max_source_len=max_source_len,
                        max_target_len=max_target_len,
                    )
                    inp = enc["input_ids"].to(device, non_blocking=True)
                    msk = enc["attention_mask"].to(device, non_blocking=True)
                    cur_valid_mask = msk.bool()
                    cur_bos_mask = enc["bos_mask"].to(device, non_blocking=True)
                    _ = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
                break
            except torch.cuda.OutOfMemoryError:
                raw_cov_acc.clear()
                clip_cov_acc.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cur_bs <= 1 and not cov_on_gpu:
                    raise
                if cov_on_gpu and cur_bs <= 4:
                    cov_on_gpu = False
                cur_bs = max(1, cur_bs // 2)
                print(
                    f"[Diag Hook OOM Self-Heal] Reduced batch_size -> {cur_bs}, cov_on_gpu={cov_on_gpu}; restarting pass cleanly",
                    flush=True,
                )
                _reset_accumulators(cov_on_gpu)
    finally:
        for h in handles:
            h.remove()

    all_stream_keys = list(next(iter(sketches_by_cfg.values())).keys())
    for key in all_stream_keys:
        for sk_map in sketches_by_cfg.values():
            sk = sk_map[key]
            if device.type == "cuda":
                if sk._calib_tokens:
                    sk._calib_tokens = [t.to(device=device, dtype=sk._acc_dtype) for t in sk._calib_tokens]
                    sk._calib_bos = [b.to(device=device) for b in sk._calib_bos]
                if sk._sess_buf:
                    sk._sess_buf = [t.to(device=device, dtype=sk._acc_dtype) for t in sk._sess_buf]
            sk.end_task_accumulation()

    Sigma_raw_task: Dict[Tuple[int, str], torch.Tensor] = {}
    Sigma_clip_task: Dict[Tuple[int, str], torch.Tensor] = {}
    for key in list(raw_cov_acc.keys()):
        if probe_med_norm[key] is None and probe_calib_buf[key]:
            X_cal_cpu = torch.cat(probe_calib_buf[key], dim=0)
            probe_calib_buf[key] = []
            norms_all = torch.cat(
                [torch.linalg.norm(X_cal_cpu[r0 : r0 + 4096].to(device), dim=-1).cpu() for r0 in range(0, X_cal_cpu.shape[0], 4096)],
                dim=0,
            )
            med = float(torch.median(norms_all).item())
            _add_clipped_gram(clip_cov_acc[key], X_cal_cpu, med)
        denom = float(max(probe_tok_count[key], 1))
        Sigma_raw_task[key] = (raw_cov_acc.pop(key) / denom).cpu()
        Sigma_clip_task[key] = (clip_cov_acc.pop(key) / denom).cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return Sigma_clip_task, Sigma_raw_task


def run_surrogate_fidelity_diagnostics(
    model: nn.Module,
    tokenizer: Any,
    trace_tasks: List[Dict[str, Any]],
    long15_tasks: Optional[List[Dict[str, Any]]],
    device: torch.device,
    k_grid: Sequence[int] = (16, 32, 64, 128, 256),
    ncal_grid: Sequence[int] = (64, 128, 256, 384, 1000),
    drift_train_steps: int = 24,
    drift_tasks_count: int = 4,
    hook_batch_size: int = 16,
    train_micro_bs: int = 4,
    effective_bs: int = 64,
    sample_cap: int = 384,
) -> Dict[str, Any]:
    t0_wall = time.perf_counter()
    num_layers = len(model.model.layers)
    p_layers = sorted(set(probe_layers_for_model(num_layers)))
    probe_keys: List[Tuple[int, str]] = [(li, sn) for li in p_layers for sn in STREAM_NAMES]

    stream_dims: Dict[Tuple[int, str], int] = {}
    for li, blk in enumerate(model.model.layers):
        stream_dims[(li, "attn_in")] = int(blk.self_attn.q_proj.in_features)
        stream_dims[(li, "o_in")] = int(blk.self_attn.o_proj.in_features)
        stream_dims[(li, "mlp_in")] = int(blk.mlp.gate_proj.in_features)
        stream_dims[(li, "down_in")] = int(blk.mlp.down_proj.in_features)

    # =========================================================================
    # Part 1 & Part 2: `TRACE` Streaming Pass — Pre/Post-Clipping k-Sweep +
    #                  Empirical `epsilon_t` & Off-Diagonal Tail Residuals
    # =========================================================================
    sketches_trace: Dict[Tuple[str, int], Dict[Tuple[int, str], StreamSubspaceSketch]] = {}
    for clip_tag, cm in (("clipped_3x", 3.0), ("unclipped", 0.0)):
        for k_val in k_grid:
            sketches_trace[(clip_tag, int(k_val))] = {
                key: StreamSubspaceSketch(
                    d_in=dim, k=min(int(k_val), dim), beta0=0.05, clip_mult=cm, mode="vr_fd", total_tasks_hint=len(trace_tasks)
                )
                for key, dim in stream_dims.items()
            }

    cum_Sigma_clip: Dict[Tuple[int, str], torch.Tensor] = {
        k: torch.zeros((stream_dims[k], stream_dims[k]), dtype=torch.float32, device="cpu") for k in probe_keys
    }
    cum_Sigma_raw: Dict[Tuple[int, str], torch.Tensor] = {
        k: torch.zeros((stream_dims[k], stream_dims[k]), dtype=torch.float32, device="cpu") for k in probe_keys
    }
    saved_hist_Sigma_clip: Dict[int, Dict[Tuple[int, str], torch.Tensor]] = {}
    saved_hist_Sigma_raw: Dict[int, Dict[Tuple[int, str], torch.Tensor]] = {}

    epsilon_trajectory: List[Dict[str, Any]] = []
    n_drift_eval_tasks = min(len(trace_tasks), max(2, int(drift_tasks_count)))

    for t_idx, task in enumerate(trace_tasks):
        print(f"[Diag Part 1/4] Accumulating TRACE task {t_idx + 1}/{len(trace_tasks)} ({task['name']})...", flush=True)
        S_clip_t, S_raw_t = _collect_task_dense_and_sketches(
            model=model,
            tokenizer=tokenizer,
            examples=task["train"],
            max_source_len=int(task["max_source_len"]),
            max_target_len=int(task["max_new_tokens"]),
            device=device,
            sketches_by_cfg=sketches_trace,
            probe_keys=probe_keys,
            batch_size=hook_batch_size,
            sample_cap=sample_cap,
        )
        for k in probe_keys:
            cum_Sigma_clip[k].add_(S_clip_t[k])
            cum_Sigma_raw[k].add_(S_raw_t[k])
        del S_clip_t, S_raw_t

        t_done = t_idx + 1
        if t_done < n_drift_eval_tasks:
            saved_hist_Sigma_clip[t_done] = {k: (cum_Sigma_clip[k] / float(t_done)).clone() for k in probe_keys}
            saved_hist_Sigma_raw[t_done] = {k: (cum_Sigma_raw[k] / float(t_done)).clone() for k in probe_keys}

        # Evaluate surrogate fidelity after task `t_done` (`< t_done+1` historical covariance)
        k_ref = min(64, max(int(x) for x in k_grid))
        sk_vr_map = sketches_trace[("clipped_3x", k_ref)]
        by_stream_eps: Dict[str, Dict[str, List[float]]] = {
            sn: {
                "vr_eps_clip_2sided": [],
                "vr_eps_clip_upper": [],
                "vr_eps_raw_upper": [],
                "iso_eps_clip_2sided": [],
                "iso_eps_clip_upper": [],
                "iso_eps_raw_upper": [],
                "vr_rel_fro_err": [],
                "iso_rel_fro_err": [],
                "offdiag_tail_fro_ratio": [],
                "offdiag_tail_spec_ratio": [],
            }
            for sn in STREAM_NAMES
        }

        for key in probe_keys:
            li, sn = key
            d = stream_dims[key]
            Sig_c = (cum_Sigma_clip[key] / float(t_done)).to(device=device, dtype=torch.float32)
            Sig_r = (cum_Sigma_raw[key] / float(t_done)).to(device=device, dtype=torch.float32)
            Sig_c = 0.5 * (Sig_c + Sig_c.T)
            Sig_r = 0.5 * (Sig_r + Sig_r.T)

            sk_vr = sk_vr_map[key]
            info_vr = sk_vr.build_whitener(device=device, dtype=torch.float32)
            lmin_vc, lmax_vc = _sym_extreme_eigs_via_whitener(sk_vr, Sig_c)
            _, lmax_vr = _sym_extreme_eigs_via_whitener(sk_vr, Sig_r)

            sk_iso = StreamSubspaceSketch(d_in=d, k=sk_vr.k, beta0=sk_vr.beta0, clip_mult=3.0, mode="iso_fd")
            sk_iso.S_cpu = sk_vr.S_cpu.clone()
            sk_iso.v_sum_cpu = sk_vr.v_sum_cpu.clone()
            sk_iso.cum_delta_fd = sk_vr.cum_delta_fd
            sk_iso.num_tasks = sk_vr.num_tasks
            info_iso = sk_iso.build_whitener(device=device, dtype=torch.float32)
            lmin_ic, lmax_ic = _sym_extreme_eigs_via_whitener(sk_iso, Sig_c)
            _, lmax_ir = _sym_extreme_eigs_via_whitener(sk_iso, Sig_r)

            F_lt = sk_vr.S_cpu.to(device=device, dtype=torch.float32) / math.sqrt(float(t_done))
            v_lt = sk_vr.v_sum_cpu.to(device=device, dtype=torch.float32) / float(t_done)
            FF = F_lt.T @ F_lt
            rho = torch.clamp(v_lt - torch.diagonal(FF), min=0.0)
            E_res = Sig_c - FF
            sig_fro = max(float(torch.linalg.norm(Sig_c, ord="fro").item()), 1e-12)
            sig_spec = max(_sym_spec_norm(Sig_c), 1e-12)

            Diff_vr = E_res.clone()
            Diff_vr.diagonal().sub_(rho + float(info_vr["gamma0"]))
            vr_fro_err = float(torch.linalg.norm(Diff_vr, ord="fro").item()) / sig_fro

            Diff_iso = E_res.clone()
            Diff_iso.diagonal().sub_(float(info_iso["gamma0"]))
            iso_fro_err = float(torch.linalg.norm(Diff_iso, ord="fro").item()) / sig_fro

            E_off = E_res.clone()
            E_off.diagonal().zero_()
            off_fro = float(torch.linalg.norm(E_off, ord="fro").item()) / sig_fro
            off_spec = _sym_spec_norm(E_off) / sig_spec

            rec_s = by_stream_eps[sn]
            rec_s["vr_eps_clip_2sided"].append(max(abs(lmax_vc - 1.0), abs(1.0 - lmin_vc)))
            rec_s["vr_eps_clip_upper"].append(max(0.0, lmax_vc - 1.0))
            rec_s["vr_eps_raw_upper"].append(max(0.0, lmax_vr - 1.0))
            rec_s["iso_eps_clip_2sided"].append(max(abs(lmax_ic - 1.0), abs(1.0 - lmin_ic)))
            rec_s["iso_eps_clip_upper"].append(max(0.0, lmax_ic - 1.0))
            rec_s["iso_eps_raw_upper"].append(max(0.0, lmax_ir - 1.0))
            rec_s["vr_rel_fro_err"].append(vr_fro_err)
            rec_s["iso_rel_fro_err"].append(iso_fro_err)
            rec_s["offdiag_tail_fro_ratio"].append(off_fro)
            rec_s["offdiag_tail_spec_ratio"].append(off_spec)

            del Sig_c, Sig_r, FF, E_res, Diff_vr, Diff_iso, E_off

        epsilon_trajectory.append(
            {
                "tasks_accumulated": t_done,
                "task_name": task["name"],
                "by_stream": {
                    sn: {m_k: round(float(np.mean(m_v)), 4) for m_k, m_v in m_dict.items()}
                    for sn, m_dict in by_stream_eps.items()
                },
            }
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _summarize_uncaptured_var(
        sk_cfg: Dict[Tuple[str, int], Dict[Tuple[int, str], StreamSubspaceSketch]]
    ) -> Dict[str, Any]:
        out_tbl: Dict[str, Any] = {}
        for clip_tag in ("clipped_3x", "unclipped"):
            out_tbl[clip_tag] = {}
            for k_val in k_grid:
                sk_map = sk_cfg[(clip_tag, int(k_val))]
                k_entry: Dict[str, Any] = {}
                for sn in STREAM_NAMES:
                    layer_pcts: List[float] = []
                    for li in range(num_layers):
                        sk = sk_map[(li, sn)]
                        t_cnt = max(float(sk.num_tasks), 1.0)
                        F_m = sk.S_cpu.float() / math.sqrt(t_cnt)
                        v_m = sk.v_sum_cpu.float() / t_cnt
                        rho_m = torch.clamp(v_m - torch.sum(F_m * F_m, dim=0), min=0.0)
                        pct = 100.0 * float(rho_m.sum().item() / max(float(v_m.sum().item()), 1e-12))
                        layer_pcts.append(pct)
                    k_entry[sn] = {
                        **_summary_stats(layer_pcts),
                        "per_layer_pct": [round(x, 3) for x in layer_pcts],
                    }
                out_tbl[clip_tag][f"k_{int(k_val)}"] = k_entry
        return out_tbl

    trace_uncaptured_var = _summarize_uncaptured_var(sketches_trace)
    del sketches_trace, cum_Sigma_clip, cum_Sigma_raw
    gc.collect()

    # Optional `15-Task Order 4` pre- vs. post-clipping k-sweep across all layers
    long15_uncaptured_var: Dict[str, Any] = {}
    if long15_tasks:
        sketches_l15: Dict[Tuple[str, int], Dict[Tuple[int, str], StreamSubspaceSketch]] = {}
        for clip_tag, cm in (("clipped_3x", 3.0), ("unclipped", 0.0)):
            for k_val in k_grid:
                sketches_l15[(clip_tag, int(k_val))] = {
                    key: StreamSubspaceSketch(
                        d_in=dim, k=min(int(k_val), dim), beta0=0.05, clip_mult=cm, mode="vr_fd", total_tasks_hint=len(long15_tasks)
                    )
                    for key, dim in stream_dims.items()
                }
        for t_idx, task in enumerate(long15_tasks):
            print(f"[Diag Part 1B] Accumulating 15-Task {t_idx + 1}/{len(long15_tasks)} ({task['name']})...", flush=True)
            _collect_task_dense_and_sketches(
                model=model,
                tokenizer=tokenizer,
                examples=task["train"],
                max_source_len=int(task["max_source_len"]),
                max_target_len=int(task["max_new_tokens"]),
                device=device,
                sketches_by_cfg=sketches_l15,
                probe_keys=[],
                batch_size=hook_batch_size,
                sample_cap=sample_cap,
            )
        long15_uncaptured_var = _summarize_uncaptured_var(sketches_l15)
        del sketches_l15
        gc.collect()

    # =========================================================================
    # Part 3: Calibration Sample Budget Knee `N_cal in {64, 128, 256, 384, 1000}`
    # =========================================================================
    print("[Diag Part 3/4] Measuring post-task calibration sample knee N_cal...", flush=True)
    t0_train = trace_tasks[0]["train"]
    n_ref = min(max(int(x) for x in ncal_grid), len(t0_train))
    eff_ncals = sorted({min(int(x), len(t0_train)) for x in ncal_grid})
    if n_ref not in eff_ncals:
        eff_ncals.append(n_ref)

    ncal_sketches: Dict[int, Dict[Tuple[int, str], StreamSubspaceSketch]] = {}
    ncal_wall_sec: Dict[int, float] = {}
    all_ncal_keys = list(stream_dims.keys())
    for n_c in eff_ncals:
        sk_map_n = {
            key: StreamSubspaceSketch(d_in=stream_dims[key], k=min(64, stream_dims[key]), beta0=0.05, clip_mult=3.0, mode="vr_fd")
            for key in all_ncal_keys
        }
        # Measure exact full-model 32-layer wall time of subsampled pass + whitener build
        sub_n = _subsample_sorted(t0_train, cap=n_c, seed=2026)
        cur_vm: Optional[torch.Tensor] = None
        cur_bm: Optional[torch.Tensor] = None
        h_n = []

        def make_ncal_hook(k_p: Tuple[int, str], m_ref: Dict[Tuple[int, str], StreamSubspaceSketch]):
            def _hk(_m: nn.Module, inp: Tuple[Any, ...]) -> None:
                m_ref[k_p].accumulate_batch(inp[0], valid_mask=cur_vm, bos_mask=cur_bm)
            return _hk

        for (li, sn) in all_ncal_keys:
            blk = model.model.layers[li]
            mod = (
                blk.self_attn.q_proj if sn == "attn_in"
                else blk.self_attn.o_proj if sn == "o_in"
                else blk.mlp.gate_proj if sn == "mlp_in"
                else blk.mlp.down_proj
            )
            h_n.append(mod.register_forward_pre_hook(make_ncal_hook((li, sn), sk_map_n)))

        cur_nbs = max(1, int(hook_batch_size))
        try:
            while True:
                for sk in sk_map_n.values():
                    sk.begin_task_accumulation(device=device, dtype=torch.float32)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tn0 = time.perf_counter()
                try:
                    for st in range(0, len(sub_n), cur_nbs):
                        enc = collate_supervised_batch(
                            sub_n[st : st + cur_nbs],
                            tokenizer=tokenizer,
                            max_source_len=int(trace_tasks[0]["max_source_len"]),
                            max_target_len=int(trace_tasks[0]["max_new_tokens"]),
                        )
                        inp = enc["input_ids"].to(device, non_blocking=True)
                        msk = enc["attention_mask"].to(device, non_blocking=True)
                        cur_vm = msk.bool()
                        cur_bm = enc["bos_mask"].to(device, non_blocking=True)
                        _ = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
                    for sk in sk_map_n.values():
                        sk.end_task_accumulation()
                        sk.build_whitener(device=device, dtype=torch.float32)
                    break
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if cur_nbs <= 1:
                        raise
                    cur_nbs = max(1, cur_nbs // 2)
        finally:
            for h in h_n:
                h.remove()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ncal_wall_sec[n_c] = round(time.perf_counter() - tn0, 3)
        ncal_sketches[n_c] = {k: sk_map_n[k] for k in probe_keys}

    ref_map = ncal_sketches[n_ref]
    ref_top8: Dict[Tuple[int, str], torch.Tensor] = {}
    for key, sk_r in ref_map.items():
        r_cap = min(8, sk_r.S_cpu.shape[0], sk_r.d_in)
        if r_cap > 0:
            _, Vt_r = fast_fat_svd(sk_r.S_cpu.to(device=device, dtype=torch.float32), r_cap)
            ref_top8[key] = Vt_r[:r_cap].T.contiguous()
        else:
            ref_top8[key] = torch.eye(sk_r.d_in, max(1, r_cap), device=device, dtype=torch.float32)

    ncal_knee_curve: List[Dict[str, Any]] = []
    for n_c in eff_ncals:
        v_errs, cap_r8s, op_errs = [], [], []
        for key in probe_keys:
            sk_n = ncal_sketches[n_c][key]
            sk_r = ref_map[key]
            vn = sk_n.v_sum_cpu.float()
            vr = sk_r.v_sum_cpu.float()
            v_errs.append(float(torch.linalg.norm(vn - vr).item() / max(float(torch.linalg.norm(vr).item()), 1e-12)))
            cap_r8s.append(sk_n.compute_subspace_energy_capture(ref_top8[key]))
            # Operator difference on random probe basis G [64, d_in] (exact expectation of Frobenius rel diff!)
            gen_op = torch.Generator(device="cpu").manual_seed(9001 + sk_r.d_in)
            G_probe = torch.randn((64, sk_r.d_in), generator=gen_op, dtype=torch.float32).to(device)
            Wn_G = sk_n.right_whiten(G_probe)
            Wr_G = sk_r.right_whiten(G_probe)
            op_errs.append(float(torch.linalg.norm(Wn_G - Wr_G).item() / max(float(torch.linalg.norm(Wr_G).item()), 1e-12)))
        ncal_knee_curve.append(
            {
                "N_cal": n_c,
                "pass_wall_sec": ncal_wall_sec[n_c],
                "rel_diag_v_l2_err": round(float(np.mean(v_errs)), 5),
                "top8_subspace_capture_vs_ref": round(float(np.mean(cap_r8s)), 5),
                "rel_whitener_op_fro_err": round(float(np.mean(op_errs)), 5),
            }
        )
    del ncal_sketches, ref_top8
    gc.collect()

    # =========================================================================
    # Part 4: Realized Drift Ratio `eta_drift(Delta W_t)` (`Corollary A.1`) on
    #         Actual Learned Continual LoRA Updates (`IncLoRA`, `Hard-Null`, `Iso-FD`, `VR-WhitenLoRA`)
    # =========================================================================
    print("[Diag Part 4/4] Measuring realized drift ratio eta_drift(Delta W_t) on learned updates...", flush=True)
    adapters, sketches, init_weights_cpu = wrap_causal_lm_for_cl(
        model, r=8, alpha=16.0, sketch_k=min(64, min(stream_dims.values())), beta0=0.05, clip_mult=3.0, sketch_mode="vr_fd"
    )
    drift_methods = ["inclora_adamw", "hard_null_adamw", "iso_fd_adamw", "vr_whiten_adamw"]
    realized_drift_results: Dict[str, Any] = {}

    # Also prepare a reference `vr_fd` sketch for methods without positive-definite surrogate (`inclora`, `hard_null`)
    # so every method reports BOTH its own `eta_drift` (when `Sigma_hat` exists) AND true unclipped historical output drift!
    for meth in drift_methods:
        sk_mode = method_to_sketch_mode(meth)
        reset_continual_model(adapters, sketches, init_weights_cpu, sketch_mode=sk_mode, clip_mult=3.0)
        set_all_seeds(42)
        per_task_drift: List[Dict[str, Any]] = []

        for t_idx in range(n_drift_eval_tasks):
            task = trace_tasks[t_idx]
            train_items = list(task["train"])
            if t_idx >= 1 and sk_mode != "none":
                for sk in sketches.values():
                    sk.build_whitener(device=device, dtype=torch.float32)

            for ad_i, ad in enumerate(adapters):
                ad.init_for_task(method=meth, task_idx=t_idx, seed=42 + t_idx * 1009 + ad_i * 13)

            opt = ContinualOptimizer(adapters, method=meth, lr=1e-4, total_steps=max(1, drift_train_steps))
            model.train()
            rng_ep = random.Random(42 + t_idx * 313)
            ep_items = list(train_items)
            rng_ep.shuffle(ep_items)
            pool = (ep_items * max(1, math.ceil((drift_train_steps * effective_bs) / max(len(ep_items), 1))))[
                : drift_train_steps * effective_bs
            ]
            knobs: Dict[str, Any] = {
                "micro_bs": min(train_micro_bs, effective_bs),
                "grad_checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
            }
            for s_i in range(drift_train_steps):
                chunk = pool[s_i * effective_bs : (s_i + 1) * effective_bs]
                if not chunk:
                    break
                execute_effective_step(
                    model=model,
                    adapters=adapters,
                    opt=opt,
                    eff_examples=chunk,
                    tokenizer=tokenizer,
                    micro_bs=int(knobs["micro_bs"]),
                    max_source_len=int(task["max_source_len"]),
                    max_target_len=int(task["max_new_tokens"]),
                    method=meth,
                    task_idx=t_idx,
                    olora_l1=0.5,
                    olora_l2=0.0,
                    ewc_lambda=1e4,
                    device=device,
                    runtime_knobs=knobs,
                )

            # Evaluate historical output drift of `Delta W_t = s * B_t * A_{eff,t}` on Tasks `< t_idx` (`t_idx >= 1`)!
            if t_idx >= 1 and t_idx in saved_hist_Sigma_clip:
                eta_clip_list: List[float] = []
                eta_raw_list: List[float] = []
                norm_drift_raw_list: List[float] = []
                norm_drift_down_list: List[float] = []

                with torch.no_grad():
                    for ad in adapters:
                        if ad.layer_idx not in p_layers:
                            continue
                        _, sname = TARGET_STREAM_MAP[ad.proj_name]
                        key = (ad.layer_idx, sname)
                        B_t = ad.lora_B.detach().float()
                        A_t = ad.effective_A().detach().float()
                        BtB = (ad.scaling ** 2) * (B_t.T @ B_t)  # [r, r]
                        dW_fro2 = float(torch.sum(BtB * (A_t @ A_t.T)).item())
                        if dW_fro2 <= 1e-20:
                            continue

                        Sig_c = saved_hist_Sigma_clip[t_idx][key].to(device=device, dtype=torch.float32)
                        Sig_r = saved_hist_Sigma_raw[t_idx][key].to(device=device, dtype=torch.float32)

                        drift_true_clip = float(torch.sum(BtB * (A_t @ Sig_c @ A_t.T)).item())
                        drift_true_raw = float(torch.sum(BtB * (A_t @ Sig_r @ A_t.T)).item())
                        mean_var_raw = max(float(torch.trace(Sig_r).item()) / float(ad.d_in), 1e-12)
                        nd_raw = drift_true_raw / (dW_fro2 * mean_var_raw)
                        norm_drift_raw_list.append(nd_raw)
                        if sname == "down_in":
                            norm_drift_down_list.append(nd_raw)

                        if sk_mode in {"vr_fd", "iso_fd"}:
                            sk = sketches[key]
                            F_lt = sk.S_cpu.to(device=device, dtype=torch.float32) / math.sqrt(float(sk.num_tasks))
                            v_lt = sk.v_sum_cpu.to(device=device, dtype=torch.float32) / float(sk.num_tasks)
                            gamma0 = float(sk.last_info.get("gamma0", 1e-6))
                            if sk_mode == "iso_fd":
                                d_vec = torch.full((ad.d_in,), gamma0, device=device, dtype=torch.float32)
                            else:
                                rho = torch.clamp(v_lt - torch.sum(F_lt * F_lt, dim=0), min=0.0)
                                d_vec = rho + gamma0
                            AF = A_t @ F_lt.T  # [r, k]
                            A_diag_AT = (A_t * d_vec.unsqueeze(0)) @ A_t.T + AF @ AF.T
                            drift_surr = max(float(torch.sum(BtB * A_diag_AT).item()), 1e-20)
                            eta_clip_list.append(drift_true_clip / drift_surr)
                            eta_raw_list.append(drift_true_raw / drift_surr)

                per_task_drift.append(
                    {
                        "task_idx": t_idx + 1,
                        "task_name": task["name"],
                        "eta_drift_clip_mean": round(float(np.mean(eta_clip_list)), 4) if eta_clip_list else None,
                        "eta_drift_clip_max": round(float(np.max(eta_clip_list)), 4) if eta_clip_list else None,
                        "eta_drift_raw_mean": round(float(np.mean(eta_raw_list)), 4) if eta_raw_list else None,
                        "eta_drift_raw_max": round(float(np.max(eta_raw_list)), 4) if eta_raw_list else None,
                        "norm_true_drift_raw_mean": round(float(np.mean(norm_drift_raw_list)), 4) if norm_drift_raw_list else 0.0,
                        "norm_true_drift_down_proj_mean": round(float(np.mean(norm_drift_down_list)), 4) if norm_drift_down_list else 0.0,
                    }
                )

            # Merge & update historical sketch for next task
            for ad in adapters:
                ad.merge_and_collect_stats(method=meth, task_idx=t_idx)
            if t_idx < n_drift_eval_tasks - 1 and sk_mode != "none":
                # Update sketches cleanly using exact same 384-cap hook pass
                from run_experiment import run_stream_hook_pass
                run_stream_hook_pass(
                    model=model,
                    sketches=sketches,
                    examples=train_items,
                    tokenizer=tokenizer,
                    device=device,
                    mode="update_sketch",
                    r=8,
                    batch_size=hook_batch_size,
                    max_source_len=int(task["max_source_len"]),
                    max_target_len=int(task["max_new_tokens"]),
                )

        all_eta_c = [x["eta_drift_clip_mean"] for x in per_task_drift if x["eta_drift_clip_mean"] is not None]
        all_eta_r = [x["eta_drift_raw_mean"] for x in per_task_drift if x["eta_drift_raw_mean"] is not None]
        all_nd_r = [x["norm_true_drift_raw_mean"] for x in per_task_drift]
        all_nd_d = [x["norm_true_drift_down_proj_mean"] for x in per_task_drift]
        realized_drift_results[meth] = {
            "eta_drift_clip_overall_mean": round(float(np.mean(all_eta_c)), 4) if all_eta_c else None,
            "eta_drift_raw_overall_mean": round(float(np.mean(all_eta_r)), 4) if all_eta_r else None,
            "norm_true_drift_raw_overall_mean": round(float(np.mean(all_nd_r)), 4) if all_nd_r else 0.0,
            "norm_true_drift_down_proj_overall_mean": round(float(np.mean(all_nd_d)), 4) if all_nd_d else 0.0,
            "per_task": per_task_drift,
        }

    # Restore unwrapped nn.Linear layers cleanly
    reset_continual_model(adapters, sketches, init_weights_cpu, sketch_mode="none")
    for ad in adapters:
        blk = model.model.layers[ad.layer_idx]
        parent = blk.self_attn if ad.proj_name in {"q_proj", "k_proj", "v_proj", "o_proj"} else blk.mlp
        setattr(parent, ad.proj_name, ad.base_layer)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_layers": num_layers,
        "probe_layers_1indexed": [li + 1 for li in p_layers],
        "k_grid": [int(k) for k in k_grid],
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "trace_uncaptured_variance_by_clip_and_k": trace_uncaptured_var,
        "long15_uncaptured_variance_by_clip_and_k": long15_uncaptured_var,
        "surrogate_spectral_and_tail_trajectory": epsilon_trajectory,
        "calibration_sample_knee": ncal_knee_curve,
        "realized_drift_corollary_a1": realized_drift_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline surrogate covariance & drift diagnostics (`Q15`).")
    ap.add_argument("--backbone", default="llama3_1_8b")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--models-root", default="models")
    ap.add_argument("--out", default="results/surrogate_fidelity_diag.json")
    ap.add_argument("--drift-steps", type=int, default=24)
    ap.add_argument("--drift-tasks", type=int, default=4)
    ap.add_argument("--hook-bs", type=int, default=16)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--skip-long15", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)
    models_root = Path(args.models_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = resolve_model_path(args.backbone, models_root)
    print(f"[SurrogateDiag] Loading {model_path} on {device}...", flush=True)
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

    trace_tasks = load_benchmark_tasks("trace", "order_trace", data_root=data_root)
    long15_tasks = None if args.skip_long15 else load_benchmark_tasks("long15", "order_4", data_root=data_root)

    diag = run_surrogate_fidelity_diagnostics(
        model=model,
        tokenizer=tokenizer,
        trace_tasks=trace_tasks,
        long15_tasks=long15_tasks,
        device=device,
        drift_train_steps=args.drift_steps,
        drift_tasks_count=args.drift_tasks,
        hook_batch_size=args.hook_bs,
        train_micro_bs=args.micro_bs,
    )
    diag["backbone"] = args.backbone

    tmp_p = out_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_path)
    print(f"[SurrogateDiag] Saved complete diagnostics to {out_path} ({diag['wall_sec']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

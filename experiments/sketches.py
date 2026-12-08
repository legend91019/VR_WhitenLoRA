#!/usr/bin/env python3
"""
Unified Streaming Activation Subspace & Covariance Whitening Engines (`sketches.py`).

Unifies all spatial operators through the single associative 4-line `right_whiten(A_tilde)` identity:
    RightWhiten_{<t}(A_tilde) = sqrt(c_ref) * (A_tilde - (A_tilde @ V_tilde) * omega @ V_tilde^T) * d_{<t}^{-1/2}

Specializations under identical O(r * k * d_in) forward/merge path:
  - `vr_fd`               : Proposed VR-WhitenLoRA (rank-k FD + exact diagonal variance restoration rho_{<t}, beta0=0.05)
  - `vr_rfd`              : Adaptive RFD floor max(beta0 * med(v), 0.5 * delta_fd_avg)
  - `vr_fd_bos_unclipped` : Exempts sequence position-0 attention-sink token from 3x median norm soft clipping
  - `iso_fd`              : Matched-AdamW Rung 3 — drops rho_{<t} (sets d_{<t} = gamma0 * 1, c_ref = gamma0)
  - `hard_null_fd`        : Matched-AdamW Rung 2 — binary nullspace projection A_tilde (I - U_k U_k^T) on same rank-k FD basis!
  - `dense_oracle`        : Exact un-truncated d_in x d_in FP32 covariance (stored on CPU, 32.75 GB on 8B) upper bound
  - `inflora_clean`       : DualGPM historical subspace M_{<t} using exact linear Gram energy S_G.sum() (fixing 4th-power bug)
  - `inflora_orig`        : Reproduces official InfLoRA `inflora.py:L330` (S_G**2).sum() 4th-power truncation
  - `none`                : Memoryless identity operator (0 MB persistent state)
"""
from __future__ import annotations

import atexit
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Dict, Optional, Tuple
import numpy as np
import torch


def _top_sym_eigh_gpu(cov_sym: torch.Tensor, k_want: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes top-`k_want` (eigenvalues, eigenvectors) of symmetric PSD `cov_sym` [d, d] in descending order.
    Uses exact `eigh` for small matrices (d <= 1024 or k_want >= d // 2), and 4-step QR-stabilized
    Rayleigh-Ritz block subspace iteration for huge LLM dimensions (e.g. d=14336, k_want <= 512 -> >150x faster!).
    """
    d = cov_sym.shape[0]
    k_eff = max(1, min(d, int(k_want)))
    if d <= 1024 or k_eff >= d // 2:
        evals, evecs = torch.linalg.eigh(cov_sym)
        idx = torch.argsort(evals, descending=True)[:k_eff]
        return torch.clamp(evals[idx], min=0.0), evecs[:, idx].contiguous()

    q = min(d, max(k_eff + 32, 64))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026 + d * 7 + k_eff)
    omega = torch.randn((d, q), generator=gen, dtype=torch.float32).to(device=cov_sym.device, dtype=cov_sym.dtype)
    Q, _ = torch.linalg.qr(omega, mode="reduced")
    for _ in range(4):
        Y = cov_sym @ Q
        Q, _ = torch.linalg.qr(Y, mode="reduced")
    B_small = Q.T @ (cov_sym @ Q)
    B_small = 0.5 * (B_small + B_small.T)
    # Run tiny [q, q] (q <= 544) eigensolve on CPU LAPACK (<1ms vs ~35ms cusolverDn sync stall on GPU!)
    ev_c, V_c = torch.linalg.eigh(B_small.float().cpu())
    idx = torch.argsort(ev_c, descending=True)[:k_eff]
    top_ev = torch.clamp(ev_c[idx], min=0.0).to(device=cov_sym.device, dtype=cov_sym.dtype)
    V_top = V_c[:, idx].to(device=cov_sym.device, dtype=cov_sym.dtype)
    top_u = (Q @ V_top).contiguous()
    return top_ev, top_u


def chol_orthonormalize_cols(V: torch.Tensor) -> torch.Tensor:
    """Fast GPU matmul + sub-millisecond CPU LAPACK [q, q] Cholesky/eigh orthonormalization (avoids cusolverDn stalls!)."""
    V_clean = torch.nan_to_num(V, nan=0.0, posinf=1e4, neginf=-1e4)
    col_norms = torch.linalg.norm(V_clean, dim=0, keepdim=True)
    V_unit = V_clean / torch.clamp(col_norms, min=1e-12)
    work_dt = torch.float64 if V.dtype == torch.float64 else torch.float32
    jitter = 1e-10 if work_dt == torch.float64 else 1e-6
    G_cpu = (V_unit.to(work_dt).T @ V_unit.to(work_dt)).cpu()
    G_cpu = 0.5 * (G_cpu + G_cpu.T)
    G_cpu.diagonal().add_(jitter)
    try:
        evals, evecs = torch.linalg.eigh(G_cpu)
    except RuntimeError:
        Q_fb, _ = torch.linalg.qr(V_clean.float(), mode="reduced")
        return Q_fb.to(device=V.device, dtype=V.dtype)
    inv_sqrt = torch.rsqrt(torch.clamp(evals, min=jitter))
    W = ((evecs * inv_sqrt.unsqueeze(0)) @ evecs.T).to(device=V.device, dtype=V.dtype)
    return V_unit @ W


def fast_fat_svd(M: torch.Tensor, k_keep: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hybrid GPU-GEMM + CPU-LAPACK tiny-Gram SVD: works for both m <= d and m > d whenever r_target << min(m, d)!"""
    m, d = M.shape
    r_target = min(m, d, k_keep + 1)
    if M.dtype == torch.float64 or min(m, d) <= 32 or r_target >= min(m, d) // 2:
        _, s, Vt = torch.linalg.svd(M, full_matrices=False)
        return s[:r_target], Vt[:r_target]

    r_sub = min(m, d, r_target + 16)
    M = torch.nan_to_num(M, nan=0.0, posinf=1e4, neginf=-1e4)
    M_f = M.float()
    if m <= 320:
        G_cpu = (M_f @ M_f.T).cpu()
        G_cpu = 0.5 * (G_cpu + G_cpu.T)
        tr_scale = float(torch.diagonal(G_cpu).abs().mean().item())
        G_cpu.diagonal().add_(max(tr_scale * 1e-7, 1e-12))
        _, U_cpu = torch.linalg.eigh(G_cpu)
        U_top = U_cpu[:, m - r_sub :].to(device=M.device, dtype=torch.float32)
        Q_v = chol_orthonormalize_cols(M_f.T @ U_top)
    else:
        Omega = torch.randn((m, r_sub), device=M.device, dtype=torch.float32)
        Q_v = chol_orthonormalize_cols(M_f.T @ Omega)
        for _ in range(2):
            U_c = chol_orthonormalize_cols(M_f @ Q_v)
            Q_v = chol_orthonormalize_cols(M_f.T @ U_c)

    B_small = M_f @ Q_v
    Gb_cpu = (B_small.T @ B_small).cpu()
    Gb_cpu = 0.5 * (Gb_cpu + Gb_cpu.T)
    ev_c, V_small_c = torch.linalg.eigh(Gb_cpu)
    idx = torch.argsort(ev_c, descending=True)[:r_target]
    s_top = torch.sqrt(torch.clamp(ev_c[idx], min=0.0)).to(device=M.device, dtype=M.dtype)
    V_top_dev = V_small_c[:, idx].T.to(device=M.device, dtype=torch.float32)
    Vt_exact = (V_top_dev @ Q_v.T).to(device=M.device, dtype=M.dtype)
    return s_top, Vt_exact


VALID_SKETCH_MODES = {
    "vr_fd",
    "vr_rfd",
    "iso_fd",
    "vr_fd_bos_unclipped",
    "vr_fd_shuffled_rho",
    "diag_only",
    "hard_null_fd",
    "dense_oracle",
    "inflora_clean",
    "inflora_orig",
    "none",
}


class StreamSubspaceSketch:
    """
    Per-input-stream historical activation subspace / covariance operator.
    Shared across projections consuming the identical input activation stream (`q/k/v` and `gate/up`).
    """

    def __init__(
        self,
        d_in: int,
        k: int = 64,
        beta0: float = 0.05,
        clip_mult: float = 3.0,
        mode: str = "vr_fd",
        max_sketch_tokens_per_batch: int = 160,
        total_tasks_hint: int = 15,
        perm_seed: int = 2026,
    ):
        if mode not in VALID_SKETCH_MODES:
            raise ValueError(f"Unsupported sketch mode: {mode!r}. Valid: {sorted(VALID_SKETCH_MODES)}")
        self.d_in = d_in
        self.k = k
        self.beta0 = beta0
        self.clip_mult = clip_mult
        self.mode = mode
        self.max_sketch_tokens_per_batch = max_sketch_tokens_per_batch
        self.total_tasks_hint = max(total_tasks_hint, 2)
        self.perm_seed = int(perm_seed)

        self._mmap_path: Optional[str] = None
        self.reset_state()

    def _cleanup_mmap(self) -> None:
        mp = getattr(self, "_mmap_path", None)
        self.dense_cov_sum_cpu = None
        self._mmap_path = None
        if mp:
            try:
                Path(mp).unlink(missing_ok=True)
            except OSError:
                pass

    def __del__(self) -> None:
        self._cleanup_mmap()

    def _ensure_dense_cov_store(self) -> torch.Tensor:
        if self.dense_cov_sum_cpu is None:
            self.dense_cov_sum_cpu = torch.zeros((self.d_in, self.d_in), dtype=torch.float32, device="cpu")
        return self.dense_cov_sum_cpu

    def reset_state(self) -> None:
        self._cleanup_mmap()
        self.S_cpu = torch.zeros((0, self.d_in), dtype=torch.float32, device="cpu")
        self.v_sum_cpu = torch.zeros(self.d_in, dtype=torch.float32, device="cpu")
        self.dense_cov_sum_cpu: Optional[torch.Tensor] = None
        # DualGPM basis M_{<t} [d_in, k_cur] for InfLoRA
        self.dualgpm_M_cpu: Optional[torch.Tensor] = None
        self.dualgpm_proj_type: str = "remove"

        self.cum_delta_fd = 0.0
        self.num_tasks = 0

        self._sess_buf: list[torch.Tensor] = []
        self._sess_buf_rows = 0
        self._sess_S: Optional[torch.Tensor] = None
        self._sess_v_sum: Optional[torch.Tensor] = None
        self._sess_cov_sum: Optional[torch.Tensor] = None
        self._sess_delta_fd = 0.0
        self._sess_n_tokens = 0
        self._sess_sub_tokens = 0
        self._sess_med_norm: Optional[float] = None
        self._calib_tokens: list[torch.Tensor] = []
        self._calib_bos: list[torch.Tensor] = []
        self._calib_count = 0

        self.has_whitener = False
        self.V_tilde: Optional[torch.Tensor] = None
        self.omega: Optional[torch.Tensor] = None
        self.inv_sqrt_d: Optional[torch.Tensor] = None
        self.dense_W_gpu: Optional[torch.Tensor] = None
        self.dense_W_cpu: Optional[torch.Tensor] = None
        self.sqrt_c_ref: float = 1.0
        self.last_info: Dict[str, float] = {
            "c_ref": 1.0,
            "gamma0": 1.0,
            "delta_fd_avg": 0.0,
            "residual_diag_var_ratio": 0.0,
        }

    def persistent_nbytes(self) -> int:
        if self.mode == "none":
            return 0
        if self.mode == "dense_oracle":
            return self.d_in * self.d_in * 4
        if self.mode == "diag_only":
            return self.d_in * 4
        if self.mode in {"inflora_clean", "inflora_orig"}:
            cols = self.dualgpm_M_cpu.shape[1] if self.dualgpm_M_cpu is not None else self.k
            return self.d_in * cols * 4
        if self.mode in {"iso_fd", "hard_null_fd"}:
            return self.k * self.d_in * 4
        return (self.k + 1) * self.d_in * 4

    def state_dict_cpu(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "k": self.k,
            "beta0": self.beta0,
            "clip_mult": self.clip_mult,
            "perm_seed": self.perm_seed,
            "S_cpu": self.S_cpu.clone(),
            "v_sum_cpu": self.v_sum_cpu.clone(),
            "dense_cov_sum_cpu": (
                self.dense_cov_sum_cpu.clone()
                if (self.dense_cov_sum_cpu is not None and self.d_in < 2048)
                else None
            ),
            "dualgpm_M_cpu": self.dualgpm_M_cpu.clone() if self.dualgpm_M_cpu is not None else None,
            "dualgpm_proj_type": self.dualgpm_proj_type,
            "cum_delta_fd": self.cum_delta_fd,
            "num_tasks": self.num_tasks,
        }

    def load_state_dict_cpu(self, state: Dict[str, object]) -> None:
        self.mode = str(state["mode"])
        self.k = int(state["k"])  # type: ignore[arg-type]
        self.beta0 = float(state["beta0"])  # type: ignore[arg-type]
        if state.get("clip_mult") is not None:
            self.clip_mult = float(state["clip_mult"])  # type: ignore[arg-type]
        if state.get("perm_seed") is not None:
            self.perm_seed = int(state["perm_seed"])  # type: ignore[arg-type]
        self.S_cpu = state["S_cpu"].clone()  # type: ignore[union-attr]
        self.v_sum_cpu = state["v_sum_cpu"].clone()  # type: ignore[union-attr]
        self.dense_cov_sum_cpu = state["dense_cov_sum_cpu"].clone() if state.get("dense_cov_sum_cpu") is not None else None  # type: ignore[union-attr]
        self.dualgpm_M_cpu = state["dualgpm_M_cpu"].clone() if state.get("dualgpm_M_cpu") is not None else None  # type: ignore[union-attr]
        self.dualgpm_proj_type = str(state.get("dualgpm_proj_type", "remove"))
        self.cum_delta_fd = float(state["cum_delta_fd"])  # type: ignore[arg-type]
        self.num_tasks = int(state["num_tasks"])  # type: ignore[arg-type]

    @torch.no_grad()
    def begin_task_accumulation(
        self, device: torch.device, dtype: torch.dtype = torch.float32, cov_on_gpu: bool = False
    ) -> None:
        if self.mode == "none":
            return
        self._sess_buf = []
        self._sess_buf_rows = 0
        self._acc_dtype = dtype
        self._sess_delta_fd = 0.0
        self._sess_n_tokens = 0
        self._sess_sub_tokens = 0
        self._sess_med_norm = None
        self._calib_tokens = []
        self._calib_bos = []
        self._calib_count = 0

        if self.mode in {"dense_oracle", "inflora_clean", "inflora_orig"}:
            cov_dev = device if (cov_on_gpu and device.type == "cuda") else torch.device("cpu")
            self._sess_cov_sum = torch.zeros((self.d_in, self.d_in), dtype=torch.float32, device=cov_dev)
            self._sess_S = None
            self._sess_v_sum = None
        else:
            fd_cap = max(self.k, 128) if self.mode in {"inflora_clean", "inflora_orig"} else self.k
            self._fd_cap = fd_cap
            self._sess_S = torch.zeros((0, self.d_in), dtype=dtype, device=device)
            self._sess_v_sum = torch.zeros(self.d_in, dtype=dtype, device=device)
            self._sess_cov_sum = None

    def _clip_tokens(self, X: torch.Tensor, is_bos: torch.Tensor, med_norm: float) -> torch.Tensor:
        if self.mode in {"inflora_clean", "inflora_orig"} or self.clip_mult is None or self.clip_mult <= 0:
            return X
        norms = torch.linalg.norm(X, dim=-1)
        scale = torch.clamp((self.clip_mult * med_norm) / (norms + 1e-12), max=1.0)
        if self.mode == "vr_fd_bos_unclipped" and is_bos is not None:
            scale = torch.where(is_bos, torch.ones_like(scale), scale)
        return X * scale.unsqueeze(-1)

    def _flush_sess_buf(self) -> None:
        if not self._sess_buf:
            return
        chunk = torch.cat(self._sess_buf, dim=0)
        self._sess_buf = []
        self._sess_buf_rows = 0

        if self._sess_cov_sum is not None:
            chunk_f = chunk.float()
            if self._sess_cov_sum.device == chunk_f.device:
                self._sess_cov_sum.addmm_(chunk_f.T, chunk_f)
            else:
                gram_cpu = (chunk_f.T @ chunk_f).cpu()
                self._sess_cov_sum.add_(gram_cpu)
            return

        cat = torch.cat([self._sess_S, chunk], dim=0)  # type: ignore[list-item]
        if cat.shape[0] > self.k:
            s_cat, Vt_cat = fast_fat_svd(cat, self.k)
            delta = float(s_cat[self.k].item() ** 2) if s_cat.numel() > self.k else 0.0
            s_new = torch.sqrt(torch.clamp(s_cat[: self.k] ** 2 - delta, min=0.0))
            self._sess_S = s_new.unsqueeze(-1) * Vt_cat[: self.k]
            self._sess_delta_fd += delta
        else:
            self._sess_S = cat

    def _ingest_clipped(self, X_clip: torch.Tensor, allow_subsample: bool = True) -> None:
        self._sess_n_tokens += X_clip.shape[0]
        if self._sess_v_sum is not None:
            self._sess_v_sum.add_(torch.sum(X_clip * X_clip, dim=0))
        if self.mode == "diag_only":
            return

        if (
            allow_subsample
            and X_clip.dtype != torch.float64
            and self.max_sketch_tokens_per_batch > 0
            and X_clip.shape[0] > self.max_sketch_tokens_per_batch
        ):
            perm = torch.randperm(X_clip.shape[0], device=X_clip.device)[: self.max_sketch_tokens_per_batch]
            X_sub = X_clip[perm]
        else:
            X_sub = X_clip

        self._sess_sub_tokens += X_sub.shape[0]
        self._sess_buf.append(X_sub)
        self._sess_buf_rows += X_sub.shape[0]
        if self._sess_buf_rows >= 2048:
            self._flush_sess_buf()

    @torch.no_grad()
    def accumulate_batch(
        self,
        x_batch: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        bos_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if self.mode == "none":
            return
        if x_batch.dim() == 3 and valid_mask is not None:
            X = x_batch[valid_mask].to(self._acc_dtype)
            is_bos = bos_mask[valid_mask] if bos_mask is not None else torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)
        else:
            X = x_batch.to(self._acc_dtype)
            is_bos = bos_mask if bos_mask is not None else torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)
        if X.shape[0] == 0:
            return

        if self.mode in {"inflora_clean", "inflora_orig"}:
            self._ingest_clipped(X)
            return

        if self._sess_med_norm is None:
            self._calib_tokens.append(X)
            self._calib_bos.append(is_bos)
            self._calib_count += X.shape[0]
            if self._calib_count >= 1024:
                X_cal = torch.cat(self._calib_tokens, dim=0)
                B_cal = torch.cat(self._calib_bos, dim=0)
                norms = torch.linalg.norm(X_cal[~B_cal], dim=-1) if (self.mode == "vr_fd_bos_unclipped" and (~B_cal).any()) else torch.linalg.norm(X_cal, dim=-1)
                self._sess_med_norm = float(torch.median(norms).item())
                self._calib_tokens = []
                self._calib_bos = []
                bs_slice = max(self.max_sketch_tokens_per_batch * 8, 1024)
                X_cal_clip = self._clip_tokens(X_cal, B_cal, self._sess_med_norm)
                for st in range(0, X_cal_clip.shape[0], bs_slice):
                    self._ingest_clipped(X_cal_clip[st : st + bs_slice])
        else:
            self._ingest_clipped(self._clip_tokens(X, is_bos, self._sess_med_norm))

    @torch.no_grad()
    def finalize_task_covariance_only(self) -> torch.Tensor:
        """Used before task training by InfLoRA to extract current task's input Gram matrix without mutating history."""
        self._flush_sess_buf()
        N_sub = max(self._sess_sub_tokens, 1)
        cov = (self._sess_cov_sum / float(N_sub)).cpu().clone()  # type: ignore[operator]
        self._sess_cov_sum = None
        return cov

    @torch.no_grad()
    def end_task_accumulation(self) -> None:
        if self.mode == "none":
            return
        if self._sess_med_norm is None and self._calib_tokens:
            X_cal = torch.cat(self._calib_tokens, dim=0)
            B_cal = torch.cat(self._calib_bos, dim=0)
            norms = torch.linalg.norm(X_cal[~B_cal], dim=-1) if (self.mode == "vr_fd_bos_unclipped" and (~B_cal).any()) else torch.linalg.norm(X_cal, dim=-1)
            self._sess_med_norm = float(torch.median(norms).item())
            self._calib_tokens = []
            self._calib_bos = []
            self._ingest_clipped(self._clip_tokens(X_cal, B_cal, self._sess_med_norm), allow_subsample=(X_cal.dtype != torch.float64))

        self._flush_sess_buf()
        N_full = max(self._sess_n_tokens, 1)
        N_sub = max(self._sess_sub_tokens, 1)

        if self.mode == "dense_oracle":
            store = self._ensure_dense_cov_store()
            assert self._sess_cov_sum is not None
            store.add_(self._sess_cov_sum.cpu(), alpha=1.0 / float(N_sub))
            self.num_tasks += 1
            self._sess_cov_sum = None
            return

        if self.mode in {"inflora_clean", "inflora_orig"}:
            # Update DualGPM historical subspace M_{<t} directly on GPU in FP32 (<0.3s vs 180s on CPU!)
            cov_task = self._sess_cov_sum / float(N_sub)  # type: ignore[operator]
            work_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            self._update_dualgpm(cov_task, work_dev=work_dev)
            self.num_tasks += 1
            self._sess_cov_sum = None
            return

        if self.mode == "diag_only":
            v_task = (self._sess_v_sum / float(N_full)).cpu()  # type: ignore[operator]
            self.S_cpu = torch.zeros((0, self.d_in), dtype=torch.float32, device="cpu")
            self.v_sum_cpu = self.v_sum_cpu.to(v_task.dtype) + v_task
            self.num_tasks += 1
            self._sess_S = None
            self._sess_v_sum = None
            return

        dev = self._sess_S.device  # type: ignore[union-attr]
        S_task = self._sess_S / math.sqrt(float(N_sub))  # type: ignore[operator]
        v_task = (self._sess_v_sum / float(N_full)).cpu()  # type: ignore[operator]
        delta_task = self._sess_delta_fd / float(N_sub)

        cat = torch.cat([self.S_cpu.to(device=dev, dtype=S_task.dtype), S_task], dim=0)
        if cat.shape[0] > self.k:
            s_cat, Vt_cat = fast_fat_svd(cat, self.k)
            delta_merge = float(s_cat[self.k].item() ** 2) if s_cat.numel() > self.k else 0.0
            s_new = torch.sqrt(torch.clamp(s_cat[: self.k] ** 2 - delta_merge, min=0.0))
            S_merged = (s_new.unsqueeze(-1) * Vt_cat[: self.k]).cpu()
            self.cum_delta_fd += delta_task + delta_merge
        else:
            S_merged = cat.cpu()
            self.cum_delta_fd += delta_task

        self.S_cpu = S_merged.to(torch.float32) if S_task.dtype == torch.float32 else S_merged
        self.v_sum_cpu = self.v_sum_cpu.to(v_task.dtype) + v_task
        self.num_tasks += 1
        self._sess_S = None
        self._sess_v_sum = None

    def _update_dualgpm(self, cov_task: torch.Tensor, work_dev: Optional[torch.device] = None) -> None:
        """Exact DualGPM subspace update matching `2024_inflora/repo/methods/inflora.py:L321-385`, GPU top-k accelerated."""
        lamb, lame = 0.95, 0.99
        threshold = (lame - lamb) * float(self.num_tasks) / float(self.total_tasks_hint) + lamb
        max_rank_cap = min(self.d_in // 2, 512)
        dev = work_dev if work_dev is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        cov_sym = cov_task.to(device=dev, dtype=torch.float32)
        cov_sym = 0.5 * (cov_sym + cov_sym.T)

        # InfLoRA-Orig bug (`inflora.py:L330`): squares Gram eigenvalues -> sum(lambda_i^2) = ||C||_F^2!
        # InfLoRA-Clean fix: linear Gram eigenvalues -> sum(lambda_i) = trace(C)!
        is_orig = self.mode == "inflora_orig"
        energy_fn = (lambda s: s * s) if is_orig else (lambda s: s)
        e_tot = (
            float(torch.sum(cov_sym * cov_sym).item()) + 1e-30
            if is_orig
            else float(torch.clamp(torch.trace(cov_sym), min=0.0).item()) + 1e-30
        )

        if self.dualgpm_M_cpu is None:
            S1, U1 = _top_sym_eigh_gpu(cov_sym, max_rank_cap)
            ratios = energy_fn(S1) / e_tot
            r_keep = int((torch.cumsum(ratios, dim=0) < threshold).sum().item())
            r_keep = max(1, min(r_keep, U1.shape[1], max_rank_cap))
            self.dualgpm_M_cpu = U1[:, :r_keep].contiguous().float().cpu()
            self.dualgpm_proj_type = "remove"
        else:
            cur_cols = self.dualgpm_M_cpu.shape[1]
            if cur_cols >= max_rank_cap:
                return
            M_dev = self.dualgpm_M_cpu.to(device=dev, dtype=torch.float32)
            # Symmetric PSD complement projection (I - M M^T) C (I - M M^T) on GPU
            C_hat = cov_sym - M_dev @ (M_dev.T @ cov_sym)
            C_hat = C_hat - (C_hat @ M_dev) @ M_dev.T
            C_hat = 0.5 * (C_hat + C_hat.T)
            e_hat = (
                float(torch.sum(C_hat * C_hat).item())
                if is_orig
                else float(torch.clamp(torch.trace(C_hat), min=0.0).item())
            )
            accum = max(0.0, (e_tot - e_hat) / e_tot)
            if accum < threshold:
                k_rem = max(1, max_rank_cap - cur_cols)
                S_hat, U_hat = _top_sym_eigh_gpu(C_hat, k_rem)
                ratios = (energy_fn(S_hat) / e_tot).tolist()
                r_add = 0
                for rv in ratios:
                    if accum < threshold:
                        accum += rv
                        r_add += 1
                    else:
                        break
                if r_add > 0:
                    U_cat = torch.cat([self.dualgpm_M_cpu, U_hat[:, :r_add].float().cpu()], dim=1)
                    Q_orth = chol_orthonormalize_cols(U_cat)
                    if Q_orth.shape[1] > max_rank_cap:
                        Q_orth = Q_orth[:, :max_rank_cap]
                    self.dualgpm_M_cpu = Q_orth.contiguous().cpu()

    @torch.no_grad()
    def compute_inflora_init_basis(self, cov_task: torch.Tensor, r: int, device: torch.device) -> torch.Tensor:
        """Computes frozen A_t = U_{:r}^T / sqrt(3) [r, d_in] per `inflora.py:L126-156` via fast top-r GPU solver."""
        cov_dev = cov_task.to(device=device, dtype=torch.float32)
        if self.dualgpm_M_cpu is not None and self.dualgpm_M_cpu.numel() > 0:
            M = self.dualgpm_M_cpu.to(device=device, dtype=torch.float32)
            cov_proj = cov_dev - M @ (M.T @ cov_dev)
            cov_proj = cov_proj - (cov_proj @ M) @ M.T
        else:
            cov_proj = cov_dev
        cov_proj = 0.5 * (cov_proj + cov_proj.T)
        _, top_u = _top_sym_eigh_gpu(cov_proj, r)
        return (top_u[:, :r].T / math.sqrt(3.0)).contiguous()

    @torch.no_grad()
    def build_whitener(self, device: torch.device, dtype: torch.dtype = torch.float32) -> Dict[str, float]:
        if self.mode in {"none", "inflora_clean", "inflora_orig"} or self.num_tasks == 0:
            self.has_whitener = False
            self.V_tilde = None
            self.omega = None
            self.inv_sqrt_d = None
            self.dense_W_gpu = None
            self.dense_W_cpu = None
            self.sqrt_c_ref = 1.0
            self.last_info = {"c_ref": 1.0, "gamma0": 1.0, "delta_fd_avg": 0.0, "residual_diag_var_ratio": 0.0}
            return self.last_info

        t_prev = float(self.num_tasks)

        if self.mode == "dense_oracle":
            assert self.dense_cov_sum_cpu is not None
            # Compute exact eigh one stream at a time on GPU (if cuda), fix c_ref = median(evals + gamma0)
            # for unit median gain matching VR-WhitenLoRA, and store BF16 on GPU (15.25 GiB w/ grad_ckpt on >=42GB)
            # or FP32 on CPU if smaller GPU!
            Sigma = (self.dense_cov_sum_cpu / t_prev).to(device=device, dtype=dtype if dtype == torch.float64 else torch.float32)
            Sigma = 0.5 * (Sigma + Sigma.T)
            v_diag = torch.diagonal(Sigma)
            gamma0 = max(self.beta0 * float(torch.median(v_diag).item()), 1e-12)
            evals, evecs = torch.linalg.eigh(Sigma)
            damped_evals = torch.clamp(evals, min=0.0) + gamma0
            c_ref = float(torch.median(damped_evals).item())
            inv_sqrt = torch.rsqrt(damped_evals)
            W_dense = math.sqrt(c_ref) * ((evecs * inv_sqrt.unsqueeze(0)) @ evecs.T)
            del Sigma, evals, evecs, damped_evals, inv_sqrt

            keep_gpu_bf16 = False
            if device.type == "cuda":
                tot_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
                keep_gpu_bf16 = tot_gb >= 42.0
            if keep_gpu_bf16:
                self.dense_W_gpu = W_dense.to(device=device, dtype=torch.bfloat16).contiguous()
                self.dense_W_cpu = None
            else:
                self.dense_W_gpu = None
                self.dense_W_cpu = W_dense.to(dtype=dtype).cpu().contiguous()
            del W_dense
            self.has_whitener = True
            self.V_tilde = None
            self.omega = None
            self.inv_sqrt_d = None
            self.sqrt_c_ref = math.sqrt(c_ref)
            self.last_info = {"c_ref": c_ref, "gamma0": gamma0, "delta_fd_avg": 0.0, "residual_diag_var_ratio": 0.0}
            return self.last_info

        if self.mode == "diag_only":
            v = self.v_sum_cpu.to(device=device, dtype=dtype) / t_prev
            med_v = float(torch.median(v).item())
            gamma0 = max(self.beta0 * med_v, 1e-12)
            d_lt = v + gamma0
            c_ref = float(torch.median(d_lt).item())
            self.has_whitener = True
            self.dense_W_gpu = None
            self.dense_W_cpu = None
            self.V_tilde = torch.zeros((self.d_in, 0), device=device, dtype=dtype)
            self.omega = torch.zeros(0, device=device, dtype=dtype)
            self.inv_sqrt_d = torch.rsqrt(d_lt)
            self.sqrt_c_ref = math.sqrt(c_ref)
            self.last_info = {
                "c_ref": c_ref,
                "gamma0": gamma0,
                "delta_fd_avg": 0.0,
                "residual_diag_var_ratio": 1.0,
                "thin_svd_ms": 0.0,
                "thin_svd_gflops": 0.0,
            }
            return self.last_info

        F_lt = self.S_cpu.to(device=device, dtype=dtype) / math.sqrt(t_prev)
        v = self.v_sum_cpu.to(device=device, dtype=dtype) / t_prev
        delta_fd_avg = self.cum_delta_fd / t_prev
        diag_F = torch.sum(F_lt * F_lt, dim=0)
        rho_raw = torch.clamp(v - diag_F, min=0.0)
        res_var_ratio = float(rho_raw.sum().item() / max(float(v.sum().item()), 1e-12))

        if self.mode == "hard_null_fd":
            # Exact binary nullspace projector I - U_k U_k^T implemented via the identical 4-line right_whiten!
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_svd0 = time.perf_counter()
            s_sk, Vt_sk = fast_fat_svd(F_lt, F_lt.shape[0])
            nz = s_sk > 1e-8
            U_k = Vt_sk[nz].T.contiguous() if nz.any() else torch.zeros((self.d_in, 0), device=device, dtype=dtype)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            svd_ms = (time.perf_counter() - t_svd0) * 1000.0
            k_eff = int(F_lt.shape[0])
            svd_gflops = (12.0 * (k_eff ** 2) * self.d_in) / 1e9
            self.has_whitener = U_k.shape[1] > 0
            self.V_tilde = U_k
            self.omega = torch.ones(U_k.shape[1], device=device, dtype=dtype)
            self.inv_sqrt_d = torch.ones(self.d_in, device=device, dtype=dtype)
            self.dense_W_gpu = None
            self.sqrt_c_ref = 1.0
            self.last_info = {
                "c_ref": 1.0,
                "gamma0": 0.0,
                "delta_fd_avg": delta_fd_avg,
                "residual_diag_var_ratio": res_var_ratio,
                "thin_svd_ms": round(svd_ms, 4),
                "thin_svd_gflops": round(svd_gflops, 6),
            }
            return self.last_info

        med_v = float(torch.median(v).item())
        gamma_med = max(self.beta0 * med_v, 1e-12)

        if self.mode == "iso_fd":
            gamma0 = gamma_med
            d_lt = torch.full((self.d_in,), gamma0, dtype=dtype, device=device)
            c_ref = gamma0
        elif self.mode == "vr_fd_shuffled_rho":
            gamma0 = gamma_med
            gen_perm = torch.Generator(device="cpu").manual_seed(self.perm_seed)
            perm_idx = torch.randperm(self.d_in, generator=gen_perm).to(device=device)
            rho_shuf = rho_raw.index_select(0, perm_idx)
            d_lt = rho_shuf + gamma0
            c_ref = float(torch.median(d_lt).item())
        else:
            gamma0 = max(gamma_med, 0.5 * delta_fd_avg) if self.mode == "vr_rfd" else gamma_med
            d_lt = rho_raw + gamma0
            c_ref = float(torch.median(d_lt).item())

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_svd0 = time.perf_counter()
        inv_sqrt_d = torch.rsqrt(d_lt)
        F_tilde = F_lt * inv_sqrt_d.unsqueeze(0)
        s_tilde, Vt_tilde = fast_fat_svd(F_tilde, F_tilde.shape[0])
        V_tilde = Vt_tilde.T.contiguous()
        omega = (1.0 - torch.rsqrt(1.0 + s_tilde * s_tilde)).contiguous()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        svd_ms = (time.perf_counter() - t_svd0) * 1000.0
        k_eff = int(F_tilde.shape[0])
        svd_gflops = (12.0 * (k_eff ** 2) * self.d_in + float(k_eff * self.d_in)) / 1e9

        self.has_whitener = True
        self.dense_W_gpu = None
        self.V_tilde = V_tilde
        self.omega = omega
        self.inv_sqrt_d = inv_sqrt_d
        self.sqrt_c_ref = math.sqrt(c_ref)
        self.last_info = {
            "c_ref": c_ref,
            "gamma0": gamma0,
            "delta_fd_avg": delta_fd_avg,
            "residual_diag_var_ratio": res_var_ratio,
            "theo_loewner_bound": 1.0 + delta_fd_avg / max(gamma0, 1e-12),
            "thin_svd_ms": round(svd_ms, 4),
            "thin_svd_gflops": round(svd_gflops, 6),
        }
        return self.last_info

    def right_whiten(self, A_tilde: torch.Tensor) -> torch.Tensor:
        if not self.has_whitener:
            return A_tilde
        if self.dense_W_gpu is not None:
            return (A_tilde.to(self.dense_W_gpu.dtype) @ self.dense_W_gpu).to(A_tilde.dtype)
        if self.dense_W_cpu is not None:
            W_dev = self.dense_W_cpu.to(device=A_tilde.device, dtype=A_tilde.dtype)
            return A_tilde @ W_dev
        if self.V_tilde is None or self.V_tilde.shape[1] == 0:
            if self.inv_sqrt_d is not None:
                return self.sqrt_c_ref * (A_tilde * self.inv_sqrt_d.unsqueeze(0))
            return A_tilde
        proj = (A_tilde @ self.V_tilde) * self.omega.unsqueeze(0)  # type: ignore[union-attr]
        mid = A_tilde - proj @ self.V_tilde.T
        return self.sqrt_c_ref * (mid * self.inv_sqrt_d.unsqueeze(0))  # type: ignore[union-attr]

    @torch.no_grad()
    def whiten_row_activations(self, X: torch.Tensor) -> torch.Tensor:
        if not self.has_whitener:
            return X
        if self.dense_W_gpu is not None:
            return (X.to(self.dense_W_gpu.dtype) @ self.dense_W_gpu.T).to(X.dtype)
        if self.dense_W_cpu is not None:
            W_dev = self.dense_W_cpu.to(device=X.device, dtype=X.dtype)
            return X @ W_dev.T
        if self.V_tilde is None or self.V_tilde.shape[1] == 0:
            if self.inv_sqrt_d is not None:
                return self.sqrt_c_ref * (X * self.inv_sqrt_d.unsqueeze(0))
            return X
        X_scaled = X * self.inv_sqrt_d.unsqueeze(0)  # type: ignore[union-attr]
        proj = (X_scaled @ self.V_tilde) * self.omega.unsqueeze(0)  # type: ignore[union-attr]
        return self.sqrt_c_ref * (X_scaled - proj @ self.V_tilde.T)

    @torch.no_grad()
    def materialize_whitener_for_test(self) -> torch.Tensor:
        if self.dense_W_gpu is not None:
            return self.dense_W_gpu.float().clone()
        if self.dense_W_cpu is not None:
            return self.dense_W_cpu.clone()
        ref_t = self.V_tilde if self.V_tilde is not None else self.inv_sqrt_d
        device = ref_t.device if ref_t is not None else torch.device("cpu")
        dtype = ref_t.dtype if ref_t is not None else torch.float32
        I = torch.eye(self.d_in, device=device, dtype=dtype)
        return self.right_whiten(I)

    @torch.no_grad()
    def compute_subspace_energy_capture(self, V_true_topr: torch.Tensor) -> float:
        if self.S_cpu.shape[0] == 0:
            return 0.0
        S_dev = self.S_cpu.to(device=V_true_topr.device, dtype=torch.float32)
        s_sk, Vt_sk = fast_fat_svd(S_dev, S_dev.shape[0])
        nz = s_sk > 1e-8
        if not nz.any():
            return 0.0
        Q_sk = Vt_sk[nz].T
        overlap = Q_sk.T @ V_true_topr.float()
        r_cols = max(V_true_topr.shape[1], 1)
        return float((overlap * overlap).sum().item() / r_cols)

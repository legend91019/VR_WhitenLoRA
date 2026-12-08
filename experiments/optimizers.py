#!/usr/bin/env python3
"""
Unified Optimizer Suite for Continual Low-Rank Adaptation (`optimizers.py`).

Supports:
  - Standard `AdamW` (weight_decay=0.01) for `VR-WhitenLoRA`, `Iso-FD`, `Hard-Null`, `IncLoRA`,
    `O-LoRA`, `InfLoRA`, `EWC-LoRA`, `SLAO`, `MTL`, `Norm-Matched IncLoRA`, `MLoRA-Dense-Oracle`.
  - `LoRA+` (`2024_loraplus`): `lr_B = 16.0 * lr_A` with `AdamW`.
  - `CoDyRA` (`2026_codyra`): `AdamW` (`wd=0.01` on `A, B`, `wd=0.0` on `w`) + linear-ramp
    proximal soft-thresholding on `w` after the first `50%` dense warmup steps (`kappa_max=0.005`).
  - Shape-batched `Muon` (`2026_muon_cl` & `VR-Sketch-MLoRA-QR`) and `VR-TSLoRA` (`NS5` + damped metric).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import torch

from lora_layers import ContinualLoRALinear


MUON_FAMILY_METHODS = {"inclora_muon", "vr_whiten_muon", "vr_sketch_mlora_qr", "vr_tslora"}


def ns5_polar_batched(M: torch.Tensor, steps: int = 5, use_bf16: bool = True, eps: float = 1e-12) -> torch.Tensor:
    squeeze_out = False
    if M.dim() == 2:
        M = M.unsqueeze(0)
        squeeze_out = True

    orig_dtype = M.dtype
    work_dtype = torch.bfloat16 if (use_bf16 and M.is_cuda) else orig_dtype
    transposed = False
    X = M
    if X.shape[-2] > X.shape[-1]:
        X = X.transpose(-1, -2)
        transposed = True

    norms = torch.linalg.matrix_norm(X, ord="fro", keepdim=True) + eps
    X = (X / norms).to(work_dtype)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)

    if transposed:
        X = X.transpose(-1, -2)
    out = X.to(orig_dtype)
    return out.squeeze(0) if squeeze_out else out


def batched_inv_sqrt_covariant(G_batch: torch.Tensor, eps_rel: float = 1e-3, eps_abs: float = 1e-30) -> torch.Tensor:
    G_clean = torch.nan_to_num(G_batch, nan=0.0, posinf=1e6, neginf=-1e6)
    G_sym = 0.5 * (G_clean + G_clean.transpose(-1, -2))
    mean_eig = torch.diagonal(G_sym, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)
    eps = eps_rel * torch.clamp(mean_eig, min=0.0) + eps_abs
    if G_sym.is_cuda and G_sym.shape[-1] <= 64:
        evals_c, evecs_c = torch.linalg.eigh(G_sym.float().cpu())
        evals = evals_c.to(device=G_batch.device, dtype=G_batch.dtype)
        evecs = evecs_c.to(device=G_batch.device, dtype=G_batch.dtype)
    else:
        try:
            evals, evecs = torch.linalg.eigh(G_sym)
        except RuntimeError:
            evals_c, evecs_c = torch.linalg.eigh(G_sym.double().cpu())
            evals = evals_c.to(device=G_batch.device, dtype=G_batch.dtype)
            evecs = evecs_c.to(device=G_batch.device, dtype=G_batch.dtype)
    inv_sqrt = torch.rsqrt(torch.clamp(evals, min=0.0) + eps)
    return (evecs * inv_sqrt.unsqueeze(-2)) @ evecs.transpose(-1, -2)


def batched_thin_spec_norms_from_grams(G_batch: torch.Tensor, eps_abs: float = 1e-30) -> torch.Tensor:
    G_clean = torch.nan_to_num(G_batch, nan=0.0, posinf=1e6, neginf=-1e6)
    G_sym = 0.5 * (G_clean + G_clean.transpose(-1, -2))
    if G_sym.is_cuda and G_sym.shape[-1] <= 64:
        evals = torch.linalg.eigvalsh(G_sym.float().cpu()).to(device=G_batch.device, dtype=G_batch.dtype)
    else:
        try:
            evals = torch.linalg.eigvalsh(G_sym)
        except RuntimeError:
            evals = torch.linalg.eigvalsh(G_sym.double().cpu()).to(device=G_batch.device, dtype=G_batch.dtype)
    return torch.sqrt(torch.clamp(evals[:, -1], min=0.0) + eps_abs)


class ContinualOptimizer:
    def __init__(
        self,
        adapters: List[ContinualLoRALinear],
        method: str,
        lr: float,
        total_steps: int = 100,
        weight_decay: float = 0.01,
        loraplus_ratio: float = 16.0,
        codyra_dense_ratio: float = 0.5,
        codyra_kappa_max: float = 0.005,
        beta: float = 0.9,
        eps_rel: float = 1e-3,
        use_bf16_ns5: bool = True,
    ):
        self.adapters = adapters
        self.method = method
        self.lr = lr
        self.total_steps = max(total_steps, 1)
        self.codyra_dense_ratio = codyra_dense_ratio
        self.codyra_kappa_max = codyra_kappa_max
        self.beta = beta
        self.eps_rel = eps_rel
        self.use_bf16_ns5 = use_bf16_ns5
        self.step_idx = 0

        groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, ad in enumerate(adapters):
            groups[(ad.d_out, ad.d_in)].append(idx)
        self.shape_groups: List[List[int]] = list(groups.values())

        if method in MUON_FAMILY_METHODS:
            self._adamw: Optional[torch.optim.AdamW] = None
            self.M_B = [torch.zeros_like(ad.lora_B.data) for ad in adapters]
            self.M_A = [torch.zeros_like(ad.lora_A.data) for ad in adapters]
        elif method == "loraplus_adamw":
            b_params = [ad.lora_B for ad in adapters if ad.lora_B.requires_grad]
            a_params = [ad.lora_A for ad in adapters if ad.lora_A.requires_grad]
            self._adamw = torch.optim.AdamW(
                [
                    {"params": a_params, "lr": lr, "weight_decay": weight_decay},
                    {"params": b_params, "lr": lr * loraplus_ratio, "weight_decay": weight_decay},
                ]
            )
            self.M_B, self.M_A = [], []
        elif method == "codyra":
            ab_params = []
            w_params = []
            for ad in adapters:
                ab_params.append(ad.lora_B)
                if ad.lora_A.requires_grad:
                    ab_params.append(ad.lora_A)
                if ad.codyra_w.requires_grad:
                    w_params.append(ad.codyra_w)
            self._adamw = torch.optim.AdamW(
                [
                    {"params": ab_params, "lr": lr, "weight_decay": weight_decay},
                    {"params": w_params, "lr": lr, "weight_decay": 0.0},
                ]
            )
            self.M_B, self.M_A = [], []
        else:
            # Official O-LoRA uses weight_decay=0 onolora_orig (`emnlp2023.tex:L586`)
            wd_eff = 0.0 if method == "olora_orig" else weight_decay
            params = []
            for ad in adapters:
                params.append(ad.lora_B)
                if ad.lora_A.requires_grad:
                    params.append(ad.lora_A)
            self._adamw = torch.optim.AdamW(params, lr=lr, weight_decay=wd_eff)
            self.M_B, self.M_A = [], []

    def zero_grad(self) -> None:
        for ad in self.adapters:
            ad.lora_B.grad = None
            ad.lora_A.grad = None
            ad.codyra_w.grad = None

    @torch.no_grad()
    def step(self) -> None:
        if self._adamw is not None:
            self._adamw.step()
            if self.method == "codyra":
                # CoDyRA proximal soft-thresholding (`camera_ready.tex:L320-323`, `appendix_revised.tex:L216`)
                dense_steps = int(round(self.total_steps * self.codyra_dense_ratio))
                if self.step_idx >= dense_steps:
                    denom = max(self.total_steps - dense_steps, 1)
                    prog = min(1.0, float(self.step_idx - dense_steps + 1) / float(denom))
                    kappa = self.codyra_kappa_max * prog
                    for ad in self.adapters:
                        w = ad.codyra_w.data
                        ad.codyra_w.data.copy_(torch.sign(w) * torch.clamp(torch.abs(w) - kappa, min=0.0))
            self.step_idx += 1
            return

        N = len(self.adapters)
        b = self.beta
        one_minus_b = 1.0 - b
        for i, ad in enumerate(self.adapters):
            if ad.lora_B.grad is not None:
                self.M_B[i].mul_(b).add_(ad.lora_B.grad.data, alpha=one_minus_b)
            if ad.lora_A.requires_grad and ad.lora_A.grad is not None:
                self.M_A[i].mul_(b).add_(ad.lora_A.grad.data, alpha=one_minus_b)

        if self.method in {"inclora_muon", "vr_whiten_muon"}:
            for idxs in self.shape_groups:
                MB_stack = torch.stack([self.M_B[i] for i in idxs], dim=0)
                OB_stack = ns5_polar_batched(MB_stack, use_bf16=self.use_bf16_ns5)
                for k, i in enumerate(idxs):
                    self.adapters[i].lora_B.data.add_(-self.lr * OB_stack[k])
                if self.step_idx >= 1:
                    MA_stack = torch.stack([self.M_A[i] for i in idxs], dim=0)
                    OA_stack = ns5_polar_batched(MA_stack, use_bf16=self.use_bf16_ns5)
                    for k, i in enumerate(idxs):
                        self.adapters[i].lora_A.data.add_(-self.lr * OA_stack[k])
            self.step_idx += 1
            return

        if self.method == "vr_sketch_mlora_qr":
            U_Bs: List[Optional[torch.Tensor]] = [None] * N
            for idxs in self.shape_groups:
                MB_stack = torch.stack([self.M_B[i] for i in idxs], dim=0)
                UB_stack = ns5_polar_batched(MB_stack, use_bf16=self.use_bf16_ns5)
                for k, i in enumerate(idxs):
                    U_Bs[i] = UB_stack[k]
            G_UB = torch.stack([u.T @ u for u in U_Bs], dim=0)  # type: ignore[union-attr]
            scales = (-self.lr) / (batched_thin_spec_norms_from_grams(G_UB) + 1e-30)
            for i, ad in enumerate(self.adapters):
                ad.lora_B.data.add_(U_Bs[i] * scales[i])  # type: ignore[operator]
            self.step_idx += 1
            return

        # VR-TSLoRA (with Round-3 damped-metric self-consistent denominators)
        if self.step_idx == 0:
            G_A = torch.stack([ad.lora_A.data @ ad.lora_A.data.T for ad in self.adapters], dim=0)
            R_As = batched_inv_sqrt_covariant(G_A, eps_rel=self.eps_rel)
            D_Bs: List[Optional[torch.Tensor]] = [None] * N
            for idxs in self.shape_groups:
                PB_stack = torch.bmm(torch.stack([self.M_B[i] for i in idxs], dim=0), R_As[idxs])
                UB_stack = ns5_polar_batched(PB_stack, use_bf16=self.use_bf16_ns5)
                DB_stack = torch.bmm(UB_stack, R_As[idxs])
                for k, i in enumerate(idxs):
                    D_Bs[i] = DB_stack[k]
            G_A_sym = 0.5 * (G_A + G_A.transpose(-1, -2))
            if G_A_sym.is_cuda and G_A_sym.shape[-1] <= 64:
                ev_c, ec_c = torch.linalg.eigh(G_A_sym.float().cpu())
                evals_GA, evecs_GA = ev_c.to(device=G_A.device, dtype=G_A.dtype), ec_c.to(device=G_A.device, dtype=G_A.dtype)
            else:
                evals_GA, evecs_GA = torch.linalg.eigh(G_A_sym)
            sqrt_GA = (evecs_GA * torch.sqrt(torch.clamp(evals_GA, min=0.0)).unsqueeze(-2)) @ evecs_GA.transpose(-1, -2)
            DB_grams = torch.stack([d.T @ d for d in D_Bs], dim=0)  # type: ignore[union-attr]
            sym_grams = torch.bmm(torch.bmm(sqrt_GA, DB_grams), sqrt_GA)
            scales_s0 = (-self.lr) / (batched_thin_spec_norms_from_grams(sym_grams) + 1e-30)
            for i, ad in enumerate(self.adapters):
                ad.lora_B.data.add_(D_Bs[i] * scales_s0[i])  # type: ignore[operator]
        else:
            grams_A = [ad.lora_A.data @ ad.lora_A.data.T for ad in self.adapters]
            grams_B = [ad.lora_B.data.T @ ad.lora_B.data for ad in self.adapters]
            R_all = batched_inv_sqrt_covariant(torch.stack(grams_A + grams_B, dim=0), eps_rel=self.eps_rel)
            R_As, R_Bs = R_all[:N], R_all[N:]
            U_Bs, U_As, D_Bs, D_As = [None] * N, [None] * N, [None] * N, [None] * N
            for idxs in self.shape_groups:
                PB_stack = torch.bmm(torch.stack([self.M_B[i] for i in idxs], dim=0), R_As[idxs])
                PA_stack = torch.bmm(R_Bs[idxs], torch.stack([self.M_A[i] for i in idxs], dim=0))
                UB_stack = ns5_polar_batched(PB_stack, use_bf16=self.use_bf16_ns5)
                UA_stack = ns5_polar_batched(PA_stack, use_bf16=self.use_bf16_ns5)
                DB_stack = torch.bmm(UB_stack, R_As[idxs])
                DA_stack = torch.bmm(R_Bs[idxs], UA_stack)
                for k, i in enumerate(idxs):
                    U_Bs[i], U_As[i], D_Bs[i], D_As[i] = UB_stack[k], UA_stack[k], DB_stack[k], DA_stack[k]
            U_grams = torch.stack([u.T @ u for u in U_Bs] + [u @ u.T for u in U_As], dim=0)  # type: ignore[union-attr]
            U_norms = batched_thin_spec_norms_from_grams(U_grams)
            scales_B = (-0.5 * self.lr) / (U_norms[:N] + 1e-30)
            scales_A = (-0.5 * self.lr) / (U_norms[N:] + 1e-30)
            for i, ad in enumerate(self.adapters):
                ad.lora_B.data.add_(D_Bs[i] * scales_B[i])  # type: ignore[operator]
                ad.lora_A.data.add_(D_As[i] * scales_A[i])  # type: ignore[operator]

        for idxs in self.shape_groups:
            A_stack = torch.stack([self.adapters[i].lora_A.data for i in idxs], dim=0)
            B_stack = torch.stack([self.adapters[i].lora_B.data for i in idxs], dim=0)
            nA = torch.linalg.matrix_norm(A_stack, ord="fro")
            nB = torch.linalg.matrix_norm(B_stack, ord="fro")
            valid = (nA > 1e-28) & (nB > 1e-28)
            c_vec = torch.where(valid, torch.sqrt(nA / torch.clamp(nB, min=1e-30)), torch.ones_like(nA))
            inv_c_vec = 1.0 / c_vec
            for k, i in enumerate(idxs):
                ck, ick = c_vec[k], inv_c_vec[k]
                self.adapters[i].lora_B.data.mul_(ck)
                self.adapters[i].lora_A.data.mul_(ick)
                self.M_B[i].mul_(ick)
                self.M_A[i].mul_(ck)

        self.step_idx += 1

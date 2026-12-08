#!/usr/bin/env python3
"""
Unified 7-Module Continual LoRA Linear Wrapper (`lora_layers.py`).

Faithfully implements:
  1. Proposed `VR-WhitenLoRA` & Matched-`AdamW` Ablation Ladder (`Iso-FD`, `Hard-Null`, `Dense-Oracle`)
  2. `VR-Sketch-MLoRA-QR` & `VR-TSLoRA` (for $2\times 2$ optimizer interaction analysis)
  3. `IncLoRA`, `LoRA+`, `MTL`, and `Norm-Matched IncLoRA` (exact layerwise ||dW||_F counterfactual)
  4. `O-LoRA-Clean` & `O-LoRA-Orig` (`2023_olora/repo/src/uie_trainer_lora.py:L91-110`)
  5. `InfLoRA-Clean` & `InfLoRA-Orig` (`2024_inflora/repo/methods/inflora.py:L126-156`)
  6. `EWC-LoRA-Clean` (`2026_ewclora` Prop. 3 closed-form gradient without O(d^2) autograd graph!)
  7. `CoDyRA` (`2026_codyra` `camera_ready.tex:L240-330` gated low-rank + proximal soft-thresholding)
  8. `SLAO` (`2026_slao` `arxiv_main.tex:L291-318` QR Last-FT warm-start + 1/sqrt(t) asymmetric merge)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from sketches import StreamSubspaceSketch


TARGET_STREAM_MAP: Dict[str, Tuple[str, str]] = {
    "q_proj": ("self_attn", "attn_in"),
    "k_proj": ("self_attn", "attn_in"),
    "v_proj": ("self_attn", "attn_in"),
    "o_proj": ("self_attn", "o_in"),
    "gate_proj": ("mlp", "mlp_in"),
    "up_proj": ("mlp", "mlp_in"),
    "down_proj": ("mlp", "down_in"),
}

STREAM_ID_OFFSET: Dict[str, int] = {
    "attn_in": 0,
    "o_in": 1,
    "mlp_in": 2,
    "down_in": 3,
}

WHITENED_METHODS = {
    "vr_whiten_adamw",
    "vr_whiten_kaiming_adamw",
    "vr_whiten_unclipped_adamw",
    "vr_diag_only_adamw",
    "vr_shuffled_rho_adamw",
    "vr_down_only_adamw",
    "vr_whiten_muon",
    "vr_rfd_adamw",
    "vr_whiten_bos_unclipped",
    "iso_fd_adamw",
    "hard_null_adamw",
    "mlora_dense_oracle",
    "vr_tslora",
}


def resolve_stream_sketch_mode(sketch_mode: str, stream_name: str) -> str:
    if sketch_mode == "vr_down_only":
        return "vr_fd" if stream_name == "down_in" else "iso_fd"
    return sketch_mode


class ContinualLoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        stream_sketch: StreamSubspaceSketch,
        r: int = 8,
        alpha: float = 16.0,
        layer_idx: int = 0,
        proj_name: str = "",
        adapter_key: str = "",
    ):
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.stream_sketch = stream_sketch
        self.d_in = base_layer.in_features
        self.d_out = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.layer_idx = layer_idx
        self.proj_name = proj_name
        self.adapter_key = adapter_key

        dev = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.zeros((r, self.d_in), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.d_out, r), dtype=torch.float32, device=dev))
        # CoDyRA importance gate vector w in R^r (inactive=None for all other methods)
        self.codyra_w = nn.Parameter(torch.ones(r, dtype=torch.float32, device=dev), requires_grad=False)

        self.active_lora = False
        self.use_forward_whiten = False
        self.use_codyra_gate = False
        self._step_A_eff_graph: Optional[torch.Tensor] = None
        self._step_A_eff_leaf: Optional[torch.Tensor] = None

        # Method-specific persistent states (tracked accurately in persistent_extra_nbytes!)
        self.olora_hist_A: List[torch.Tensor] = []  # each [r, d_in] FP32 on GPU/CPU
        self.ewc_fisher_W: Optional[torch.Tensor] = None  # [d_out, d_in] BF16 (GPU if >=40G else CPU)
        self.slao_B_merge: Optional[torch.Tensor] = None
        self.slao_A_merge: Optional[torch.Tensor] = None
        self.slao_B_last_ft: Optional[torch.Tensor] = None
        self.slao_A_last_ft: Optional[torch.Tensor] = None
        self.init_W0_cpu: Optional[torch.Tensor] = base_layer.weight.data.detach().cpu().clone()

    def persistent_extra_nbytes(self, method: str) -> int:
        if method in {"olora_clean", "olora_orig"}:
            return sum(t.numel() * 4 for t in self.olora_hist_A)
        if method == "ewclora_clean" and self.ewc_fisher_W is not None:
            return self.ewc_fisher_W.numel() * self.ewc_fisher_W.element_size()
        if method == "slao" and self.slao_B_merge is not None:
            return (self.r * self.d_in + self.d_out * self.r) * 4 * 2  # merged + last-FT pair
        return 0

    @torch.no_grad()
    def init_for_task(
        self,
        method: str,
        task_idx: int,
        seed: int,
        rrs_V_tilde: Optional[torch.Tensor] = None,
        inflora_A_init: Optional[torch.Tensor] = None,
    ) -> None:
        dev = self.base_layer.weight.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.clear_step_cache()

        self.use_codyra_gate = method == "codyra"
        self.codyra_w.data.fill_(1.0)
        self.codyra_w.requires_grad_(self.use_codyra_gate)

        if method == "slao" and task_idx >= 1 and self.slao_A_last_ft is not None and self.slao_B_last_ft is not None:
            # Exact SLAO Algorithm 1 (arxiv_main.tex:L308-310):
            # Restore base_layer to initial W_0 during training, warm-start from QR(A_{ft, t-1}^T) & B_{ft, t-1}!
            if self.init_W0_cpu is not None:
                self.base_layer.weight.data.copy_(self.init_W0_cpu.to(device=dev, dtype=self.base_layer.weight.dtype))
            Q_i, R_i = torch.linalg.qr(self.slao_A_last_ft.to(dev).T, mode="reduced")
            diag_r = torch.diagonal(R_i)
            signs = torch.where(diag_r >= 0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
            Q_i = Q_i * signs.unsqueeze(0)
            self.lora_A.data.copy_(Q_i.T.contiguous())
            self.lora_B.data.copy_(self.slao_B_last_ft.to(dev))
            self.lora_A.requires_grad_(True)
            self.lora_B.requires_grad_(True)
            self.use_forward_whiten = False
            self.active_lora = True
            return

        self.lora_B.data.zero_()
        self.lora_B.requires_grad_(True)

        if method in {"inflora_clean", "inflora_orig"}:
            assert inflora_A_init is not None, "InfLoRA requires projected input basis A_init"
            self.lora_A.data.copy_(inflora_A_init.to(device=dev, dtype=torch.float32))
            self.lora_A.requires_grad_(False)
            self.use_forward_whiten = False
        elif method == "vr_sketch_mlora_qr":
            if rrs_V_tilde is not None:
                Z_row = self.stream_sketch.right_whiten(rrs_V_tilde.T.to(device=dev, dtype=torch.float32))
                Q_cols, _ = torch.linalg.qr(Z_row.T, mode="reduced")
                self.lora_A.data.copy_(Q_cols.T.contiguous())
            else:
                rand_mat = torch.randn((self.d_in, self.r), generator=gen, dtype=torch.float32).to(dev)
                Q_cols, _ = torch.linalg.qr(rand_mat, mode="reduced")
                self.lora_A.data.copy_(Q_cols.T.contiguous())
            self.lora_A.requires_grad_(False)
            self.use_forward_whiten = False
        elif method == "vr_whiten_kaiming_adamw":
            rand_a = torch.empty((self.r, self.d_in), dtype=torch.float32, device="cpu")
            try:
                nn.init.kaiming_uniform_(rand_a, a=math.sqrt(5), generator=gen)
            except TypeError:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    nn.init.kaiming_uniform_(rand_a, a=math.sqrt(5))
            self.lora_A.data.copy_(rand_a.to(dev).contiguous())
            self.lora_A.requires_grad_(True)
            self.use_forward_whiten = True
        else:
            rand_mat = torch.randn((self.d_in, self.r), generator=gen, dtype=torch.float32).to(dev)
            Q_cols, _ = torch.linalg.qr(rand_mat, mode="reduced")
            self.lora_A.data.copy_(Q_cols.T.contiguous())
            self.lora_A.requires_grad_(True)
            self.use_forward_whiten = method in WHITENED_METHODS

        self.active_lora = True

    def clear_step_cache(self) -> None:
        self._step_A_eff_graph = None
        self._step_A_eff_leaf = None

    def begin_step_cache(self) -> None:
        self._step_A_eff_graph = None
        self._step_A_eff_leaf = None
        if (
            self.active_lora
            and self.lora_A.requires_grad
            and self.use_forward_whiten
            and self.stream_sketch.has_whitener
        ):
            a_graph = self.effective_A()
            if a_graph.requires_grad:
                self._step_A_eff_graph = a_graph
                self._step_A_eff_leaf = a_graph.detach().requires_grad_(True)

    def effective_A(self) -> torch.Tensor:
        A = self.lora_A
        if self.use_forward_whiten and self.stream_sketch.has_whitener:
            A = self.stream_sketch.right_whiten(A)
        if self.use_codyra_gate:
            A = self.codyra_w.unsqueeze(-1) * A
        return A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.base_layer.weight, self.base_layer.bias)
        if not self.active_lora:
            return base_out
        A_eff = self._step_A_eff_leaf if self._step_A_eff_leaf is not None else self.effective_A()
        lora_hidden = F.linear(x, A_eff.to(x.dtype))
        lora_out = F.linear(lora_hidden, self.lora_B.to(x.dtype))
        return base_out + self.scaling * lora_out

    def compute_olora_loss(self, lamda_1: float, lamda_2: float = 0.0) -> torch.Tensor:
        """Exact O-LoRA `uie_trainer_lora.py:L91-110` L1 row-orthogonality + optional L2 norm."""
        loss = torch.zeros((), device=self.lora_A.device, dtype=torch.float32)
        if self.olora_hist_A and lamda_1 > 0.0:
            A_cat = torch.cat([h.to(self.lora_A.device) for h in self.olora_hist_A], dim=0)
            loss = loss + lamda_1 * torch.abs(A_cat @ self.lora_A.T).sum()
        if lamda_2 > 0.0:
            loss = loss + lamda_2 * (torch.norm(self.lora_A, p=2) + torch.norm(self.lora_B, p=2))
        return loss

    @torch.no_grad()
    def add_ewc_closed_form_grads(self, ewc_lambda: float) -> float:
        """
        Exact Proposition 3 (`2026_ewclora` `iclr2026_conference.tex:L1079-1083`) coupled EWC gradient
        computed layer-by-layer in O(1) temporary workspace without 26.8 GB autograd graph!
            R(B, A) = (lambda / 2) * || sqrt(F_W) otimes (s B A) ||_F^2
            grad_B R = lambda * s * (F_W otimes (s B A)) @ A^T
            grad_A R = lambda * s * B^T @ (F_W otimes (s B A))
        """
        if self.ewc_fisher_W is None or ewc_lambda <= 0.0:
            return 0.0
        dev = self.lora_A.device
        F_dev = self.ewc_fisher_W.to(device=dev, dtype=torch.float32)
        delta_W = self.scaling * (self.lora_B.data @ self.lora_A.data)
        weighted = F_dev * delta_W
        reg_val = 0.5 * ewc_lambda * float((weighted * delta_W).sum().item())

        grad_B_reg = (ewc_lambda * self.scaling) * (weighted @ self.lora_A.data.T)
        grad_A_reg = (ewc_lambda * self.scaling) * (self.lora_B.data.T @ weighted)
        if self.lora_B.grad is None:
            self.lora_B.grad = grad_B_reg
        else:
            self.lora_B.grad.add_(grad_B_reg)
        if self.lora_A.grad is None:
            self.lora_A.grad = grad_A_reg
        else:
            self.lora_A.grad.add_(grad_A_reg)
        return reg_val

    @torch.no_grad()
    def merge_and_collect_stats(
        self,
        method: str = "vr_whiten_adamw",
        task_idx: int = 0,
        target_fro_norm: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        Merges current task's adapter into `base_layer.weight` (100% static zero-overhead inference)
        and returns exact O(r^2 (d_out + d_in)) singular spectrum & effective rank telemetry.
        """
        self.clear_step_cache()
        if not self.active_lora:
            return {
                "fro": 0.0,
                "spec": 0.0,
                "erank_renyi2": 0.0,
                "erank_shannon": 0.0,
                "stable_rank": 0.0,
                "norm_svals": [0.0] * self.r,
            }

        if method in {"olora_clean", "olora_orig"}:
            self.olora_hist_A.append(self.lora_A.data.detach().cpu().clone())

        if method == "slao":
            # Exact SLAO Algorithm 1 (`arxiv_main.tex:L312-314`):
            # Keep last-FT (B_ft, A_ft), update B_merge = B_merge + (1/sqrt(t+1))*(B_ft - B_merge), A_merge = A_ft,
            # and measure single-task step increment W_t - W_{t-1} for fair ||dW_t||_F comparison!
            B_ft = torch.nan_to_num(self.lora_B.data, nan=0.0, posinf=1e4, neginf=-1e4)
            A_ft = torch.nan_to_num(self.lora_A.data, nan=0.0, posinf=1e4, neginf=-1e4)
            prev_Bm = self.slao_B_merge.to(B_ft.device) if self.slao_B_merge is not None else None
            prev_Am = self.slao_A_merge.to(A_ft.device) if self.slao_A_merge is not None else None

            self.slao_B_last_ft = B_ft.detach().cpu().clone()
            self.slao_A_last_ft = A_ft.detach().cpu().clone()
            if task_idx == 0 or prev_Bm is None or prev_Am is None:
                self.slao_B_merge = B_ft.detach().cpu().clone()
                self.slao_A_merge = A_ft.detach().cpu().clone()
                B_stat = B_ft
                A_stat = A_ft
            else:
                lam = 1.0 / math.sqrt(float(task_idx + 1))
                self.slao_B_merge = (prev_Bm + lam * (B_ft - prev_Bm)).detach().cpu().clone()
                self.slao_A_merge = A_ft.detach().cpu().clone()
                # Rank-2r exact representation of W_t - W_{t-1} = s * (B_m^t A_m^t - B_m^{t-1} A_m^{t-1})
                B_stat = torch.cat([self.slao_B_merge.to(B_ft.device), -prev_Bm], dim=1)
                A_stat = torch.cat([self.slao_A_merge.to(A_ft.device), prev_Am], dim=0)

            B_mat = self.slao_B_merge.to(B_ft.device)
            A_deploy = self.slao_A_merge.to(A_ft.device)
            assert self.init_W0_cpu is not None
            base_ref = self.init_W0_cpu.to(device=B_ft.device, dtype=torch.float32)
        else:
            A_deploy = torch.nan_to_num(self.effective_A(), nan=0.0, posinf=1e4, neginf=-1e4)
            B_mat = torch.nan_to_num(self.lora_B.data, nan=0.0, posinf=1e4, neginf=-1e4)
            B_stat, A_stat = B_mat, A_deploy
            base_ref = self.base_layer.weight.data.float()

        # Exact thin QR-SVD in O(r^2 * (d_out + d_in))
        _, R_B = torch.linalg.qr(B_stat, mode="reduced")
        _, R_A = torch.linalg.qr(A_stat.T, mode="reduced")
        core = torch.nan_to_num(self.scaling * (R_B @ R_A.T), nan=0.0, posinf=1e4, neginf=-1e4)
        svals = torch.linalg.svdvals(core.double().cpu()).float()

        s2 = svals * svals
        sum_s2 = float(s2.sum().item())
        fro = math.sqrt(max(sum_s2, 0.0))

        # Explicit Norm-Matched Counterfactual (`B4_sens_norm_8b`)
        scale_mult = 1.0
        if target_fro_norm is not None and fro > 1e-12:
            scale_mult = float(target_fro_norm) / fro
            svals = svals * scale_mult
            s2 = svals * svals
            sum_s2 = float(s2.sum().item())
            fro = math.sqrt(max(sum_s2, 0.0))

        spec = float(svals[0].item()) if svals.numel() > 0 else 0.0
        if sum_s2 > 1e-24:
            sum_s4 = float((s2 * s2).sum().item())
            erank_renyi2 = (sum_s2 * sum_s2) / max(sum_s4, 1e-30)
            stable_rank = sum_s2 / max(spec * spec, 1e-30)
            p = svals / (svals.sum() + 1e-30)
            ent = -float((p * torch.log(torch.clamp(p, min=1e-30))).sum().item())
            erank_shannon = math.exp(ent)
            norm_svals = (svals / fro).tolist()
        else:
            erank_renyi2 = 0.0
            stable_rank = 0.0
            erank_shannon = 0.0
            norm_svals = [0.0] * self.r

        if len(norm_svals) < self.r:
            norm_svals = norm_svals + [0.0] * (self.r - len(norm_svals))
        else:
            norm_svals = norm_svals[: self.r]

        delta_W = (self.scaling * scale_mult) * (B_mat @ A_deploy)
        merged = base_ref + delta_W
        self.base_layer.weight.data.copy_(merged.to(self.base_layer.weight.dtype))

        self.lora_B.data.zero_()
        self.active_lora = False
        return {
            "fro": fro,
            "spec": spec,
            "erank_renyi2": erank_renyi2,
            "erank_shannon": erank_shannon,
            "stable_rank": stable_rank,
            "norm_svals": norm_svals,
        }


def begin_adapters_step_cache(adapters: List[ContinualLoRALinear]) -> None:
    for ad in adapters:
        ad.begin_step_cache()


def finalize_adapters_step_cache(adapters: List[ContinualLoRALinear]) -> None:
    graphs: List[torch.Tensor] = []
    grads: List[torch.Tensor] = []
    for ad in adapters:
        g_node = ad._step_A_eff_graph
        leaf = ad._step_A_eff_leaf
        ad._step_A_eff_graph = None
        ad._step_A_eff_leaf = None
        if g_node is not None and leaf is not None and leaf.grad is not None:
            graphs.append(g_node)
            grads.append(leaf.grad)
    if graphs:
        torch.autograd.backward(graphs, grads)


def clear_adapters_step_cache(adapters: List[ContinualLoRALinear]) -> None:
    for ad in adapters:
        ad.clear_step_cache()


def wrap_causal_lm_for_cl(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    sketch_k: int = 64,
    beta0: float = 0.05,
    clip_mult: float = 3.0,
    sketch_mode: str = "vr_fd",
    total_tasks_hint: int = 15,
    perm_seed_base: int = 2026,
) -> Tuple[List[ContinualLoRALinear], Dict[Tuple[int, str], StreamSubspaceSketch], Dict[str, torch.Tensor]]:
    """
    Wraps all 7 linear projections (`q,k,v,o,gate,up,down`) across all Transformer blocks in
    `LlamaForCausalLM` or `Qwen2ForCausalLM` with `ContinualLoRALinear`.
    """
    model.requires_grad_(False)
    adapters: List[ContinualLoRALinear] = []
    sketches: Dict[Tuple[int, str], StreamSubspaceSketch] = {}
    init_weights_cpu: Dict[str, torch.Tensor] = {}

    layers = model.model.layers
    for layer_idx, block in enumerate(layers):
        q_in = block.self_attn.q_proj.in_features
        o_in = block.self_attn.o_proj.in_features
        m_in = block.mlp.gate_proj.in_features
        d_in = block.mlp.down_proj.in_features

        for s_name, dim_in in (("attn_in", q_in), ("o_in", o_in), ("mlp_in", m_in), ("down_in", d_in)):
            eff_mode = resolve_stream_sketch_mode(sketch_mode, s_name)
            p_seed = int(perm_seed_base) + layer_idx * 31 + STREAM_ID_OFFSET[s_name]
            sketches[(layer_idx, s_name)] = StreamSubspaceSketch(
                d_in=dim_in,
                k=sketch_k,
                beta0=beta0,
                clip_mult=clip_mult,
                mode=eff_mode,
                total_tasks_hint=total_tasks_hint,
                perm_seed=p_seed,
            )

        for proj_name, (submod_name, stream_name) in TARGET_STREAM_MAP.items():
            parent = getattr(block, submod_name)
            orig_linear: nn.Linear = getattr(parent, proj_name)
            key = f"layers.{layer_idx}.{submod_name}.{proj_name}"
            w_cpu = orig_linear.weight.data.detach().cpu().clone()
            init_weights_cpu[key] = w_cpu

            wrapped = ContinualLoRALinear(
                base_layer=orig_linear,
                stream_sketch=sketches[(layer_idx, stream_name)],
                r=r,
                alpha=alpha,
                layer_idx=layer_idx,
                proj_name=proj_name,
                adapter_key=key,
            )
            wrapped.init_W0_cpu = w_cpu
            setattr(parent, proj_name, wrapped)
            adapters.append(wrapped)

    return adapters, sketches, init_weights_cpu


@torch.no_grad()
def reset_continual_model(
    adapters: List[ContinualLoRALinear],
    sketches: Dict[Tuple[int, str], StreamSubspaceSketch],
    init_weights_cpu: Dict[str, torch.Tensor],
    sketch_mode: str = "vr_fd",
    sketch_k: Optional[int] = None,
    beta0: Optional[float] = None,
    clip_mult: Optional[float] = None,
) -> None:
    for ad in adapters:
        ad.clear_step_cache()
        w_init = init_weights_cpu.get(ad.adapter_key)
        if w_init is not None:
            ad.base_layer.weight.data.copy_(w_init.to(device=ad.base_layer.weight.device, dtype=ad.base_layer.weight.dtype))
        ad.active_lora = False
        ad.use_forward_whiten = False
        ad.use_codyra_gate = False
        ad.lora_B.data.zero_()
        ad.lora_A.data.zero_()
        ad.codyra_w.data.fill_(1.0)
        ad.codyra_w.requires_grad_(False)
        ad.olora_hist_A = []
        ad.ewc_fisher_W = None
        ad.slao_B_merge = None
        ad.slao_A_merge = None
        ad.slao_B_last_ft = None
        ad.slao_A_last_ft = None

    for (_layer_idx, s_name), sk in sketches.items():
        sk.mode = resolve_stream_sketch_mode(sketch_mode, s_name)
        if sketch_k is not None:
            sk.k = sketch_k
        if beta0 is not None:
            sk.beta0 = beta0
        if clip_mult is not None:
            sk.clip_mult = clip_mult
        sk.reset_state()

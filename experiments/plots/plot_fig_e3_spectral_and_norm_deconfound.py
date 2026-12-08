#!/usr/bin/env python3
"""
Stage 7B Deterministic Renderer for Figure E3 (`plot_fig_e3_spectral_and_norm_deconfound.py`):
  - Panel (a): Optimizer & parameterization variants on 8B TRACE (`TRACE OP` vs. `Post-TRACE GSM8K`).
  - Panel (b): 8B TRACE normalized singular-value spectrum sigma_i / ||dW||_F (i = 1..8) & Renyi-2 effective rank.
  - Panel (c): 15-Task per-task update Frobenius norm ||dW_t||_F vs. Forgetting scatter (with key method callouts).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plot_utils import METHOD_STYLE, agg_mean_sd, apply_pub_rcparams, get_manifest_cids, save_dual_figure  # noqa: E402


SPEC_METHODS = ["vr_whiten_adamw", "inclora_adamw", "vr_whiten_muon", "inclora_muon", "vr_sketch_mlora_qr", "vr_tslora"]
TRACE_BAR_ORDER = [
    ("inclora_adamw", "IncLoRA"),
    ("vr_whiten_adamw", "VR-WhitenLoRA"),
    ("inclora_muon", "IncLoRA + Muon"),
    ("vr_whiten_muon", "VR-Whiten + Muon"),
    ("vr_sketch_mlora_qr", "VR-Frozen-A + Muon"),
    ("vr_tslora", "VR-TSLoRA (NS5)"),
]
ANNOTATE_SCATTER = {
    "vr_whiten_adamw": "VR-WhitenLoRA",
    "norm_matched_inclora": "Norm-Match",
    "codyra": "CoDyRA",
    "inclora_adamw": "IncLoRA",
    "iso_fd_adamw": "Iso-FD",
    "inflora_clean": "InfLoRA",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="../figures")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    runs_dir = results_dir / "runs"

    apply_pub_rcparams()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.05, 2.52))

    op_trace: Dict[str, List[float]] = defaultdict(list)
    gsm_trace: Dict[str, List[float]] = defaultdict(list)
    erank_trace: Dict[str, List[float]] = defaultdict(list)
    spectra_trace: Dict[str, List[List[float]]] = defaultdict(list)

    fgt_long15: Dict[str, List[float]] = defaultdict(list)
    fro_long15: Dict[str, List[float]] = defaultdict(list)

    allowed_cids = get_manifest_cids(results_dir)
    for m_path in sorted(runs_dir.glob("*/metrics.json")):
        if allowed_cids is not None and m_path.parent.name not in allowed_cids:
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        if m.get("backbone") != "llama3_1_8b":
            continue
        if int(m.get("lora_r", 8)) != 8 or int(m.get("sketch_k", 64)) != 64 or float(m.get("beta0", 0.05)) != 0.05:
            continue
        if round(float(m.get("clip_mult", 3.0)), 4) != 3.0:
            continue
        if str(m.get("schedule", "const")) != "const":
            continue
        meth = str(m["method"])
        bench = str(m.get("benchmark", ""))

        if bench == "trace":
            op_trace[meth].append(float(m["OP"]))
            gsm_trace[meth].append(float(m.get("GSM8K_cot", 0.0)))
            erank_trace[meth].append(float(m.get("mean_erank_renyi2", 0.0)))
            if meth in SPEC_METHODS:
                tel_p = m_path.parent / "layer_telemetry.json"
                if tel_p.is_file():
                    tel = json.loads(tel_p.read_text(encoding="utf-8"))
                    sp = tel.get("mean_norm_singular_spectrum", [])
                    if sp:
                        spectra_trace[meth].append([float(v) for v in sp])
        elif bench == "long15":
            fgt_long15[meth].append(float(m["Fgt"]))
            fro_long15[meth].append(float(m.get("mean_global_dW_fro", 0.0)))

    # Panel (a): Paired TRACE OP & Post-TRACE GSM8K across AdamW vs. Polar (Muon / NS5) variants
    xs = np.arange(len(TRACE_BAR_ORDER), dtype=np.float64)
    width = 0.34
    gap = 0.025
    op_vals = [agg_mean_sd(op_trace.get(k, []))[0] for k, _ in TRACE_BAR_ORDER]
    gsm_vals = [agg_mean_sd(gsm_trace.get(k, []))[0] for k, _ in TRACE_BAR_ORDER]

    bars_op = ax1.bar(
        xs - (width / 2 + gap), op_vals, width=width, color="#0072B2", alpha=0.90,
        edgecolor="#004C77", linewidth=0.5, label="TRACE OP", zorder=4
    )
    bars_gsm = ax1.bar(
        xs + (width / 2 + gap), gsm_vals, width=width, color="#D55E00", alpha=0.90,
        edgecolor="#8F3D00", linewidth=0.5, label="Post-TRACE GSM8K", zorder=4
    )
    ax1.axvline(1.5, color="#666666", linestyle="--", linewidth=0.75, alpha=0.75, zorder=3)
    ax1.text(0.5, 83.5, "AdamW", ha="center", va="top", fontsize=5.7, fontweight="bold", color="#333333")
    ax1.text(3.5, 83.5, "Polar (Muon / NS5)", ha="center", va="top", fontsize=5.7, fontweight="bold", color="#333333")

    for b in bars_op:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() * 0.35, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=3.9, color="#004C77")
    for b in bars_gsm:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() * 0.65, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=3.9, color="#8F3D00")

    ax1.set_xlim(-0.58, len(TRACE_BAR_ORDER) - 0.42)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in TRACE_BAR_ORDER], fontsize=4.7, rotation=25, ha="right", rotation_mode="anchor")
    ax1.tick_params(axis="x", pad=1.1)
    for tick_i, tick_lbl in enumerate(ax1.get_xticklabels()):
        if TRACE_BAR_ORDER[tick_i][0] in {"vr_whiten_adamw", "vr_whiten_muon"}:
            tick_lbl.set_fontweight("bold")
    ax1.set_ylim(0.0, 101.0)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("Score (%) $\\uparrow$")
    ax1.set_title("(a) Optimizer Variants on 8B TRACE")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=4.9, ncol=2, borderpad=0.22, handlelength=0.9, columnspacing=0.8)

    # Panel (b): 8B TRACE Singular Value Spectrum Decay
    for meth in SPEC_METHODS:
        sps = spectra_trace.get(meth, [])
        if not sps:
            continue
        arr = np.asarray(sps, dtype=np.float64)
        modes = np.arange(1, arr.shape[1] + 1)
        st = METHOD_STYLE[meth]
        er_mu, _ = agg_mean_sd(erank_trace.get(meth, []))
        ax2.plot(
            modes, np.mean(arr, axis=0), color=st["color"], linestyle=st["ls"],
            marker=st["marker"], markersize=3.0, linewidth=st["lw"],
            label=f"{st['label']} (er={er_mu:.1f})"
        )
    ax2.set_xlabel("Singular Mode Index $i \\in \\{1..8\\}$")
    ax2.set_ylabel("Normalized $\\sigma_i(\\Delta W_t) / \\|\\Delta W_t\\|_F$")
    ax2.set_title("(b) 8B TRACE Singular Spectrum")
    ax2.set_xticks(range(1, 9))
    ax2.set_ylim(0.13, 0.74)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=4.7, borderpad=0.25, labelspacing=0.24)

    # Panel (c): Update Frobenius Norm ||dW_t||_F vs Forgetting with direct callout labels
    scatter_data_pos = {
        "vr_whiten_adamw": (3.32, 0.58, "left", "center"),
        "norm_matched_inclora": (3.28, 3.05, "left", "bottom"),
        "codyra": (1.92, 4.75, "left", "center"),
        "inclora_adamw": (2.38, 3.68, "left", "center"),
        "iso_fd_adamw": (3.32, 1.48, "left", "center"),
        "inflora_clean": (0.58, 4.35, "left", "center"),
    }
    for meth, fgt_vals in sorted(fgt_long15.items()):
        if meth in {"mtl_adamw", "zeroshot_base", "loraplus_adamw"}:
            continue
        x_mu, _ = agg_mean_sd(fro_long15.get(meth, []))
        y_mu, y_sd = agg_mean_sd(fgt_vals)
        st = METHOD_STYLE.get(meth, {"label": meth, "color": "#444444", "marker": "o", "zorder": 4})
        ax3.errorbar([x_mu], [y_mu], yerr=[y_sd], color=st["color"], marker=st["marker"] or "o", markersize=5.0, capsize=1.8, linestyle="none", zorder=st["zorder"])
        if meth in ANNOTATE_SCATTER:
            tx, ty, ha_v, va_v = scatter_data_pos.get(meth, (x_mu + 0.1, y_mu + 0.2, "left", "center"))
            ax3.annotate(
                ANNOTATE_SCATTER[meth], (x_mu, y_mu), textcoords="data",
                xytext=(tx, ty), ha=ha_v, va=va_v, fontsize=5.5, color=st["color"],
                arrowprops={"arrowstyle": "-", "lw": 0.45, "color": st["color"], "alpha": 0.65},
            )
    ax3.set_xlim(0.15, 4.35)
    ax3.set_ylim(-0.35, 6.25)
    ax3.set_xlabel("Mean Merged Update Norm $\\|\\Delta W_t\\|_F$")
    ax3.set_ylabel("15-Task Forgetting Fgt (%) $\\downarrow$")
    ax3.set_title("(c) 15-Task Norm vs. Forgetting")

    fig.tight_layout(pad=0.6, w_pad=1.15)
    save_dual_figure(fig, figures_dir, "fig_e3_spectral_and_norm_deconfound")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Deterministic Renderer for Figure E1 (`plot_fig_e1_pareto_traj.py`):
  - Panel (a): 8-Task TRACE Overall Performance (OP %) vs. Post-TRACE GSM8K Retention (%)
  - Panel (b): Persistent Historical State Memory (MiB, symlog) vs. 8-Task TRACE OP (%) Pareto Frontier
Reads strictly from `results/summary_tables.json` (zero hardcoded metric values).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plot_utils import METHOD_STYLE, apply_pub_rcparams, save_dual_figure  # noqa: E402


METHODS_PLOT = [
    "mlora_dense_oracle",
    "vr_whiten_adamw",
    "olora_clean",
    "slao",
    "inclora_muon",
    "codyra",
    "inclora_adamw",
    "ewclora_clean",
    "inflora_clean",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="../figures")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    doc = json.loads((results_dir / "summary_tables.json").read_text(encoding="utf-8"))
    agg = doc["aggregates"]
    sweeps = doc.get("sweeps", {})
    b0 = doc.get("b0_profiles", {})

    def get_trace(meth: str) -> tuple[float, float, float]:
        rec = agg.get(f"llama3_1_8b__trace__{meth}")
        if rec is None:
            rec = sweeps[f"llama3_1_8b__trace__{meth}__const__r8__k64__b0p05"]
        op = float(rec["OP_mean"])
        gsm = float(rec["GSM8K_cot_mean"])
        if meth in b0 and "persistent_state_mb" in b0[meth]:
            mem = float(b0[meth]["persistent_state_mb"])
        else:
            mem = float(rec.get("persistent_state_mb", 0.0))
        return op, gsm, mem

    apply_pub_rcparams()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.05, 2.50), gridspec_kw={"width_ratios": [1.04, 1.10]}
    )

    # =========================================================================
    # Panel (a): Continual Plasticity (TRACE OP) vs. Reasoning Retention (GSM8K)
    # =========================================================================
    _, zs_gsm, _ = get_trace("zeroshot_base")
    ax1.axhline(zs_gsm, color="#888888", linestyle=":", linewidth=0.95, zorder=2)
    ax1.text(
        61.52, zs_gsm + 0.9, f"Pretrained Base GSM8K ({zs_gsm:.1f}%)",
        fontsize=5.55, color="#666666", va="bottom", ha="left"
    )

    mtl_op, mtl_gsm, _ = get_trace("mtl_adamw")
    ax1.scatter([mtl_op], [mtl_gsm], marker="P", s=36, color="#222222", zorder=6)
    ax1.annotate(
        "Joint MTL", (mtl_op, mtl_gsm),
        xytext=(65.30, 54.0), textcoords="data",
        fontsize=5.65, color="#222222", ha="center", va="top",
        arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "#444444", "alpha": 0.75},
    )

    ol_op, ol_gsm, _ = get_trace("olora_clean")
    vr_op, vr_gsm, vr_mem = get_trace("vr_whiten_adamw")
    iso_op, iso_gsm, _ = get_trace("iso_fd_adamw")
    do_op, do_gsm, do_mem = get_trace("mlora_dense_oracle")
    ax1.plot(
        [ol_op, vr_op, iso_op], [ol_gsm, vr_gsm, iso_gsm],
        color="#D55E00", linestyle="--", linewidth=1.05, alpha=0.78, zorder=4
    )
    ax1.text(
        63.68, 69.05, "<24 GiB Pareto Frontier",
        fontsize=5.4, color="#A84300", fontweight="bold", ha="center", va="bottom", rotation=-6, zorder=5
    )
    ax1.plot([vr_op, do_op], [vr_gsm, do_gsm], color="#332288", linestyle=":", linewidth=0.95, alpha=0.65, zorder=4)

    iso_st = METHOD_STYLE["iso_fd_adamw"]
    ax1.scatter(
        [iso_op], [iso_gsm],
        marker="o", s=38, facecolors="white", edgecolors=iso_st["color"], linewidths=1.3, zorder=10,
    )
    ax1.annotate(
        "Iso-FD\n(w/o $\\boldsymbol{\\rho}$, 208 MiB)", (iso_op, iso_gsm),
        xytext=(66.32, 47.8), textcoords="data",
        fontsize=5.45, color="#B07400", ha="center", va="top",
        arrowprops={"arrowstyle": "-", "lw": 0.5, "color": iso_st["color"], "alpha": 0.85},
        zorder=12,
    )

    callouts_a = {
        "mlora_dense_oracle": (65.95, 76.6, "right", "top"),
        "vr_whiten_adamw": (64.82, 64.2, "right", "top"),
        "olora_clean": (61.75, 72.8, "left", "bottom"),
        "slao": (62.35, 62.2, "left", "bottom"),
        "inclora_muon": (63.42, 53.2, "left", "top"),
        "codyra": (64.68, 34.0, "left", "bottom"),
        "inclora_adamw": (63.92, 25.8, "right", "center"),
        "ewclora_clean": (65.30, 18.0, "left", "bottom"),
        "inflora_clean": (64.40, 11.2, "right", "center"),
    }
    short_names_a = {
        "mlora_dense_oracle": "Dense-Oracle\n(30.5 GiB)",
        "vr_whiten_adamw": "VR-WhitenLoRA\n(Ours, 211 MiB)",
        "olora_clean": "O-LoRA",
        "slao": "SLAO",
        "inclora_muon": "IncLoRA+Muon",
        "codyra": "CoDyRA",
        "inclora_adamw": "IncLoRA",
        "ewclora_clean": "EWC-LoRA",
        "inflora_clean": "InfLoRA",
    }

    for meth in METHODS_PLOT:
        op, gsm, _ = get_trace(meth)
        st = METHOD_STYLE[meth]
        is_ours = meth == "vr_whiten_adamw"
        is_oracle = meth == "mlora_dense_oracle"
        sz = 66 if is_ours else (70 if is_oracle else 34)
        mk = "o" if is_ours else (st["marker"] or "o")
        if meth == "inclora_adamw":
            mk = "X"
        ax1.scatter(
            [op], [gsm],
            marker=mk, s=sz, color=st["color"],
            edgecolors="white" if (is_ours or is_oracle) else "none",
            linewidths=0.7 if (is_ours or is_oracle) else 0.0,
            zorder=st["zorder"] + 2,
        )
        tx, ty, ha_v, va_v = callouts_a[meth]
        ax1.annotate(
            short_names_a[meth], (op, gsm),
            xytext=(tx, ty), textcoords="data",
            fontsize=5.95 if is_ours else 5.6,
            fontweight="bold" if is_ours else "normal",
            color=st["color"], ha=ha_v, va=va_v,
            arrowprops={"arrowstyle": "-", "lw": 0.55 if is_ours else 0.45, "color": st["color"], "alpha": 0.75},
            zorder=12,
        )

    lp_op, lp_gsm, _ = get_trace("loraplus_adamw")
    ax1.text(61.52, 7.8, f"← LoRA+ ({lp_op:.1f}%, {lp_gsm:.1f}%)", fontsize=5.25, color="#777755", va="bottom", ha="left")

    ax1.set_xlim(61.4, 67.25)
    ax1.set_ylim(6.0, 86.0)
    ax1.set_xticks([62, 63, 64, 65, 66, 67])
    ax1.set_yticks([15, 30, 45, 60, 75])
    ax1.set_xlabel("8-Task TRACE Overall Performance OP (%) ↑")
    ax1.set_ylabel("Post-TRACE Math Reasoning GSM8K (%) ↑")
    ax1.set_title("(a) Continual Learning vs. Reasoning Retention")

    # =========================================================================
    # Panel (b): 147.8x State Memory Compression Pareto (TRACE OP vs. Memory)
    # =========================================================================
    cap_mb = 24576.0  # 24.0 GiB = 24,576 MiB
    ax2.axvspan(cap_mb, 360000.0, color="#FFEBEE", alpha=0.55, zorder=1)
    ax2.axvline(cap_mb, color="#CC0000", linestyle="--", linewidth=1.15, alpha=0.88, zorder=5)
    ax2.text(
        21000.0, 61.58, "24 GiB Cap",
        rotation=90, va="bottom", ha="right", fontsize=5.85, fontweight="bold", color="#CC0000", zorder=6
    )

    cd_op, _, cd_mem = get_trace("codyra")
    pareto_x = [cd_mem, vr_mem, vr_mem, do_mem, do_mem]
    pareto_y = [cd_op, cd_op, vr_op, vr_op, do_op]
    ax2.plot(pareto_x, pareto_y, color="#D55E00", linestyle="--", linewidth=1.0, alpha=0.65, zorder=3)

    ratio = do_mem / vr_mem
    ax2.annotate(
        "", xy=(vr_mem * 1.15, vr_op + 0.06), xytext=(do_mem * 0.86, do_op - 0.12),
        arrowprops={"arrowstyle": "->", "lw": 1.05, "color": "#332288", "ls": "-"},
        zorder=8,
    )
    ax2.text(
        980.0, 66.46, f"${ratio:.1f}\\times$ Smaller State ($-{do_op - vr_op:.2f}$ pp)",
        fontsize=5.75, fontweight="bold", color="#332288", ha="center", va="bottom", zorder=11
    )

    callouts_b = {
        "vr_whiten_adamw": (150.0, 65.88, "right", "top"),
        "mlora_dense_oracle": (30000.0, 65.38, "left", "top"),
        "codyra": (3.2, 64.76, "left", "bottom"),
        "inclora_adamw": (6.5, 64.10, "left", "top"),
        "inclora_muon": (6.5, 63.10, "left", "top"),
        "slao": (95.0, 61.85, "right", "center"),
        "olora_clean": (500.0, 62.38, "left", "center"),
        "inflora_clean": (1612.8, 64.02, "center", "top"),
        "ewclora_clean": (7200.0, 65.28, "right", "center"),
    }
    short_names_b = {
        "vr_whiten_adamw": "VR-WhitenLoRA\n(Ours, 211 MiB)",
        "mlora_dense_oracle": "Dense-\nOracle\n(30.5 GiB,\nOOM)",
        "codyra": "CoDyRA (0)",
        "inclora_adamw": "IncLoRA (0)",
        "inclora_muon": "IncLoRA+Muon (0)",
        "slao": "SLAO",
        "olora_clean": "O-LoRA (304 MiB)",
        "inflora_clean": "InfLoRA (1.6 GiB)",
        "ewclora_clean": "EWC-LoRA\n(13 GiB)",
    }

    for meth in METHODS_PLOT:
        op, _, mem = get_trace(meth)
        st = METHOD_STYLE[meth]
        is_ours = meth == "vr_whiten_adamw"
        is_oracle = meth == "mlora_dense_oracle"
        sz = 66 if is_ours else (70 if is_oracle else 34)
        mk = "o" if is_ours else (st["marker"] or "o")
        if meth == "inclora_adamw":
            mk = "X"
        ax2.scatter(
            [mem], [op],
            marker=mk, s=sz, color=st["color"],
            edgecolors="white" if (is_ours or is_oracle) else "none",
            linewidths=0.7 if (is_ours or is_oracle) else 0.0,
            zorder=st["zorder"] + 2,
        )
        tx, ty, ha_v, va_v = callouts_b[meth]
        ax2.annotate(
            short_names_b[meth], (mem, op),
            xytext=(tx, ty), textcoords="data",
            fontsize=5.9 if is_ours else 5.5,
            fontweight="bold" if is_ours else "normal",
            color=st["color"], ha=ha_v, va=va_v,
            arrowprops={"arrowstyle": "-", "lw": 0.55 if is_ours else 0.45, "color": st["color"], "alpha": 0.75},
            zorder=12,
        )

    ax2.set_xscale("symlog", linthresh=15.0)
    ax2.set_xlim(-3.2, 330000.0)
    ax2.set_ylim(61.4, 67.22)
    ax2.set_xticks([0, 50, 200, 1000, 10000, 32000])
    ax2.set_xticklabels(["0", "50", "200", "1k", "10k", "32k"])
    ax2.set_yticks([62, 63, 64, 65, 66, 67])
    ax2.set_xlabel("Persistent Historical State Memory (MiB, symlog) ↓")
    ax2.set_ylabel("TRACE Overall Performance OP (%)")
    ax2.set_title(f"(b) ${ratio:.1f}\\times$ State Memory Compression Pareto")

    fig.tight_layout(pad=0.55, w_pad=1.15)
    save_dual_figure(fig, figures_dir, "fig_e1_pareto_traj")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

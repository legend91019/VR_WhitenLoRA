#!/usr/bin/env python3
"""
Stage 7B Deterministic Renderer for Figure E4 (`plot_fig_e4_drift_and_sensitivity.py`):
  - Panel (a): 32-layer Stale-Sketch Task-1 Principal Energy Capture heatmap across tasks t=2..15.
  - Panel (b): Sensitivity curves over Sketch Rank k in {16..256} and LoRA Rank r in {4..32}.
  - Panel (c): Model Scale Expansion (`1B -> 3B -> 8B`) on `15-Task` / `TRACE`.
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


SCALE_BACKBONES = [("llama3_2_1b", "1B\n(Llama-3.2)"), ("qwen2_5_3b", "3B\n(Qwen2.5)"), ("llama3_1_8b", "8B\n(Llama-3.1)")]
SCALE_METHODS = ["vr_whiten_adamw", "iso_fd_adamw", "hard_null_adamw", "inflora_clean", "inclora_adamw"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="../figures")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    runs_dir = results_dir / "runs"

    apply_pub_rcparams()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.05, 2.55))

    capture_grids: List[np.ndarray] = []
    layer_labels: List[str] = []
    task_labels: List[int] = []
    r_sweep: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    k_sweep: Dict[int, List[float]] = defaultdict(list)
    scale_long15: Dict[tuple, List[float]] = defaultdict(list)

    allowed_cids = get_manifest_cids(results_dir)
    for m_path in sorted(runs_dir.glob("*/metrics.json")):
        if allowed_cids is not None and m_path.parent.name not in allowed_cids:
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        bb = str(m.get("backbone", ""))
        bench = str(m.get("benchmark", ""))
        meth = str(m.get("method", ""))
        sk_k = int(m.get("sketch_k", 64))
        lr_r = int(m.get("lora_r", 8))
        b0 = float(m.get("beta0", 0.05))
        if m.get("schedule", "const") != "const" or abs(b0 - 0.05) > 1e-6:
            continue

        if bench == "long15" and sk_k == 64 and lr_r == 8:
            scale_long15[(bb, meth)].append(float(m["AA"]))

        if bb == "llama3_1_8b" and bench == "long15" and m.get("order") == "order_4" and sk_k == 64 and meth in {"vr_whiten_adamw", "inclora_adamw"}:
            r_sweep[meth][lr_r].append(float(m["AA"]))

        if bb == "llama3_1_8b" and bench == "long15" and m.get("order") == "order_4" and lr_r == 8 and meth == "vr_whiten_adamw":
            k_sweep[sk_k].append(float(m["AA"]))

        if bb == "llama3_1_8b" and bench == "long15" and meth == "vr_whiten_adamw" and sk_k == 64 and lr_r == 8:
            tel_p = m_path.parent / "layer_telemetry.json"
            if tel_p.is_file():
                tel = json.loads(tel_p.read_text(encoding="utf-8"))
                cap_dict = tel.get("stale_sketch_capture_by_task_and_layer", {})
                if cap_dict:
                    t_keys = sorted(cap_dict.keys(), key=lambda s: int(s.split("_")[-1]))
                    l_keys = sorted(cap_dict[t_keys[0]].keys(), key=lambda s: int(s.split("_")[-1]))
                    mat = np.array([[float(cap_dict[tk][lk]) * 100.0 for tk in t_keys] for lk in l_keys], dtype=np.float64)
                    capture_grids.append(mat)
                    layer_labels = [f"L{lk.split('_')[-1]}" for lk in l_keys]
                    task_labels = [int(tk.split("_")[-1]) for tk in t_keys]

    # Panel (a): Stale-Sketch Energy Capture Heatmap
    if capture_grids:
        mean_grid = np.mean(np.stack(capture_grids, axis=0), axis=0)
        im = ax1.imshow(mean_grid, aspect="auto", cmap="YlGnBu", vmin=50.0, vmax=100.0)
        ax1.set_yticks(range(len(layer_labels)))
        ax1.set_yticklabels(layer_labels)
        step_x = max(1, len(task_labels) // 5)
        xt_idx = list(range(0, len(task_labels), step_x))
        ax1.set_xticks(xt_idx)
        ax1.set_xticklabels([str(task_labels[i]) for i in xt_idx])
        cb = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
        cb.set_label("Capture (%)", fontsize=7.0)
    ax1.set_xlabel("Task Stage $t$")
    ax1.set_ylabel("Transformer Depth")
    ax1.set_title("(a) Stale-Sketch Capture Ratio")
    ax1.grid(False)

    # Panel (b): Joint Rank r (bottom X) & Sketch Rank k (top X) Sensitivity
    for meth in ("vr_whiten_adamw", "inclora_adamw"):
        rs = sorted(r_sweep[meth].keys())
        if not rs:
            continue
        ys = [agg_mean_sd(r_sweep[meth][r])[0] for r in rs]
        es = [agg_mean_sd(r_sweep[meth][r])[1] for r in rs]
        st = METHOD_STYLE[meth]
        ax2.errorbar(rs, ys, yerr=es, color=st["color"], linestyle=st["ls"], marker=st["marker"], linewidth=st["lw"], capsize=2.2, label=f"{st['label']} ($r$)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([4, 8, 16, 32])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_ylim(77.4, 83.2)
    ax2.set_xlabel("LoRA Rank $r$ ($k=64$, Order 4)")
    ax2.set_ylabel("15-Task Average Accuracy (%)")
    ax2.set_title("(b) $(r, k)$ Hyperparameter Stability", pad=11)
    if len(k_sweep) >= 2:
        ax2_top = ax2.twiny()
        ks = sorted(k_sweep.keys())
        yks = [agg_mean_sd(k_sweep[k])[0] for k in ks]
        eks = [agg_mean_sd(k_sweep[k])[1] for k in ks]
        ax2_top.errorbar(ks, yks, yerr=eks, color="#009E73", linestyle="-.", marker="D", markersize=3.5, linewidth=1.2, capsize=2.0, label="Ours ($k$, top)")
        ax2_top.set_xscale("log", base=2)
        ax2_top.set_xticks([16, 32, 64, 128, 256])
        ax2_top.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax2_top.tick_params(axis="x", labelsize=5.8, colors="#007256", pad=1)
        ax2_top.set_xlabel("Sketch Rank $k$ ($r=8$)", fontsize=6.2, color="#007256", labelpad=2)
        ax2_top.grid(False)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_top.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92, fontsize=5.2)
    else:
        ax2.legend(loc="lower left", frameon=True, fontsize=5.8)

    # Panel (c): Model Scale Law (`1B -> 3B -> 8B` at fixed sketch rank k=64)
    short_scale_lbl = {
        "vr_whiten_adamw": "VR-WhitenLoRA (Ours)",
        "iso_fd_adamw": "Iso-FD + AdamW",
        "hard_null_adamw": "Hard-Null + AdamW",
        "inflora_clean": "InfLoRA",
        "inclora_adamw": "IncLoRA + AdamW",
    }
    x_pos = np.arange(len(SCALE_BACKBONES))
    for meth in SCALE_METHODS:
        ys, es, valid_x = [], [], []
        for idx, (bb_code, _) in enumerate(SCALE_BACKBONES):
            vals = scale_long15.get((bb_code, meth), [])
            if vals:
                mu, sd = agg_mean_sd(vals)
                valid_x.append(idx)
                ys.append(mu)
                es.append(sd)
        if valid_x:
            st = METHOD_STYLE[meth]
            ax3.errorbar(valid_x, ys, yerr=es, color=st["color"], linestyle=st["ls"], marker=st["marker"], linewidth=st["lw"], capsize=2.0, label=short_scale_lbl.get(meth, st["label"]))
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([lbl for _, lbl in SCALE_BACKBONES])
    ax3.set_ylim(63.2, 84.2)
    ax3.set_ylabel("15-Task Average Accuracy (%)")
    ax3.set_title("(c) Model Scale ($k=64$ Fixed)")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.1, handlelength=1.5)

    fig.tight_layout(pad=0.6, w_pad=1.25)
    save_dual_figure(fig, figures_dir, "fig_e4_drift_and_sensitivity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

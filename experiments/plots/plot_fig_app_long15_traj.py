#!/usr/bin/env python3
"""
Deterministic Renderer for Appendix Figure (`plot_fig_app_long15_traj.py`):
  - Cumulative 15-Task average accuracy trajectory A_t (t = 1..15) across Order 4 on Llama-3.1-8B-Instruct.
Reads strictly from `results/runs/*/metrics.json` and `task_matrix.json` (zero hardcoded numbers).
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
from plot_utils import METHOD_STYLE, apply_pub_rcparams, get_manifest_cids, save_dual_figure  # noqa: E402


TRAJ_METHODS = [
    "mlora_dense_oracle",
    "vr_whiten_adamw",
    "iso_fd_adamw",
    "hard_null_adamw",
    "codyra",
    "inflora_clean",
    "inclora_adamw",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="../figures")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    runs_dir = results_dir / "runs"

    apply_pub_rcparams()
    fig, ax1 = plt.subplots(1, 1, figsize=(5.20, 2.45))

    traj_by_method: Dict[str, List[List[float]]] = defaultdict(list)
    allowed_cids = get_manifest_cids(results_dir)
    for m_path in sorted(runs_dir.glob("*/metrics.json")):
        if allowed_cids is not None and m_path.parent.name not in allowed_cids:
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        if m.get("backbone") != "llama3_1_8b" or m.get("benchmark") != "long15":
            continue
        if int(m.get("lora_r", 8)) != 8 or float(m.get("beta0", 0.05)) != 0.05 or m.get("schedule", "const") != "const":
            continue
        meth = str(m["method"])
        sk_k = int(m.get("sketch_k", 64))
        if sk_k == 64 and meth in TRAJ_METHODS:
            tm_path = m_path.parent / "task_matrix.json"
            if tm_path.is_file():
                tm = json.loads(tm_path.read_text(encoding="utf-8"))
                R = tm["R_matrix"]
                if all(R[t][j] is not None for t in range(len(R)) for j in range(t + 1)):
                    curve = [float(np.mean([R[t][j] for j in range(t + 1)])) for t in range(len(R))]
                    traj_by_method[meth].append(curve)

    for meth in TRAJ_METHODS:
        curves = traj_by_method.get(meth, [])
        if not curves:
            continue
        arr = np.asarray(curves, dtype=np.float64)
        xs = np.arange(1, arr.shape[1] + 1)
        mean_c = np.mean(arr, axis=0)
        st = METHOD_STYLE.get(meth, {"label": meth, "color": "#333333", "ls": "-", "marker": "o", "lw": 1.3, "zorder": 4})
        ax1.plot(
            xs, mean_c, label=st["label"], color=st["color"],
            linestyle=st["ls"], marker=st["marker"], markersize=3.6,
            linewidth=st["lw"], zorder=st["zorder"]
        )
        if arr.shape[0] >= 2:
            sd_c = np.std(arr, axis=0, ddof=1)
            ax1.fill_between(xs, mean_c - sd_c, mean_c + sd_c, color=st["color"], alpha=0.12, zorder=st["zorder"] - 1)

    ax1.set_xlabel("Continual Task Stage $t$ (15-Task Stream)")
    ax1.set_ylabel("Cumulative Average Accuracy $A_t$ (%)")
    ax1.set_title("15-Task Cumulative Accuracy Trajectory (Order 4, $r=8$)")
    ax1.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax1.set_ylim(64.5, 84.5)
    ax1.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0, columnspacing=0.65, handletextpad=0.4)

    fig.tight_layout(pad=0.55)
    save_dual_figure(fig, figures_dir, "fig_app_long15_traj")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

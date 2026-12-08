#!/usr/bin/env python3
"""
Stage 7B Deterministic Renderer for Figure E5 (`plot_fig_e5_task_matrix_diff.py`):
  - 15x15 lower-triangular accuracy difference heatmaps on `Order 4`:
      Panel (a): R_{t,j}(VR-WhitenLoRA) - R_{t,j}(IncLoRA + AdamW)  (anti-forgetting gain)
      Panel (b): R_{t,j}(VR-WhitenLoRA) - R_{t,j}(InfLoRA-Clean)    (plasticity + retention gain)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plot_utils import apply_pub_rcparams, get_manifest_cids, save_dual_figure  # noqa: E402


def _load_order4_matrix(runs_dir: Path, method: str) -> Optional[Dict[str, object]]:
    allowed_cids = get_manifest_cids(runs_dir.parent)
    for m_path in sorted(runs_dir.glob("*/metrics.json")):
        if allowed_cids is not None and m_path.parent.name not in allowed_cids:
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        if (
            m.get("backbone") == "llama3_1_8b"
            and m.get("benchmark") == "long15"
            and m.get("order") == "order_4"
            and m.get("method") == method
            and int(m.get("lora_r", 8)) == 8
            and int(m.get("sketch_k", 64)) == 64
            and float(m.get("beta0", 0.05)) == 0.05
        ):
            tm_p = m_path.parent / "task_matrix.json"
            if tm_p.is_file():
                return json.loads(tm_p.read_text(encoding="utf-8"))
    return None


def _to_lower_tri(R_list: list) -> np.ndarray:
    T = len(R_list)
    arr = np.full((T, T), np.nan, dtype=np.float64)
    for t in range(T):
        for j in range(t + 1):
            if R_list[t][j] is not None:
                arr[t, j] = float(R_list[t][j])
    return arr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="../figures")
    args = ap.parse_args()

    runs_dir = Path(args.results_dir).resolve() / "runs"
    figures_dir = Path(args.figures_dir).resolve()

    apply_pub_rcparams()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.00, 3.00))

    ours_tm = _load_order4_matrix(runs_dir, "vr_whiten_adamw")
    inc_tm = _load_order4_matrix(runs_dir, "inclora_adamw")
    inf_tm = _load_order4_matrix(runs_dir, "inflora_clean")

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#F4F4F4")

    for ax, ref_tm, title in [
        (ax1, inc_tm, "(a) $\\Delta R_{t,j}$: VR-WhitenLoRA $-$ IncLoRA"),
        (ax2, inf_tm, "(b) $\\Delta R_{t,j}$: VR-WhitenLoRA $-$ InfLoRA"),
    ]:
        if ours_tm is not None and ref_tm is not None:
            t_names = [str(x)[:7] for x in ours_tm["tasks"]]  # type: ignore[index]
            diff = _to_lower_tri(ours_tm["R_matrix"]) - _to_lower_tri(ref_tm["R_matrix"])  # type: ignore[arg-type]
            vmax = max(5.0, float(np.nanmax(np.abs(diff))))
            im = ax.imshow(diff, cmap=cmap, vmin=-vmax, vmax=vmax)
            ax.set_xticks(range(len(t_names)))
            ax.set_xticklabels(t_names, rotation=55, ha="right", fontsize=6.0)
            ax.set_yticks(range(len(t_names)))
            ax.set_yticklabels(t_names, fontsize=6.0)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Accuracy Gain (pp)")
        ax.set_xlabel("Evaluated Task $j$")
        ax.set_ylabel("After Learning Task $t$")
        ax.set_title(title)
        ax.grid(False)

    fig.tight_layout(pad=0.6, w_pad=2.1)
    save_dual_figure(fig, figures_dir, "fig_e5_task_matrix_diff")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

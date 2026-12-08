#!/usr/bin/env python3
"""
Stage 7B Deterministic Renderer for Figure E2 (`plot_fig_e2_adamw_ablation_mechanism.py`):
  - Panel (a): Matched-AdamW 4-Rung Causal Ladder (`IncLoRA` -> `Hard-Null` -> `Iso-FD` -> `VR-WhitenLoRA`).
  - Panel (b): Residual diagonal variance fraction `tr(Diag(rho_{<t})) / tr(Diag(v_{<t}))` across 15 tasks by stream type.
  - Panel (c): Post-task `MMLU-mini` general capability retention trajectory across 8 `TRACE` tasks.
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


LADDER = ["inclora_adamw", "hard_null_adamw", "iso_fd_adamw", "vr_whiten_adamw"]
TRAJ_COMPARE = ["vr_whiten_adamw", "iso_fd_adamw", "hard_null_adamw", "vr_sketch_mlora_qr", "inclora_adamw"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="../figures")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    runs_dir = results_dir / "runs"

    apply_pub_rcparams()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.05, 2.50))

    long15_scores: Dict[str, List[float]] = defaultdict(list)
    trace_op: Dict[str, List[float]] = defaultdict(list)
    trace_mmlu: Dict[str, List[float]] = defaultdict(list)
    trace_gsm: Dict[str, List[float]] = defaultdict(list)
    res_var_by_stream: Dict[str, List[List[float]]] = defaultdict(list)
    mmlu_traj_by_meth: Dict[str, List[List[float]]] = defaultdict(list)

    allowed_cids = get_manifest_cids(results_dir)
    for m_path in sorted(runs_dir.glob("*/metrics.json")):
        if allowed_cids is not None and m_path.parent.name not in allowed_cids:
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        if m.get("backbone") != "llama3_1_8b":
            continue
        if int(m.get("lora_r", 8)) != 8 or int(m.get("sketch_k", 64)) != 64 or float(m.get("beta0", 0.05)) != 0.05:
            continue
        if m.get("schedule", "const") != "const":
            continue
        meth = str(m["method"])
        bench = str(m["benchmark"])

        if bench == "long15":
            long15_scores[meth].append(float(m["AA"]))
            if meth == "vr_whiten_adamw":
                tel_p = m_path.parent / "layer_telemetry.json"
                if tel_p.is_file():
                    tel = json.loads(tel_p.read_text(encoding="utf-8"))
                    rv = tel.get("residual_diag_var_ratio", {})
                    for sname, seq in rv.items():
                        if seq:
                            res_var_by_stream[sname].append([float(x) * 100.0 for x in seq])
        elif bench == "trace":
            trace_op[meth].append(float(m["OP"]))
            trace_mmlu[meth].append(float(m.get("MMLU_5shot", 0.0)))
            trace_gsm[meth].append(float(m.get("GSM8K_cot", 0.0)))
            if meth in TRAJ_COMPARE:
                mp = m_path.parent / "mmlu_mini_traj.json"
                if mp.is_file():
                    rows = json.loads(mp.read_text(encoding="utf-8"))
                    mmlu_traj_by_meth[meth].append([float(r["mmlu_mini_acc"]) for r in rows])

    # Panel (a): Grouped bar chart of 4-rung AdamW causal ladder
    clusters = ["15-Task\nAA", "TRACE\nOP", "MMLU\n(Ret.)", "GSM8K\n(CoT)"]
    sources = [long15_scores, trace_op, trace_mmlu, trace_gsm]
    x = np.arange(len(clusters))
    width = 0.19
    for idx, meth in enumerate(LADDER):
        means, sds = [], []
        for src in sources:
            mu, sd = agg_mean_sd(src.get(meth, []))
            means.append(mu)
            sds.append(sd)
        st = METHOD_STYLE[meth]
        offset = (idx - 1.5) * width
        edge = "#000000" if meth == "vr_whiten_adamw" else "none"
        ax1.bar(x + offset, means, width, yerr=sds, label=st["label"], color=st["color"], edgecolor=edge, linewidth=0.7, capsize=1.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(clusters, fontsize=6.8)
    ax1.set_ylim(20.0, 99.0)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Matched-AdamW 4-Rung")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.3)

    # Panel (b): Residual Diagonal Variance Ratio across 15-Task
    stream_labels = {
        "down_in": ("down_proj (SwiGLU Outlier)", "#D55E00", "o"),
        "mlp_in": ("gate/up_proj (MLP In)", "#0072B2", "s"),
        "o_in": ("o_proj (Attn Out)", "#009E73", "^"),
        "attn_in": ("q/k/v_proj (Attn In)", "#7F7F7F", "d"),
    }
    for sname, (lbl, col, mk) in stream_labels.items():
        seqs = res_var_by_stream.get(sname, [])
        if not seqs:
            continue
        arr = np.asarray(seqs, dtype=np.float64)
        ts = np.arange(1, arr.shape[1] + 1)
        ax2.plot(ts, np.mean(arr, axis=0), label=lbl, color=col, marker=mk, markersize=2.8, linewidth=1.4)
    ax2.set_ylim(33.0, 77.5)
    ax2.set_xlabel("Completed Tasks $t-1$")
    ax2.set_ylabel("Residual Var. $\\sum_j \\rho_{<t,j}/\\sum_j \\bar{v}_{<t,j}$ (%)")
    ax2.set_title("(b) Uncaptured FD Variance")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.3)

    # Panel (c): MMLU-mini Retention Trajectory across TRACE
    for meth in TRAJ_COMPARE:
        seqs = mmlu_traj_by_meth.get(meth, [])
        if not seqs:
            continue
        arr = np.asarray(seqs, dtype=np.float64)
        ts = np.arange(0, arr.shape[1])
        st = METHOD_STYLE[meth]
        ax3.plot(ts, np.mean(arr, axis=0), label=st["label"], color=st["color"], linestyle=st["ls"], marker=st["marker"], markersize=3.0, linewidth=st["lw"])
    ax3.set_ylim(55.2, 68.0)
    ax3.set_xlabel("TRACE Tasks Merged ($t=0..8$)")
    ax3.set_ylabel("Held-Out MMLU-mini (%)")
    ax3.set_title("(c) General Capability Retention")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.2)

    fig.tight_layout(pad=0.6, w_pad=1.15)
    save_dual_figure(fig, figures_dir, "fig_e2_adamw_ablation_mechanism")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

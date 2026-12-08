#!/usr/bin/env python3
"""
Shared ICML/NeurIPS Publication Styling, Okabe-Ito Palette & Result Loader (`plot_utils.py`).
Placed outside `plots/` so `plots/*.py` contains exclusively executable data-reading plot/table scripts.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "vr_whiten_adamw": {"label": "VR-WhitenLoRA (Ours)", "color": "#D55E00", "ls": "-", "marker": "o", "lw": 2.1, "zorder": 10},
    "vr_whiten_kaiming_adamw": {"label": "VR-WhitenLoRA (Kaiming Init)", "color": "#D55E00", "ls": "-.", "marker": "s", "lw": 1.5, "zorder": 8},
    "vr_whiten_unclipped_adamw": {"label": "VR-WhitenLoRA (Unclipped $c_{\\mathrm{clip}}=\\infty$)", "color": "#CC3311", "ls": "--", "marker": "v", "lw": 1.5, "zorder": 8},
    "vr_diag_only_adamw": {"label": "Diagonal-Only ($k=0$) + AdamW", "color": "#009988", "ls": "-.", "marker": "D", "lw": 1.5, "zorder": 7},
    "vr_shuffled_rho_adamw": {"label": "Shuffled-$\\rho$ ($\\pi(\\boldsymbol{\\rho}_{<t})$) + AdamW", "color": "#EE7733", "ls": ":", "marker": "X", "lw": 1.5, "zorder": 7},
    "vr_down_only_adamw": {"label": "down_proj-Only $\\boldsymbol{\\rho}_{<t}$ + AdamW", "color": "#EE3377", "ls": "--", "marker": "P", "lw": 1.6, "zorder": 8},
    "vr_whiten_muon": {"label": "VR-Whiten + Muon", "color": "#33BBEE", "ls": "-", "marker": "D", "lw": 1.7, "zorder": 9},
    "vr_rfd_adamw": {"label": "VR-WhitenLoRA (RFD Floor)", "color": "#D55E00", "ls": "--", "marker": "o", "lw": 1.5, "zorder": 8},
    "vr_whiten_bos_unclipped": {"label": "VR-WhitenLoRA (`<bos>` Unclipped)", "color": "#D55E00", "ls": ":", "marker": "o", "lw": 1.5, "zorder": 8},
    "mlora_dense_oracle": {"label": "Dense-Whiten-Oracle (30.5 GiB)", "color": "#332288", "ls": "--", "marker": "*", "lw": 1.8, "zorder": 9},
    "mlora_dense_gpu_oom": {"label": "MLoRA-Dense (Full GPU Gram)", "color": "#332288", "ls": ":", "marker": "x", "lw": 1.4, "zorder": 2},
    "iso_fd_adamw": {"label": "Iso-FD + AdamW (w/o $\\rho_{<t}$)", "color": "#E69F00", "ls": "-.", "marker": "o", "lw": 1.6, "zorder": 8},
    "hard_null_adamw": {"label": "Hard-Null (FD-$P_\\perp$) + AdamW", "color": "#56B4E9", "ls": ":", "marker": "^", "lw": 1.6, "zorder": 7},
    "inflora_clean": {"label": "InfLoRA", "color": "#009E73", "ls": "--", "marker": "s", "lw": 1.4, "zorder": 6},
    "olora_clean": {"label": "O-LoRA", "color": "#0072B2", "ls": "--", "marker": "D", "lw": 1.4, "zorder": 6},
    "codyra": {"label": "CoDyRA", "color": "#CC79A7", "ls": "-", "marker": "v", "lw": 1.3, "zorder": 5},
    "slao": {"label": "SLAO", "color": "#B29F00", "ls": "-", "marker": "<", "lw": 1.3, "zorder": 5},
    "ewclora_clean": {"label": "EWC-LoRA", "color": "#661100", "ls": ":", "marker": "p", "lw": 1.2, "zorder": 4},
    "loraplus_adamw": {"label": "LoRA+", "color": "#999933", "ls": "-.", "marker": ">", "lw": 1.2, "zorder": 4},
    "inclora_muon": {"label": "IncLoRA + Muon", "color": "#44AA99", "ls": "-.", "marker": "h", "lw": 1.4, "zorder": 5},
    "vr_sketch_mlora_qr": {"label": "VR-Frozen-A + Muon", "color": "#AA4499", "ls": ":", "marker": "d", "lw": 1.4, "zorder": 5},
    "vr_tslora": {"label": "VR-TSLoRA (NS5)", "color": "#882255", "ls": "-.", "marker": "P", "lw": 1.4, "zorder": 6},
    "norm_matched_inclora": {"label": "Norm-Matched IncLoRA", "color": "#555555", "ls": "--", "marker": "X", "lw": 1.4, "zorder": 6},
    "olora_orig": {"label": "O-LoRA (Orig w/ $\\lambda_2$ & 0.1x LR)", "color": "#6699CC", "ls": ":", "marker": "d", "lw": 1.2, "zorder": 4},
    "inflora_orig": {"label": "InfLoRA (Orig $\\sigma^4$ Bug)", "color": "#88CCEE", "ls": ":", "marker": "s", "lw": 1.2, "zorder": 4},
    "inclora_adamw": {"label": "IncLoRA + AdamW", "color": "#7F7F7F", "ls": ":", "marker": "x", "lw": 1.3, "zorder": 3},
    "mtl_adamw": {"label": "Multi-Task (MTL)", "color": "#111111", "ls": "--", "marker": "", "lw": 1.2, "zorder": 2},
    "zeroshot_base": {"label": "Zero-Shot Base", "color": "#999999", "ls": ":", "marker": "", "lw": 1.0, "zorder": 1},
}


def apply_pub_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def save_dual_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> Tuple[Path, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = figures_dir / f"{stem}.pdf"
    png_p = figures_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_p, png_p


def get_manifest_cids(results_root: Path) -> Optional[set[str]]:
    exp_dir = Path(__file__).resolve().parent
    manifest_p = exp_dir / "exp_manifest.json"
    if manifest_p.is_file() and results_root.resolve() == (exp_dir / "results").resolve():
        doc = json.loads(manifest_p.read_text(encoding="utf-8"))
        cids = {str(x["condition_id"]) for x in doc.get("runs", [])}
        s2_p = exp_dir / "stage2_manifest.json"
        if s2_p.is_file():
            s2_doc = json.loads(s2_p.read_text(encoding="utf-8"))
            cids.update(str(x["condition_id"]) for x in s2_doc.get("runs", []))
        return cids
    return None


def load_all_run_metrics(results_root: Path) -> List[Dict[str, Any]]:
    runs_dir = results_root / "runs"
    out: List[Dict[str, Any]] = []
    if not runs_dir.is_dir():
        return out
    for m_file in sorted(runs_dir.glob("*/metrics.json")):
        data = json.loads(m_file.read_text(encoding="utf-8"))
        data["_run_dir"] = str(m_file.parent)
        data["_metrics_rel"] = f"results/runs/{m_file.parent.name}/metrics.json"
        out.append(data)
    return out


def agg_mean_sd(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return mean, sd

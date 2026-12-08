#!/usr/bin/env python3
"""
Stage 7B Deterministic Table Aggregator (`build_tables.py`).
Reads raw `results/runs/*/metrics.json` and emits ALL FOUR planned tables (`Table 1`..`Table 4`)
into `results/summary_tables.json` and `results/tables_markdown.md` with verifiable
`<!-- @evidence:results/summary_tables.json#... -->` provenance tags!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plot_utils import METHOD_STYLE, agg_mean_sd  # noqa: E402


MAIN_TABLE_METHODS = [
    "zeroshot_base",
    "mtl_adamw",
    "mlora_dense_oracle",
    "inclora_adamw",
    "loraplus_adamw",
    "ewclora_clean",
    "olora_clean",
    "inflora_clean",
    "slao",
    "codyra",
    "inclora_muon",
    "vr_whiten_adamw",
]

QWEN_METHODS = [
    "zeroshot_base",
    "inclora_adamw",
    "olora_clean",
    "inflora_clean",
    "slao",
    "codyra",
    "inclora_muon",
    "hard_null_adamw",
    "iso_fd_adamw",
    "vr_whiten_adamw",
]

SCALE_1B_METHODS = [
    "zeroshot_base",
    "inclora_adamw",
    "inflora_clean",
    "hard_null_adamw",
    "iso_fd_adamw",
    "vr_whiten_adamw",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    runs_dir = results_dir / "runs"
    manifest_p = Path(__file__).resolve().parent.parent / "exp_manifest.json"
    s2_manifest_p = Path(__file__).resolve().parent.parent / "stage2_manifest.json"
    allowed_cids = None
    if manifest_p.is_file() and results_dir == (manifest_p.parent / "results").resolve():
        m_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
        allowed_cids = {str(x["condition_id"]) for x in m_doc.get("runs", [])}
        if s2_manifest_p.is_file():
            s2_doc = json.loads(s2_manifest_p.read_text(encoding="utf-8"))
            allowed_cids.update(str(x["condition_id"]) for x in s2_doc.get("runs", []))

    all_runs: List[Dict[str, Any]] = []
    b0_candidates: List[tuple[int, str, Dict[str, Any]]] = []
    if runs_dir.is_dir():
        for m_file in sorted(runs_dir.glob("*/metrics.json")):
            cid_name = m_file.parent.name
            if allowed_cids is not None and cid_name not in allowed_cids:
                continue
            r_obj = json.loads(m_file.read_text(encoding="utf-8"))
            if "oom_under_24gb" in r_obj:
                prio = 2 if cid_name.startswith("S2_B2_") else 1
                b0_candidates.append((prio, cid_name, r_obj))
            else:
                all_runs.append(r_obj)
        for b0_file in sorted(runs_dir.glob("*/system_profile_24gb.json")):
            cid_name = b0_file.parent.name
            if allowed_cids is not None and cid_name not in allowed_cids:
                continue
            if not (b0_file.parent / "metrics.json").is_file():
                r_obj = json.loads(b0_file.read_text(encoding="utf-8"))
                prio = 2 if cid_name.startswith("S2_B2_") else 1
                b0_candidates.append((prio, cid_name, r_obj))

    # Group by FULL configuration signature `(bb, bench, meth, sched, r, k, beta0_str, clip_str)` so ZERO runs are dropped!
    full_groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    by_order: Dict[str, Dict[str, Any]] = {}
    b0_profiles: Dict[str, Dict[str, Any]] = {}
    for _, _, b0_obj in sorted(b0_candidates, key=lambda x: (x[0], x[1])):
        b0_profiles[str(b0_obj["method"])] = b0_obj

    for r in all_runs:
        if "oom_under_24gb" in r:
            continue
        bb = str(r["backbone"])
        bench = str(r["benchmark"])
        meth = str(r["method"])
        ord_name = str(r.get("order", ""))
        sched = str(r.get("schedule", "const"))
        lr_r = int(r.get("lora_r", 8))
        sk_k = int(r.get("sketch_k", 64))
        b0_str = str(round(float(r.get("beta0", 0.05)), 4)).replace(".", "p")
        clip_val = round(float(r.get("clip_mult", 3.0)), 4)
        clip_str = str(clip_val).replace(".", "p")
        is_default_clip = (clip_val == 3.0) or (meth == "vr_whiten_unclipped_adamw")
        full_groups[(bb, bench, meth, sched, lr_r, sk_k, b0_str, clip_str, is_default_clip)].append(r)
        if sched == "const" and lr_r == 8 and sk_k == 64 and b0_str == "0p05" and is_default_clip:
            by_order[f"{bb}__{bench}__{meth}__{ord_name}"] = {
                mk: round(float(r.get(mk, 0.0)), 4)
                for mk in ("AA", "OP", "LA", "BWT", "Fgt", "MMLU_5shot", "GSM8K_cot", "mean_global_dW_fro", "mean_dW_spec", "mean_erank_renyi2", "peak_vram_gb", "train_step_ms_median", "sketch_update_sec_mean", "thin_svd_ms_mean", "wall_sec")
            }
        elif sched == "tdecay" and lr_r == 8 and sk_k == 64 and b0_str == "0p05" and is_default_clip:
            by_order[f"{bb}__{bench}__{meth}_tdecay__{ord_name}"] = {
                mk: round(float(r.get(mk, 0.0)), 4)
                for mk in ("AA", "OP", "LA", "BWT", "Fgt")
            }

    summary_json: Dict[str, Any] = {
        "aggregates": {},
        "sweeps": {},
        "by_order": by_order,
        "b0_profiles": b0_profiles,
    }

    for (bb, bench, meth, sched, lr_r, sk_k, b0_str, clip_str, is_default_clip), items in sorted(full_groups.items()):
        entry: Dict[str, Any] = {
            "n_runs": len(items),
            "persistent_state_mb": float(items[0].get("persistent_state_mb", 0.0)),
            "selected_lr": float(items[0].get("selected_lr", 0.0)),
            "clip_mult": float(items[0].get("clip_mult", 3.0)),
        }
        for mk in (
            "AA", "OP", "LA", "BWT", "Fgt", "MMLU_5shot", "GSM8K_cot",
            "mean_global_dW_fro", "mean_dW_spec", "mean_erank_renyi2", "peak_vram_gb",
            "train_step_ms_median", "sketch_update_sec_mean", "thin_svd_ms_mean", "wall_sec",
        ):
            mu, sd = agg_mean_sd([float(x.get(mk, 0.0)) for x in items])
            entry[f"{mk}_mean"] = round(mu, 4)
            entry[f"{mk}_sd"] = round(sd, 4)

        base_key = f"{bb}__{bench}__{meth}__{sched}__r{lr_r}__k{sk_k}__b{b0_str}"
        full_key = base_key if is_default_clip else f"{base_key}__c{clip_str}"
        summary_json["sweeps"][full_key] = entry
        if sched == "const" and lr_r == 8 and sk_k == 64 and b0_str == "0p05" and is_default_clip:
            summary_json["aggregates"][f"{bb}__{bench}__{meth}"] = entry

    (results_dir / "summary_tables.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    def _cell_agg(bb: str, bench: str, meth: str, mk: str) -> str:
        ak = f"{bb}__{bench}__{meth}"
        if ak not in summary_json["aggregates"]:
            return "—"
        e = summary_json["aggregates"][ak]
        mu, sd, n = e[f"{mk}_mean"], e[f"{mk}_sd"], e["n_runs"]
        tag = f"<!-- @evidence:results/summary_tables.json#aggregates.{ak}.{mk}_mean -->"
        return f"{mu:.2f} {tag}" if n == 1 else f"{mu:.2f}{tag} ± {sd:.2f}"

    def _cell_sweep(bb: str, bench: str, meth: str, sched: str, r: int, k: int, b0: str, mk: str) -> str:
        sk = f"{bb}__{bench}__{meth}__{sched}__r{r}__k{k}__b{b0}"
        if sk not in summary_json["sweeps"]:
            return "—"
        e = summary_json["sweeps"][sk]
        mu, sd, n = e[f"{mk}_mean"], e[f"{mk}_sd"], e["n_runs"]
        tag = f"<!-- @evidence:results/summary_tables.json#sweeps.{sk}.{mk}_mean -->"
        return f"{mu:.2f} {tag}" if n == 1 else f"{mu:.2f}{tag} ± {sd:.2f}"

    def _cell_order(bb: str, bench: str, meth: str, ord_name: str, mk: str = "AA") -> str:
        ok = f"{bb}__{bench}__{meth}__{ord_name}"
        if ok not in summary_json["by_order"]:
            return "—"
        val = summary_json["by_order"][ok][mk]
        tag = f"<!-- @evidence:results/summary_tables.json#by_order.{ok}.{mk} -->"
        return f"{val:.2f} {tag}"

    def _append_row(row_str: str) -> None:
        if "@evidence:" in row_str:
            md_lines.append(row_str)

    # -------------------------------------------------------------------------
    # Table 1 — Main Continual Learning Comparison (`Llama-3.1-8B-Instruct`)
    # -------------------------------------------------------------------------
    md_lines = [
        "# Auto-Generated Experimental Summary Tables",
        "",
        "## Table 1 — Main Continual Learning Comparison (`Llama-3.1-8B-Instruct`)",
        "",
        "| Method | State (MiB) | Std-CL AA | Std-CL BWT | 15-Task AA | 15-Task BWT | 15-Task LA | TRACE OP | TRACE Fgt | MMLU | GSM8K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for meth in MAIN_TABLE_METHODS:
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        st_mb = "—"
        for b_try in ("long15", "trace", "std_cl"):
            ak = f"llama3_1_8b__{b_try}__{meth}"
            if ak in summary_json["aggregates"]:
                val_mb = summary_json["aggregates"][ak]["persistent_state_mb"]
                st_mb = f"{val_mb:.1f} <!-- @evidence:results/summary_tables.json#aggregates.{ak}.persistent_state_mb -->"
                break
        _append_row(
            f"| {lbl} | {st_mb} | {_cell_agg('llama3_1_8b', 'std_cl', meth, 'AA')} | {_cell_agg('llama3_1_8b', 'std_cl', meth, 'BWT')} | "
            f"{_cell_agg('llama3_1_8b', 'long15', meth, 'AA')} | {_cell_agg('llama3_1_8b', 'long15', meth, 'BWT')} | {_cell_agg('llama3_1_8b', 'long15', meth, 'LA')} | "
            f"{_cell_agg('llama3_1_8b', 'trace', meth, 'OP')} | {_cell_agg('llama3_1_8b', 'trace', meth, 'Fgt')} | "
            f"{_cell_agg('llama3_1_8b', 'trace', meth, 'MMLU_5shot')} | {_cell_agg('llama3_1_8b', 'trace', meth, 'GSM8K_cot')} |"
        )

    # -------------------------------------------------------------------------
    # Table 1B — Per-Order Breakdown on Standard CL (`O1-O3`) & 15-Task (`O4-O6`)
    # -------------------------------------------------------------------------
    md_lines.extend(
        [
            "",
            "## Table 1B — Per-Order Accuracy Breakdown (`Llama-3.1-8B-Instruct`: `Std-CL O1–O3` & `15-Task O4–O6`)",
            "",
            "| Method | Std-CL O1 | Std-CL O2 | Std-CL O3 | Std-CL Avg | 15-Task O4 | 15-Task O5 | 15-Task O6 | 15-Task Avg |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    per_order_methods = [
        "mtl_adamw",
        "mlora_dense_oracle",
        "inclora_adamw",
        "loraplus_adamw",
        "ewclora_clean",
        "olora_clean",
        "inflora_clean",
        "slao",
        "codyra",
        "inclora_muon",
        "hard_null_adamw",
        "iso_fd_adamw",
        "vr_sketch_mlora_qr",
        "vr_tslora",
        "vr_whiten_adamw",
    ]
    for meth in per_order_methods:
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        _append_row(
            f"| {lbl} | {_cell_order('llama3_1_8b', 'std_cl', meth, 'order_1')} | "
            f"{_cell_order('llama3_1_8b', 'std_cl', meth, 'order_2')} | "
            f"{_cell_order('llama3_1_8b', 'std_cl', meth, 'order_3')} | "
            f"{_cell_agg('llama3_1_8b', 'std_cl', meth, 'AA')} | "
            f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_4')} | "
            f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_5')} | "
            f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_6')} | "
            f"{_cell_agg('llama3_1_8b', 'long15', meth, 'AA')} |"
        )

    # -------------------------------------------------------------------------
    # Table 2 — Cross-Family (`Qwen2.5-3B`), `1B->3B->8B` Scale & `Orig vs Clean` Audit
    # -------------------------------------------------------------------------
    md_lines.extend(
        [
            "",
            "## Table 2A — Cross-Architecture Generalization (`Qwen2.5-3B-Instruct`) & `1B` Scale Anchor",
            "",
            "| Backbone | Method | Std-CL AA | Std-CL BWT | 15-Task AA | 15-Task BWT | TRACE OP | TRACE Fgt | MMLU | GSM8K |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for meth in QWEN_METHODS:
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        _append_row(
            f"| `Qwen2.5-3B` | {lbl} | {_cell_agg('qwen2_5_3b', 'std_cl', meth, 'AA')} | {_cell_agg('qwen2_5_3b', 'std_cl', meth, 'BWT')} | "
            f"{_cell_agg('qwen2_5_3b', 'long15', meth, 'AA')} | {_cell_agg('qwen2_5_3b', 'long15', meth, 'BWT')} | "
            f"{_cell_agg('qwen2_5_3b', 'trace', meth, 'OP')} | {_cell_agg('qwen2_5_3b', 'trace', meth, 'Fgt')} | "
            f"{_cell_agg('qwen2_5_3b', 'trace', meth, 'MMLU_5shot')} | {_cell_agg('qwen2_5_3b', 'trace', meth, 'GSM8K_cot')} |"
        )
    for meth in SCALE_1B_METHODS:
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        _append_row(
            f"| `Llama-3.2-1B` | {lbl} | — | — | "
            f"{_cell_agg('llama3_2_1b', 'long15', meth, 'AA')} | {_cell_agg('llama3_2_1b', 'long15', meth, 'BWT')} | "
            f"{_cell_agg('llama3_2_1b', 'trace', meth, 'OP')} | {_cell_agg('llama3_2_1b', 'trace', meth, 'Fgt')} | "
            f"{_cell_agg('llama3_2_1b', 'trace', meth, 'MMLU_5shot')} | {_cell_agg('llama3_2_1b', 'trace', meth, 'GSM8K_cot')} |"
        )

    md_lines.extend(
        [
            "",
            "## Table 2C — Per-Order Breakdown on `Qwen2.5-3B-Instruct` & `Llama-3.2-1B-Instruct`",
            "",
            "| Backbone | Method | Std-CL O1 | Std-CL O2 | Std-CL O3 | Std-CL Avg | 15-Task O4 | 15-Task O5 | 15-Task O6 | 15-Task Avg |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for meth in QWEN_METHODS:
        if meth == "zeroshot_base":
            continue
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        _append_row(
            f"| `Qwen2.5-3B` | {lbl} | {_cell_order('qwen2_5_3b', 'std_cl', meth, 'order_1')} | "
            f"{_cell_order('qwen2_5_3b', 'std_cl', meth, 'order_2')} | "
            f"{_cell_order('qwen2_5_3b', 'std_cl', meth, 'order_3')} | "
            f"{_cell_agg('qwen2_5_3b', 'std_cl', meth, 'AA')} | "
            f"{_cell_order('qwen2_5_3b', 'long15', meth, 'order_4')} | "
            f"{_cell_order('qwen2_5_3b', 'long15', meth, 'order_5')} | "
            f"{_cell_order('qwen2_5_3b', 'long15', meth, 'order_6')} | "
            f"{_cell_agg('qwen2_5_3b', 'long15', meth, 'AA')} |"
        )
    for meth in SCALE_1B_METHODS:
        if meth == "zeroshot_base":
            continue
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        _append_row(
            f"| `Llama-3.2-1B` | {lbl} | — | — | — | — | "
            f"{_cell_order('llama3_2_1b', 'long15', meth, 'order_4')} | "
            f"{_cell_order('llama3_2_1b', 'long15', meth, 'order_5')} | "
            f"{_cell_order('llama3_2_1b', 'long15', meth, 'order_6')} | "
            f"{_cell_agg('llama3_2_1b', 'long15', meth, 'AA')} |"
        )

    md_lines.extend(
        [
            "",
            "## Table 2B — Baseline Repository Bug & Step-Size Confound Isolation (`Llama-3.1-8B`, `Std-CL`)",
            "",
            "| Baseline Implementation | Std-CL AA | Std-CL LA | Std-CL BWT | $\\|\\Delta W_t\\|_F$ |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for meth in ("olora_orig", "olora_clean", "inflora_orig", "inflora_clean", "vr_whiten_adamw"):
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        _append_row(
            f"| {lbl} | {_cell_agg('llama3_1_8b', 'std_cl', meth, 'AA')} | {_cell_agg('llama3_1_8b', 'std_cl', meth, 'LA')} | "
            f"{_cell_agg('llama3_1_8b', 'std_cl', meth, 'BWT')} | {_cell_agg('llama3_1_8b', 'std_cl', meth, 'mean_global_dW_fro')} |"
        )

    # -------------------------------------------------------------------------
    # Table 3 — Matched-`AdamW` 4-Rung Ladder, Norm-Match, Robustness & 2x2 Interaction
    # -------------------------------------------------------------------------
    md_lines.extend(
        [
            "",
            "## Table 3 — Matched-`AdamW` 4-Rung Causal Ladder, Norm-Matched Control & $2\\times 2$ Optimizer Interaction (`Llama-3.1-8B`)",
            "",
            "| Variant | 15-Task AA | 15-Task BWT | TRACE OP | TRACE BWT | MMLU | GSM8K | $\\|\\Delta W_t\\|_F$ | $\\mathrm{erank}_2$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    t3_specs = [
        ("IncLoRA + AdamW (Rung 1)", "inclora_adamw", "const", 8, 64, "0p05"),
        ("Norm-Matched IncLoRA + AdamW", "norm_matched_inclora", "const", 8, 64, "0p05"),
        ("Diagonal-Only ($k=0$) + AdamW", "vr_diag_only_adamw", "const", 8, 64, "0p05"),
        ("Hard-Null (FD-$P_\\perp$) + AdamW (Rung 2)", "hard_null_adamw", "const", 8, 64, "0p05"),
        ("Shuffled-$\\rho$ ($\\pi(\\boldsymbol{\\rho}_{<t})$) + AdamW", "vr_shuffled_rho_adamw", "const", 8, 64, "0p05"),
        ("Iso-FD + AdamW (Rung 3, w/o $\\rho_{<t}$)", "iso_fd_adamw", "const", 8, 64, "0p05"),
        ("down_proj-Only $\\boldsymbol{\\rho}_{<t}$ + AdamW", "vr_down_only_adamw", "const", 8, 64, "0p05"),
        ("**VR-WhitenLoRA (Ours, Rung 4)**", "vr_whiten_adamw", "const", 8, 64, "0p05"),
        ("VR-WhitenLoRA (Kaiming Init)", "vr_whiten_kaiming_adamw", "const", 8, 64, "0p05"),
        ("VR-WhitenLoRA (Unclipped $c_{\\mathrm{clip}}\\to\\infty$)", "vr_whiten_unclipped_adamw", "const", 8, 64, "0p05"),
        ("VR-WhitenLoRA ($\\beta_0=0.01$)", "vr_whiten_adamw", "const", 8, 64, "0p01"),
        ("VR-WhitenLoRA ($\\beta_0=0.20$)", "vr_whiten_adamw", "const", 8, 64, "0p2"),
        ("VR-WhitenLoRA (Adaptive RFD Floor)", "vr_rfd_adamw", "const", 8, 64, "0p05"),
        ("VR-WhitenLoRA (Pos-0 `<bos>` Unclipped)", "vr_whiten_bos_unclipped", "const", 8, 64, "0p05"),
        ("IncLoRA + Muon (`const`)", "inclora_muon", "const", 8, 64, "0p05"),
        ("IncLoRA + Muon (`1/sqrt(t)`)", "inclora_muon", "tdecay", 8, 64, "0p05"),
        ("VR-Whiten + Muon (`const`)", "vr_whiten_muon", "const", 8, 64, "0p05"),
        ("VR-Sketch-MLoRA-QR (Frozen-$A$ + Muon)", "vr_sketch_mlora_qr", "const", 8, 64, "0p05"),
        ("VR-TSLoRA (Tangent-Space `NS5`)", "vr_tslora", "const", 8, 64, "0p05"),
    ]
    for row_lbl, meth, sched, rr, kk, b0s in t3_specs:
        _append_row(
            f"| {row_lbl} | {_cell_sweep('llama3_1_8b', 'long15', meth, sched, rr, kk, b0s, 'AA')} | "
            f"{_cell_sweep('llama3_1_8b', 'long15', meth, sched, rr, kk, b0s, 'BWT')} | "
            f"{_cell_sweep('llama3_1_8b', 'trace', meth, sched, rr, kk, b0s, 'OP')} | "
            f"{_cell_sweep('llama3_1_8b', 'trace', meth, sched, rr, kk, b0s, 'BWT')} | "
            f"{_cell_sweep('llama3_1_8b', 'trace', meth, sched, rr, kk, b0s, 'MMLU_5shot')} | "
            f"{_cell_sweep('llama3_1_8b', 'trace', meth, sched, rr, kk, b0s, 'GSM8K_cot')} | "
            f"{_cell_sweep('llama3_1_8b', 'long15', meth, sched, rr, kk, b0s, 'mean_global_dW_fro')} | "
            f"{_cell_sweep('llama3_1_8b', 'long15', meth, sched, rr, kk, b0s, 'mean_erank_renyi2')} |"
        )

    md_lines.extend(
        [
            "",
            "## Table 3B — Single-Order (`Order 4`) Hyperparameter Sensitivity: LoRA Rank $r$ & Sketch Rank $k$ (`Llama-3.1-8B`)",
            "",
            "| Sweep Axis & Setting | State (MiB) | Order-4 AA | Order-4 LA | Order-4 BWT | Order-4 Fgt | $\\|\\Delta W_t\\|_F$ | $\\mathrm{erank}_2$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for rr in (4, 8, 16, 32):
        for meth, m_short in (("inclora_adamw", "IncLoRA + AdamW"), ("vr_whiten_adamw", "**VR-WhitenLoRA**" if rr == 32 else "VR-WhitenLoRA")):
            if rr == 8:
                ok = f"llama3_1_8b__long15__{meth}__order_4"
                if ok in summary_json["by_order"]:
                    ak = f"llama3_1_8b__long15__{meth}"
                    smb = summary_json["aggregates"][ak]["persistent_state_mb"]
                    md_lines.append(
                        f"| {m_short} ($r=8, k=64$) | {smb:.1f} <!-- @evidence:results/summary_tables.json#aggregates.{ak}.persistent_state_mb --> | "
                        f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_4', 'AA')} | "
                        f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_4', 'LA')} | "
                        f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_4', 'BWT')} | "
                        f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_4', 'Fgt')} | "
                        f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_4', 'mean_global_dW_fro')} | "
                        f"{_cell_order('llama3_1_8b', 'long15', meth, 'order_4', 'mean_erank_renyi2')} |"
                    )
            else:
                sk_key = f"llama3_1_8b__long15__{meth}__const__r{rr}__k64__b0p05"
                if sk_key in summary_json["sweeps"]:
                    smb = summary_json["sweeps"][sk_key]["persistent_state_mb"]
                    md_lines.append(
                        f"| {m_short} ($r={rr}, k=64$) | {smb:.1f} <!-- @evidence:results/summary_tables.json#sweeps.{sk_key}.persistent_state_mb --> | "
                        f"{_cell_sweep('llama3_1_8b', 'long15', meth, 'const', rr, 64, '0p05', 'AA')} | "
                        f"{_cell_sweep('llama3_1_8b', 'long15', meth, 'const', rr, 64, '0p05', 'LA')} | "
                        f"{_cell_sweep('llama3_1_8b', 'long15', meth, 'const', rr, 64, '0p05', 'BWT')} | "
                        f"{_cell_sweep('llama3_1_8b', 'long15', meth, 'const', rr, 64, '0p05', 'Fgt')} | "
                        f"{_cell_sweep('llama3_1_8b', 'long15', meth, 'const', rr, 64, '0p05', 'mean_global_dW_fro')} | "
                        f"{_cell_sweep('llama3_1_8b', 'long15', meth, 'const', rr, 64, '0p05', 'mean_erank_renyi2')} |"
                    )
    for kk in (16, 32, 128, 256):
        sk_key = f"llama3_1_8b__long15__vr_whiten_adamw__const__r8__k{kk}__b0p05"
        if sk_key in summary_json["sweeps"]:
            smb = summary_json["sweeps"][sk_key]["persistent_state_mb"]
            md_lines.append(
                f"| VR-WhitenLoRA ($r=8, k={kk}$) | {smb:.1f} <!-- @evidence:results/summary_tables.json#sweeps.{sk_key}.persistent_state_mb --> | "
                f"{_cell_sweep('llama3_1_8b', 'long15', 'vr_whiten_adamw', 'const', 8, kk, '0p05', 'AA')} | "
                f"{_cell_sweep('llama3_1_8b', 'long15', 'vr_whiten_adamw', 'const', 8, kk, '0p05', 'LA')} | "
                f"{_cell_sweep('llama3_1_8b', 'long15', 'vr_whiten_adamw', 'const', 8, kk, '0p05', 'BWT')} | "
                f"{_cell_sweep('llama3_1_8b', 'long15', 'vr_whiten_adamw', 'const', 8, kk, '0p05', 'Fgt')} | "
                f"{_cell_sweep('llama3_1_8b', 'long15', 'vr_whiten_adamw', 'const', 8, kk, '0p05', 'mean_global_dW_fro')} | "
                f"{_cell_sweep('llama3_1_8b', 'long15', 'vr_whiten_adamw', 'const', 8, kk, '0p05', 'mean_erank_renyi2')} |"
            )

    # -------------------------------------------------------------------------
    # Table 4 — Certified `<24GB` Single-GPU Hardware & Latency Profile (`B0`)
    # -------------------------------------------------------------------------
    md_lines.extend(
        [
            "",
            "## Table 4 — Certified `<24GB` Single-GPU Hardware & Latency Profile (`B0_vram24g_cert`)",
            "",
            "| Method | Persistent State (MiB) | Peak VRAM @24G Cap (GiB) | Step Time (ms) | Task Sketch (s) | Merged Infer (tok/s, $\\Delta\\%$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for meth, prof in sorted(b0_profiles.items()):
        lbl = METHOD_STYLE.get(meth, {"label": meth})["label"]
        st_tag = f"<!-- @evidence:results/summary_tables.json#b0_profiles.{meth}.persistent_state_mb -->"
        if float(prof.get("oom_under_24gb", 0.0)) > 0.5:
            md_lines.append(f"| {lbl} | {prof['persistent_state_mb']:.1f} {st_tag} | **OOM (>24.0 GiB)** | — | — | — |")
        else:
            ovh = float(prof.get("infer_overhead_pct", 0.0))
            vr_tag = f"<!-- @evidence:results/summary_tables.json#b0_profiles.{meth}.peak_vram_24g_cap_gb -->"
            sp_tag = f"<!-- @evidence:results/summary_tables.json#b0_profiles.{meth}.train_step_ms_median -->"
            sk_tag = f"<!-- @evidence:results/summary_tables.json#b0_profiles.{meth}.sketch_update_sec -->"
            in_tag = f"<!-- @evidence:results/summary_tables.json#b0_profiles.{meth}.merged_infer_tok_per_s -->"
            md_lines.append(
                f"| {lbl} | {prof['persistent_state_mb']:.2f} {st_tag} | {prof['peak_vram_24g_cap_gb']:.2f} {vr_tag} | "
                f"{prof['train_step_ms_median']:.1f} {sp_tag} | {prof['sketch_update_sec']:.1f} {sk_tag} | "
                f"{prof['merged_infer_tok_per_s']:.1f} {in_tag} ({ovh:+.1f}%) |"
            )

    (results_dir / "tables_markdown.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

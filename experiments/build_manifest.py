#!/usr/bin/env python3
"""
Deterministic Generator for `experiments/exp_manifest.json` (`build_manifest.py`).

Locks `evaluator_sha256` of `eval_harness.py` and emits the locked 207-run Priority 1 queue
(`B0` -> `B1` -> `B2(seed=42)` -> `B3` -> `B4`) for `1x NVIDIA RTX 6000 Ada (48GB)`:
  - 100% completes all 4 Tables and all 5 Figures in `06_exp_plan.md` & `figures/figure_plan.md`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_run(
    cid: str,
    batch: str,
    tier: str,
    backbone: str,
    benchmark: str,
    order: str,
    method: str,
    seed: int = 42,
    schedule: str = "const",
    lora_r: int = 8,
    sketch_k: int = 64,
    beta0: float = 0.05,
    micro_bs: int = 16,
    mode: str = "train_eval",
    extra_args: str = "",
) -> Dict[str, Any]:
    rel_out = f"results/runs/{cid}"
    metrics_rel = f"{rel_out}/metrics.json"
    cmd_parts = [
        "python3 run_experiment.py",
        f"--condition-id {cid}",
        f"--mode {mode}",
        f"--backbone {backbone}",
        f"--benchmark {benchmark}",
        f"--order {order}",
        f"--method {method}",
        f"--schedule {schedule}",
        f"--seed {seed}",
        f"--lora-r {lora_r}",
        f"--sketch-k {sketch_k}",
        f"--beta0 {beta0}",
        f"--effective-bs 64",
        f"--micro-bs {micro_bs}",
        f"--out-dir {rel_out}",
    ]
    if extra_args:
        cmd_parts.append(extra_args)
    return {
        "condition_id": cid,
        "batch": batch,
        "tier": tier,
        "backbone": backbone,
        "benchmark": benchmark,
        "order": order,
        "method": method,
        "schedule": schedule,
        "seed": seed,
        "metrics_file": metrics_rel,
        "command": " ".join(cmd_parts),
    }


def build_manifest(exp_dir: Path) -> Dict[str, Any]:
    eval_path = exp_dir / "eval_harness.py"
    eval_sha = sha256_file(eval_path)
    runs: List[Dict[str, Any]] = []

    # =========================================================================
    # Batch B0 (`P1`, ~0.4h): Certified `<24GB` Hardware Cap & Latency Profile
    # =========================================================================
    b0_methods = [
        "inclora_adamw",
        "olora_clean",
        "inflora_clean",
        "codyra",
        "mlora_dense_gpu_oom",
        "vr_whiten_adamw",
    ]
    for meth in b0_methods:
        cid = f"B0_vram24g_cert__llama3_1_8b__{meth}"
        runs.append(
            make_run(
                cid=cid,
                batch="B0_vram24g_cert",
                tier="probe",
                backbone="llama3_1_8b",
                benchmark="trace",
                order="order_trace",
                method=meth,
                seed=42,
                micro_bs=2,
                mode="vram24g_cert",
                extra_args="--grad-checkpointing",
            )
        )

    # =========================================================================
    # Batch B1 (`P1`, ~19.8h): `Llama-3.1-8B` on Native `Standard CL` (O1-O3) & `15-Task` (O4-O6)
    # =========================================================================
    b1_core_methods = [
        ("inclora_adamw", "const", "main"),
        ("loraplus_adamw", "const", "main"),
        ("ewclora_clean", "const", "main"),
        ("olora_clean", "const", "main"),
        ("inflora_clean", "const", "main"),
        ("slao", "const", "main"),
        ("codyra", "const", "main"),
        ("inclora_muon", "const", "main"),
        ("inclora_muon", "tdecay", "ablation"),
        ("hard_null_adamw", "const", "ablation"),
        ("iso_fd_adamw", "const", "ablation"),
        ("vr_sketch_mlora_qr", "const", "ablation"),
        ("vr_tslora", "const", "ablation"),
        ("vr_whiten_adamw", "const", "main"),
    ]

    # 1A. Standard CL (Orders 1-3 x seed 42, 1k/task aligned) + Orig bug-audit baselines + MTL
    for meth, sched, tier in b1_core_methods:
        for ord_name in ("order_1", "order_2", "order_3"):
            sfx = "" if sched == "const" else f"__{sched}"
            cid = f"B1_std_long_8b__llama3_1_8b__std_cl__{meth}{sfx}__{ord_name}"
            ev_std = "--eval-mode full_matrix" if ord_name == "order_1" else ""
            runs.append(make_run(cid, "B1_std_long_8b", tier, "llama3_1_8b", "std_cl", ord_name, meth, seed=42, schedule=sched, micro_bs=8, extra_args=ev_std))

    for bug_meth in ("olora_orig", "inflora_orig"):
        for ord_name in ("order_1", "order_2", "order_3"):
            cid = f"B1_std_long_8b__llama3_1_8b__std_cl__{bug_meth}__{ord_name}"
            extra_bug = "--olora-l2 0.1" if bug_meth == "olora_orig" else ""
            runs.append(make_run(cid, "B1_std_long_8b", "ablation", "llama3_1_8b", "std_cl", ord_name, bug_meth, seed=42, micro_bs=8, extra_args=extra_bug))

    runs.append(make_run("B1_std_long_8b__llama3_1_8b__std_cl__mtl_adamw__order_1", "B1_std_long_8b", "main", "llama3_1_8b", "std_cl", "order_1", "mtl_adamw", seed=42, micro_bs=8))

    # 1B. 15-Task Long Sequence (Orders 4-6 x seed 42):
    #     Only canonical `order_4` on the 6 Figure-E1a/E5 trajectory methods (+ Dense-Oracle) runs
    #     `--eval-mode full_matrix` (120 evals for trajectory & 15x15 heatmap); `order_5, order_6` and
    #     remaining methods run `--eval-mode diag_last` (29 evals -> 100% identical AA, LA, BWT & Fgt!).
    traj_full_methods = {"vr_whiten_adamw", "iso_fd_adamw", "hard_null_adamw", "inflora_clean", "codyra", "inclora_adamw"}
    for meth, sched, tier in b1_core_methods:
        for ord_name in ("order_4", "order_5", "order_6"):
            sfx = "" if sched == "const" else f"__{sched}"
            cid = f"B1_std_long_8b__llama3_1_8b__long15__{meth}{sfx}__{ord_name}"
            ev_arg = "--eval-mode full_matrix" if (ord_name == "order_4" and sched == "const" and meth in traj_full_methods) else ""
            runs.append(make_run(cid, "B1_std_long_8b", tier, "llama3_1_8b", "long15", ord_name, meth, seed=42, schedule=sched, micro_bs=8, extra_args=ev_arg))

    runs.append(make_run("B1_std_long_8b__llama3_1_8b__long15__mtl_adamw__order_4", "B1_std_long_8b", "main", "llama3_1_8b", "long15", "order_4", "mtl_adamw", seed=42, micro_bs=8))
    runs.append(make_run("B1_std_long_8b__llama3_1_8b__long15__mlora_dense_oracle__order_4", "B1_std_long_8b", "main", "llama3_1_8b", "long15", "order_4", "mlora_dense_oracle", seed=42, micro_bs=8, extra_args="--eval-mode full_matrix"))

    # =========================================================================
    # Batch B2 (`P1`): `Llama-3.1-8B` on `8-Task TRACE` + `MMLU` + `GSM8K` (`seed=42`)
    # =========================================================================
    b2_methods = [
        ("zeroshot_base", "main"),
        ("inclora_adamw", "main"),
        ("loraplus_adamw", "main"),
        ("ewclora_clean", "main"),
        ("olora_clean", "main"),
        ("inflora_clean", "main"),
        ("slao", "main"),
        ("codyra", "main"),
        ("inclora_muon", "main"),
        ("vr_sketch_mlora_qr", "ablation"),
        ("vr_tslora", "ablation"),
        ("hard_null_adamw", "ablation"),
        ("iso_fd_adamw", "ablation"),
        ("vr_whiten_adamw", "main"),
        ("mtl_adamw", "main"),
        ("mlora_dense_oracle", "main"),
    ]
    for meth, tier in b2_methods:
        cid = f"B2_trace_gen_8b__llama3_1_8b__trace__{meth}__seed42"
        runs.append(make_run(cid, "B2_trace_gen_8b", tier, "llama3_1_8b", "trace", "order_trace", meth, seed=42, micro_bs=4))

    # =========================================================================
    # Batch B3 (`P1`): Cross-Family (`Qwen2.5-3B`) & Scale Law (`1B -> 3B -> 8B`)
    # =========================================================================
    qwen_methods = [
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
    for meth in qwen_methods:
        for ord_name in ("order_1", "order_2", "order_3"):
            cid = f"B3_scale_family__qwen2_5_3b__std_cl__{meth}__{ord_name}"
            runs.append(make_run(cid, "B3_scale_family", "main", "qwen2_5_3b", "std_cl", ord_name, meth, seed=42, micro_bs=16))
    for meth in ("inclora_adamw", "inflora_clean", "hard_null_adamw", "iso_fd_adamw", "vr_whiten_adamw"):
        for ord_name in ("order_4", "order_5", "order_6"):
            cid = f"B3_scale_family__qwen2_5_3b__long15__{meth}__{ord_name}"
            runs.append(make_run(cid, "B3_scale_family", "main", "qwen2_5_3b", "long15", ord_name, meth, seed=42, micro_bs=16))
    runs.append(make_run("B3_scale_family__qwen2_5_3b__trace__zeroshot_base__seed42", "B3_scale_family", "main", "qwen2_5_3b", "trace", "order_trace", "zeroshot_base", seed=42, micro_bs=8))
    for meth in qwen_methods:
        cid = f"B3_scale_family__qwen2_5_3b__trace__{meth}__seed42"
        runs.append(make_run(cid, "B3_scale_family", "main", "qwen2_5_3b", "trace", "order_trace", meth, seed=42, micro_bs=8))

    # Llama-3.2-1B scale anchor points (`15-Task O4-O6` + `TRACE seed42`)
    for meth in ("inclora_adamw", "inflora_clean", "hard_null_adamw", "iso_fd_adamw", "vr_whiten_adamw"):
        for ord_name in ("order_4", "order_5", "order_6"):
            cid = f"B3_scale_family__llama3_2_1b__long15__{meth}__{ord_name}"
            runs.append(make_run(cid, "B3_scale_family", "ablation", "llama3_2_1b", "long15", ord_name, meth, seed=42, micro_bs=16))
        cid_t = f"B3_scale_family__llama3_2_1b__trace__{meth}__seed42"
        runs.append(make_run(cid_t, "B3_scale_family", "ablation", "llama3_2_1b", "trace", "order_trace", meth, seed=42, micro_bs=8))

    # =========================================================================
    # Batch B4 (`P1`): Single-Order (`order_4`) Sensitivity (`k`, `r`, `beta0`, `<bos>`)
    #                  & 3-Order `Norm-Matched IncLoRA` De-confounder
    # =========================================================================
    for sk_k in (16, 32, 128, 256):
        cid = f"B4_sens_norm_8b__llama3_1_8b__long15__vr_whiten_k{sk_k}__order_4"
        runs.append(make_run(cid, "B4_sens_norm_8b", "ablation", "llama3_1_8b", "long15", "order_4", "vr_whiten_adamw", seed=42, sketch_k=sk_k, micro_bs=8))

    for lr_r in (4, 16, 32):
        for meth in ("inclora_adamw", "vr_whiten_adamw"):
            cid = f"B4_sens_norm_8b__llama3_1_8b__long15__{meth}_r{lr_r}__order_4"
            runs.append(make_run(cid, "B4_sens_norm_8b", "ablation", "llama3_1_8b", "long15", "order_4", meth, seed=42, lora_r=lr_r, micro_bs=8))

    for b0 in (0.01, 0.20):
        b_str = str(b0).replace(".", "p")
        runs.append(make_run(f"B4_sens_norm_8b__llama3_1_8b__long15__vr_whiten_beta{b_str}__order_4", "B4_sens_norm_8b", "ablation", "llama3_1_8b", "long15", "order_4", "vr_whiten_adamw", seed=42, beta0=b0, micro_bs=8))

    for rob_meth in ("vr_rfd_adamw", "vr_whiten_bos_unclipped"):
        runs.append(make_run(f"B4_sens_norm_8b__llama3_1_8b__long15__{rob_meth}__order_4", "B4_sens_norm_8b", "ablation", "llama3_1_8b", "long15", "order_4", rob_meth, seed=42, micro_bs=8))
        runs.append(make_run(f"B4_sens_norm_8b__llama3_1_8b__trace__{rob_meth}__seed42", "B4_sens_norm_8b", "ablation", "llama3_1_8b", "trace", "order_trace", rob_meth, seed=42, micro_bs=4))

    # Explicit Layerwise Norm-Matched IncLoRA Counterfactual (reads VR-WhitenLoRA telemetry from B1 & B2!)
    for ord_name in ("order_4", "order_5", "order_6"):
        ref_dir = f"results/runs/B1_std_long_8b__llama3_1_8b__long15__vr_whiten_adamw__{ord_name}"
        cid = f"B4_sens_norm_8b__llama3_1_8b__long15__norm_matched_inclora__{ord_name}"
        runs.append(
            make_run(
                cid, "B4_sens_norm_8b", "ablation", "llama3_1_8b", "long15", ord_name,
                "norm_matched_inclora", seed=42, micro_bs=8, extra_args=f"--norm-match-ref-dir {ref_dir}",
            )
        )
    ref_trace = "results/runs/B2_trace_gen_8b__llama3_1_8b__trace__vr_whiten_adamw__seed42"
    runs.append(
        make_run(
            "B4_sens_norm_8b__llama3_1_8b__trace__norm_matched_inclora__seed42",
            "B4_sens_norm_8b", "ablation", "llama3_1_8b", "trace", "order_trace",
            "norm_matched_inclora", seed=42, micro_bs=4, extra_args=f"--norm-match-ref-dir {ref_trace}",
        )
    )

    expected_figs = [
        "../figures/fig_e1_pareto_traj.pdf",
        "../figures/fig_e1_pareto_traj.png",
        "../figures/fig_e2_adamw_ablation_mechanism.pdf",
        "../figures/fig_e2_adamw_ablation_mechanism.png",
        "../figures/fig_e3_spectral_and_norm_deconfound.pdf",
        "../figures/fig_e3_spectral_and_norm_deconfound.png",
        "../figures/fig_e4_drift_and_sensitivity.pdf",
        "../figures/fig_e4_drift_and_sensitivity.png",
        "../figures/fig_e5_task_matrix_diff.pdf",
        "../figures/fig_e5_task_matrix_diff.png",
    ]

    return {
        "project": "exp2_cl_v02_vr_whitenlora",
        "target_hardware": "1x NVIDIA RTX 6000 Ada Generation (48GB)",
        "max_wall_hours_budget": 96.0,
        "evaluator_path": "eval_harness.py",
        "evaluator_sha256": eval_sha,
        "compatible_commits": [
            "stage7b_optA_v1",
            "stage7b_optA_v2",
            "stage7b_optA_v3",
            "stage7b_optA_v4",
        ],
        "derived_artifacts": [
            "results/summary_tables.json",
            "results/tables_markdown.md",
        ],
        "expected_figures": expected_figs,
        "total_runs": len(runs),
        "runs": runs,
    }


def main() -> int:
    exp_dir = Path(__file__).resolve().parent
    manifest = build_manifest(exp_dir)
    out_path = exp_dir / "exp_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    p1_count = sum(1 for r in manifest["runs"] if r["tier"] != "p2_bonus_seeds")
    p2_count = sum(1 for r in manifest["runs"] if r["tier"] == "p2_bonus_seeds")
    print(
        f"Generated {out_path} | total_runs={manifest['total_runs']} (P1={p1_count}, P2={p2_count}) | "
        f"evaluator_sha256={manifest['evaluator_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

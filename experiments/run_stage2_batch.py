#!/usr/bin/env python3
"""
Resumable One-Command Stage 2 Batch Orchestrator (`run_stage2_batch.py`).

Executes `stage2_plan.md` Batches 1 -> 5 (`Q13`..`Q17` + Stanford `6.7` targeted controls)
on `1x NVIDIA RTX 6000 Ada (48GB)` while enforcing 100% protocol, evaluator SHA-256, and LR parity
with the original 207-run Stage 1 codebase:

  - Batch 1 (`Q13`, ~0.10h) : `Llama-3.2-1B` `zeroshot_base` on `TRACE` (`MMLU` + `GSM8K`)
  - Batch 2 (`Q14`, ~0.25h) : Same-session `<24 GiB` `B0` certification (`vram24g_cert`, `micro_bs=2` + `grad_ckpt`)
                              across all 5 non-OOM `Table 4(a)` methods with `A_eff_leaf` step cache + 128-stream thin-SVD ms
  - Batch 3 (`Q15`, ~0.45h) : Offline `run_surrogate_fidelity_diag.py` (`epsilon_t`, `eta_drift`, off-diagonal tail,
                              `N_cal` knee, and 32-layer pre/post-clipping `k`-sweep variance table)
  - Batch 4 (`Q16`, ~3.90h) : `Llama-3.1-8B` `TRACE` sensitivity curves (`kaiming_init`, `c_clip in {0, 1.5, 5.0}`,
                              `beta0 in {0.01, 0.20}` joining canonical `c_clip=3.0, beta0=0.05`)
  - Batch 5 (`Q17`, ~2.90h) : `Llama-3.1-8B` `TRACE` causal mechanism interventions (`vr_diag_only_adamw`,
                              `vr_shuffled_rho_adamw`, `vr_down_only_adamw`) + single-variable `vr_whiten_muon`

Usage on remote GPU server (inside `experiments/`):
  1. Dry-run & manifest/lock verification:
       python3 run_stage2_batch.py --dry-run
  2. Full Batch 1 -> 5 execution with auto-resume & final bundle packaging:
       python3 run_stage2_batch.py --gpu 0
  3. Run selected batch(es) only (e.g. Batches 1, 2, 3 first):
       python3 run_stage2_batch.py --gpu 0 --batches 1,2,3
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional


LOCKED_CANONICAL_LRS: Dict[str, Dict[str, Any]] = {
    "llama3_1_8b__trace__inclora_adamw__const.json": {
        "best_lr": 0.0001,
        "note": "Locked to Stage 1 unified 8B standard AdamW LR=1e-4 across cl_cls and trace.",
    },
    "llama3_1_8b__cl_cls__inclora_adamw__const.json": {
        "best_lr": 0.0001,
        "note": "Locked to Stage 1 unified 8B standard AdamW LR=1e-4.",
    },
    "llama3_2_1b__trace__inclora_adamw__const.json": {
        "best_lr": 0.0002,
        "note": "Locked to Stage 1 calibrated 1B trace AdamW LR=2e-4.",
    },
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_stage2_queue(data_root: str = "data", models_root: str = "models") -> List[Dict[str, Any]]:
    py = sys.executable or "python3"
    items: List[Dict[str, Any]] = []

    def _add_exp(
        batch_num: int,
        batch_tag: str,
        cid: str,
        backbone: str,
        benchmark: str,
        order: str,
        method: str,
        mode: str = "train_eval",
        seed: int = 42,
        lora_r: int = 8,
        sketch_k: int = 64,
        beta0: float = 0.05,
        clip_mult: float = 3.0,
        lr: float = 1e-4,
        micro_bs: int = 4,
        grad_ckpt: bool = False,
        skip_mmlu_mini: bool = True,
    ) -> None:
        rel_out = f"results/runs/{cid}"
        metrics_rel = f"{rel_out}/metrics.json"
        cmd = [
            py,
            "run_experiment.py",
            "--condition-id", cid,
            "--mode", mode,
            "--backbone", backbone,
            "--benchmark", benchmark,
            "--order", order,
            "--method", method,
            "--schedule", "const",
            "--seed", str(seed),
            "--lora-r", str(lora_r),
            "--sketch-k", str(sketch_k),
            "--beta0", str(beta0),
            "--clip-mult", str(clip_mult),
            "--lr", str(lr),
            "--effective-bs", "64",
            "--micro-bs", str(micro_bs),
            "--data-root", data_root,
            "--models-root", models_root,
            "--out-dir", rel_out,
        ]
        if grad_ckpt:
            cmd.append("--grad-checkpointing")
        if skip_mmlu_mini and mode == "train_eval":
            cmd.append("--skip-mmlu-mini-traj")
        items.append(
            {
                "batch_num": batch_num,
                "batch": batch_tag,
                "condition_id": cid,
                "backbone": backbone,
                "benchmark": benchmark,
                "order": order,
                "method": method,
                "mode": mode,
                "seed": seed,
                "beta0": beta0,
                "clip_mult": clip_mult,
                "lr": lr,
                "output_file": metrics_rel,
                "cmd_argv": cmd,
                "command": " ".join(cmd),
            }
        )

    # =========================================================================
    # Batch 1 (`Q13`, ~0.10h): `Llama-3.2-1B` `zeroshot_base` on `TRACE`
    # =========================================================================
    _add_exp(
        batch_num=1,
        batch_tag="S2_B1_zeroshot_1b",
        cid="S2_B1_zeroshot_1b__llama3_2_1b__trace__zeroshot_base__seed42",
        backbone="llama3_2_1b",
        benchmark="trace",
        order="order_trace",
        method="zeroshot_base",
        lr=0.0,
        micro_bs=8,
    )

    # =========================================================================
    # Batch 2 (`Q14`, ~0.25h): Same-session `<24 GiB` `B0` Certification Suite
    # =========================================================================
    for b0_meth in ("inclora_adamw", "olora_clean", "inflora_clean", "codyra", "vr_whiten_adamw"):
        _add_exp(
            batch_num=2,
            batch_tag="S2_B2_vram24g_cert",
            cid=f"S2_B2_vram24g_cert__llama3_1_8b__{b0_meth}",
            backbone="llama3_1_8b",
            benchmark="trace",
            order="order_trace",
            method=b0_meth,
            mode="vram24g_cert",
            lr=1e-4,
            micro_bs=2,
            grad_ckpt=True,
            skip_mmlu_mini=False,
        )

    # =========================================================================
    # Batch 3 (`Q15`, ~0.45h): Offline Surrogate Fidelity & Drift Diagnostics
    # =========================================================================
    diag_out = "results/surrogate_fidelity_diag.json"
    diag_cmd = [
        py,
        "run_surrogate_fidelity_diag.py",
        "--backbone", "llama3_1_8b",
        "--data-root", data_root,
        "--models-root", models_root,
        "--out", diag_out,
    ]
    items.append(
        {
            "batch_num": 3,
            "batch": "S2_B3_surrogate_diag",
            "condition_id": "S2_B3_surrogate_diag__llama3_1_8b",
            "backbone": "llama3_1_8b",
            "benchmark": "trace+long15",
            "order": "order_trace+order_4",
            "method": "surrogate_fidelity_diag",
            "mode": "diagnostic",
            "seed": 42,
            "beta0": 0.05,
            "clip_mult": 3.0,
            "lr": 1e-4,
            "output_file": diag_out,
            "cmd_argv": diag_cmd,
            "command": " ".join(diag_cmd),
        }
    )

    # =========================================================================
    # Batch 4 (`Q16` + Stanford `6.7` Q1, ~3.90h): 8B `TRACE` Sensitivity Curves
    # =========================================================================
    _add_exp(
        batch_num=4,
        batch_tag="S2_B4_sens_trace_8b",
        cid="S2_B4_sens_trace_8b__llama3_1_8b__trace__vr_whiten_kaiming_adamw__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_whiten_kaiming_adamw",
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=4,
        batch_tag="S2_B4_sens_trace_8b",
        cid="S2_B4_sens_trace_8b__llama3_1_8b__trace__vr_whiten_unclipped_adamw__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_whiten_unclipped_adamw",
        clip_mult=0.0,
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=4,
        batch_tag="S2_B4_sens_trace_8b",
        cid="S2_B4_sens_trace_8b__llama3_1_8b__trace__vr_whiten_clip1p5__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_whiten_adamw",
        clip_mult=1.5,
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=4,
        batch_tag="S2_B4_sens_trace_8b",
        cid="S2_B4_sens_trace_8b__llama3_1_8b__trace__vr_whiten_clip5p0__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_whiten_adamw",
        clip_mult=5.0,
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=4,
        batch_tag="S2_B4_sens_trace_8b",
        cid="S2_B4_sens_trace_8b__llama3_1_8b__trace__vr_whiten_beta0p01__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_whiten_adamw",
        beta0=0.01,
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=4,
        batch_tag="S2_B4_sens_trace_8b",
        cid="S2_B4_sens_trace_8b__llama3_1_8b__trace__vr_whiten_beta0p20__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_whiten_adamw",
        beta0=0.20,
        lr=1e-4,
        micro_bs=4,
    )

    # =========================================================================
    # Batch 5 (`Q17` + Stanford `6.7` Q5 + `Q11`, ~2.90h): Causal Interventions + Muon
    # =========================================================================
    _add_exp(
        batch_num=5,
        batch_tag="S2_B5_mech_trace_8b",
        cid="S2_B5_mech_trace_8b__llama3_1_8b__trace__vr_diag_only_adamw__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_diag_only_adamw",
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=5,
        batch_tag="S2_B5_mech_trace_8b",
        cid="S2_B5_mech_trace_8b__llama3_1_8b__trace__vr_shuffled_rho_adamw__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_shuffled_rho_adamw",
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=5,
        batch_tag="S2_B5_mech_trace_8b",
        cid="S2_B5_mech_trace_8b__llama3_1_8b__trace__vr_down_only_adamw__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_down_only_adamw",
        lr=1e-4,
        micro_bs=4,
    )
    _add_exp(
        batch_num=5,
        batch_tag="S2_B5_mech_trace_8b",
        cid="S2_B5_mech_trace_8b__llama3_1_8b__trace__vr_whiten_muon__seed42",
        backbone="llama3_1_8b",
        benchmark="trace",
        order="order_trace",
        method="vr_whiten_muon",
        lr=-1.0,  # Calibrates on Tasks 1-2 IID Val over MUON_LR_GRID=[5e-4, 1e-3, 3e-3]
        micro_bs=4,
    )

    return items


def is_valid_completed_output(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not doc:
            return False
        for v in doc.values():
            if isinstance(v, float) and not math.isfinite(v):
                return False
        return True
    except Exception:
        return False


def verify_and_prepare_env(exp_dir: Path, results_dir: Path) -> Dict[str, Any]:
    eval_path = exp_dir / "eval_harness.py"
    actual_sha = sha256_file(eval_path)
    orig_manifest = exp_dir / "exp_manifest.json"
    if orig_manifest.is_file():
        expected_sha = str(json.loads(orig_manifest.read_text(encoding="utf-8")).get("evaluator_sha256", "")).strip()
        if expected_sha and expected_sha.lower() != actual_sha.lower():
            raise RuntimeError(
                f"[FAIRNESS_LOCK_ERROR] eval_harness.py SHA-256 mismatch! expected={expected_sha}, actual={actual_sha}"
            )

    calib_dir = results_dir / "lr_calibrations"
    calib_dir.mkdir(parents=True, exist_ok=True)
    for fname, payload in LOCKED_CANONICAL_LRS.items():
        fpath = calib_dir / fname
        if not fpath.is_file():
            fpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    info: Dict[str, Any] = {
        "checked_at_utc": utc_now_iso(),
        "python": sys.version.split()[0],
        "evaluator_sha256": actual_sha,
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["total_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:
        info["torch_probe_error"] = str(exc)

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "stage2_env_fingerprint.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def pack_stage2_bundle(exp_dir: Path, results_dir: Path) -> Path:
    bundle_path = results_dir / "stage2_results_bundle.tar.gz"
    include_paths: List[Path] = []
    runs_dir = results_dir / "runs"
    if runs_dir.is_dir():
        for run_d in sorted(runs_dir.glob("S2_*")):
            for f in sorted(run_d.rglob("*")):
                if f.is_file() and not f.name.endswith(".pt") and not f.name.endswith(".tmp"):
                    include_paths.append(f)
    for extra_rel in (
        "surrogate_fidelity_diag.json",
        "stage2_env_fingerprint.json",
        "stage2_ledger.jsonl",
        "stage2_progress.json",
    ):
        p = results_dir / extra_rel
        if p.is_file():
            include_paths.append(p)
    calib_dir = results_dir / "lr_calibrations"
    if calib_dir.is_dir():
        for cf in sorted(calib_dir.glob("*vr_whiten_muon*.json")):
            include_paths.append(cf)

    with tarfile.open(bundle_path, "w:gz") as tf:
        for p in include_paths:
            arcname = p.relative_to(exp_dir).as_posix()
            tf.add(str(p), arcname=arcname)
    size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 3) if bundle_path.is_file() else 0.0
    print(f"[Stage2 Bundle] Packed {len(include_paths)} files -> {bundle_path} ({size_mb:.3f} MB)", flush=True)
    return bundle_path


def write_stage2_progress(progress_path: Path, queue_items: List[Dict[str, Any]], exp_dir: Path) -> Dict[str, Any]:
    completed = []
    pending = []
    for it in queue_items:
        out_p = exp_dir / str(it["output_file"])
        if is_valid_completed_output(out_p):
            completed.append(it["condition_id"])
        else:
            pending.append(it["condition_id"])
    snap = {
        "updated_at_utc": utc_now_iso(),
        "total_items": len(queue_items),
        "completed_count": len(completed),
        "pending_count": len(pending),
        "completed_ids": completed,
        "pending_ids": pending,
    }
    tmp = progress_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, progress_path)
    return snap


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 2 Resumable Batch Runner (`Batches 1..5`).")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES slot (e.g. '0').")
    ap.add_argument("--batches", default="1,2,3,4,5", help="Comma-separated batch numbers to execute.")
    ap.add_argument("--only", action="append", default=[], help="Execute only specific condition_id(s).")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--models-root", default="models")
    ap.add_argument("--dry-run", action="store_true", help="Verify lock, write stage2_manifest.json, and print queue.")
    ap.add_argument("--force", action="store_true", help="Re-run even if valid output JSON already exists.")
    ap.add_argument("--pack-only", action="store_true", help="Only package existing Stage 2 outputs into tar.gz.")
    args = ap.parse_args(argv)

    exp_dir = Path(__file__).resolve().parent
    results_dir = exp_dir / "results"
    log_dir = results_dir / "logs"
    ledger_path = results_dir / "stage2_ledger.jsonl"
    progress_path = results_dir / "stage2_progress.json"

    env_info = verify_and_prepare_env(exp_dir, results_dir)
    queue_items = build_stage2_queue(data_root=args.data_root, models_root=args.models_root)

    manifest_doc = {
        "project": "exp2_cl_v02_vr_whitenlora_stage2",
        "target_hardware": "1x NVIDIA RTX 6000 Ada Generation (48GB)",
        "evaluator_path": "eval_harness.py",
        "evaluator_sha256": env_info["evaluator_sha256"],
        "total_runs": len(queue_items),
        "runs": [
            {
                "condition_id": it["condition_id"],
                "batch": it["batch"],
                "batch_num": it["batch_num"],
                "backbone": it["backbone"],
                "benchmark": it["benchmark"],
                "order": it["order"],
                "method": it["method"],
                "seed": it["seed"],
                "metrics_file": it["output_file"],
                "command": it["command"],
            }
            for it in queue_items
        ],
    }
    (exp_dir / "stage2_manifest.json").write_text(
        json.dumps(manifest_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.pack_only:
        pack_stage2_bundle(exp_dir, results_dir)
        return 0

    selected_batches = {int(x.strip()) for x in args.batches.split(",") if x.strip()}
    only_set = set(args.only or ())
    filtered = [
        it
        for it in queue_items
        if it["batch_num"] in selected_batches and (not only_set or it["condition_id"] in only_set)
    ]

    snap0 = write_stage2_progress(progress_path, queue_items, exp_dir)
    print(
        f"=== VR-WhitenLoRA Stage 2 Queue | evaluator_sha256={env_info['evaluator_sha256'][:12]}... | "
        f"selected={len(filtered)}/{len(queue_items)} | already_done={snap0['completed_count']} ===",
        flush=True,
    )
    for idx, it in enumerate(filtered, start=1):
        done = is_valid_completed_output(exp_dir / str(it["output_file"]))
        status_str = "DONE" if done else "PENDING"
        print(f"  [{idx:02d}/{len(filtered):02d}] [B{it['batch_num']}:{status_str:7s}] {it['condition_id']}", flush=True)

    if args.dry_run:
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    failures: List[str] = []

    for idx, it in enumerate(filtered, start=1):
        cid = str(it["condition_id"])
        out_file = exp_dir / str(it["output_file"])
        if not args.force and is_valid_completed_output(out_file):
            print(f"[Skip Completed {idx}/{len(filtered)}] {cid}", flush=True)
            continue

        log_path = log_dir / f"{cid}.log"
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        if args.gpu != "":
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

        t_start = time.monotonic()
        started_iso = utc_now_iso()
        with ledger_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps({"condition_id": cid, "status": "started", "timestamp": started_iso}) + "\n")

        print(f"\n>>> [Launching {idx}/{len(filtered)} | Batch {it['batch_num']}] {cid}", flush=True)
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write(f"\n=== [Stage2 Start {started_iso}] {it['command']} ===\n")
            logf.flush()
            proc = subprocess.Popen(
                it["cmd_argv"],
                cwd=str(exp_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()
            ret = proc.wait()

        wall_s = round(time.monotonic() - t_start, 2)
        ok = (ret == 0) and is_valid_completed_output(out_file)
        status = "completed" if ok else "failed"
        with ledger_path.open("a", encoding="utf-8") as lf:
            lf.write(
                json.dumps(
                    {
                        "condition_id": cid,
                        "batch_num": it["batch_num"],
                        "status": status,
                        "exit_code": ret,
                        "wall_sec": wall_s,
                        "output_file": it["output_file"],
                        "timestamp": utc_now_iso(),
                    }
                )
                + "\n"
            )
        write_stage2_progress(progress_path, queue_items, exp_dir)
        if not ok:
            print(f"!!! [FAILED] {cid} (exit={ret}, wall={wall_s:.1f}s) — see {log_path}", flush=True)
            failures.append(cid)
        else:
            print(f"<<< [COMPLETED] {cid} ({wall_s:.1f}s)", flush=True)

    pack_stage2_bundle(exp_dir, results_dir)
    if failures:
        print(f"\n[Stage2 Summary] Partial failure on {len(failures)} item(s): {failures}", file=sys.stderr, flush=True)
        return 2
    print("\n[Stage2 Summary] ALL SELECTED STAGE 2 ITEMS COMPLETED & BUNDLED CLEANLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

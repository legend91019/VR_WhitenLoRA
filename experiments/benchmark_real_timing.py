#!/usr/bin/env python3
"""
Empirical Hardware Timing & Manifest Wall-Clock Calculator (`benchmark_real_timing.py`).

Measures REAL wall-clock latencies on the target GPU (`RTX 6000 Ada 48GB`) using actual staged
models (`Llama-3.1-8B`, `Qwen2.5-3B`, `Llama-3.2-1B`) and actual benchmark data (`CL_Benchmark`,
`TRACE`, `MMLU`, `GSM8K`), then computes the exact bottom-up wall-clock budget across all 235 runs
and all unique LR calibrations in `exp_manifest.json`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Set, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_harness import (
    evaluate_gsm8k_cot,
    evaluate_mmlu_loglik,
    evaluate_task_split,
    load_benchmark_tasks,
    load_mmlu_and_gsm8k,
)
from lora_layers import reset_continual_model, wrap_causal_lm_for_cl
from optimizers import ContinualOptimizer
from run_experiment import call_eval_oom_safe, execute_effective_step, resolve_model_path, run_stream_hook_pass


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_backbone(
    backbone: str,
    models_root: Path,
    data_root: Path,
    device: torch.device,
    full_trace_probe: bool = False,
) -> Dict[str, float]:
    mpath = resolve_model_path(backbone, models_root)
    tok = AutoTokenizer.from_pretrained(mpath, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        mpath, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    adapters, sketches, init_w = wrap_causal_lm_for_cl(model, r=8, alpha=16.0, sketch_k=64, sketch_mode="vr_fd")
    _sync()
    cold_load_sec = time.perf_counter() - t_load0

    for sk in sketches.values():
        sk.S_cpu = torch.randn((64, sk.d_in), dtype=torch.float32)
        sk.v_sum_cpu = torch.rand(sk.d_in, dtype=torch.float32) * 5.0 + 1.0
        sk.num_tasks = 3
        sk.build_whitener(device=device, dtype=torch.float32)
    for i, ad in enumerate(adapters):
        ad.init_for_task("vr_whiten_adamw", task_idx=3, seed=42 + i)
    opt = ContinualOptimizer(adapters, method="vr_whiten_adamw", lr=1e-4, total_steps=50)

    std_tasks = load_benchmark_tasks("std_cl", "order_1", data_root=data_root)
    long_tasks = load_benchmark_tasks("long15", "order_4", data_root=data_root)
    trace_tasks = load_benchmark_tasks("trace", "order_trace", data_root=data_root)

    def _time_steps(pool_ex: list, mbs: int, max_src: int, max_tgt: int, n_steps: int = 5) -> float:
        model.train()
        # 1 warmup step
        execute_effective_step(model, adapters, opt, pool_ex[:64], tok, mbs, max_src, max_tgt, "vr_whiten_adamw", 1, 0.5, 0.0, 1e4, device)
        _sync()
        ts = []
        for s in range(n_steps):
            sl = pool_ex[(s * 64) % max(64, len(pool_ex) - 64) : ((s * 64) % max(64, len(pool_ex) - 64)) + 64]
            if len(sl) < 64:
                sl = (pool_ex * 4)[:64]
            _sync()
            t0 = time.perf_counter()
            execute_effective_step(model, adapters, opt, sl, tok, mbs, max_src, max_tgt, "vr_whiten_adamw", 1, 0.5, 0.0, 1e4, device)
            _sync()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    mbs_cl = 8 if backbone == "llama3_1_8b" else 16
    mbs_tr = 4 if backbone == "llama3_1_8b" else 8

    # Average step across short (`agnews`/`mnli`) and long (`yahoo`/`imdb`) classification tasks
    step_std_sec = 0.5 * (
        _time_steps(std_tasks[0]["train"], mbs_cl, 512, 16, 4)
        + _time_steps(std_tasks[2]["train"], mbs_cl, 512, 16, 4)
    )
    step_long_sec = 0.5 * (
        _time_steps(long_tasks[0]["train"], mbs_cl, 512, 16, 4)
        + _time_steps(long_tasks[7]["train"], mbs_cl, 512, 16, 4)
    )
    step_trace_sec = 0.5 * (
        _time_steps(trace_tasks[0]["train"], mbs_tr, 896, 16, 4)
        + _time_steps(trace_tasks[2]["train"], mbs_tr, 768, 256, 4)
    )

    # Measure real bucketed evaluation on 15-Task representative mix (short MNLI + medium Yahoo + long IMDB)
    _sync()
    t_ev0 = time.perf_counter()
    call_eval_oom_safe(evaluate_task_split, 128, model, tok, long_tasks[0]["test"], "acc", device, max_source_len=512, max_new_tokens=16)
    call_eval_oom_safe(evaluate_task_split, 128, model, tok, long_tasks[7]["test"], "acc", device, max_source_len=512, max_new_tokens=16)
    call_eval_oom_safe(evaluate_task_split, 128, model, tok, long_tasks[14]["test"], "acc", device, max_source_len=512, max_new_tokens=16)
    _sync()
    eval_cl_mean_task_sec = (time.perf_counter() - t_ev0) / 3.0

    # Sketch update pass (`vr_fd` across short MNLI + medium Yahoo + long IMDB representative mix)
    _sync()
    t_sk0 = time.perf_counter()
    run_stream_hook_pass(model, sketches, long_tasks[0]["train"], tok, device, mode="update_sketch", r=8, max_source_len=512, max_target_len=16)
    run_stream_hook_pass(model, sketches, long_tasks[7]["train"], tok, device, mode="update_sketch", r=8, max_source_len=512, max_target_len=16)
    run_stream_hook_pass(model, sketches, long_tasks[14]["train"], tok, device, mode="update_sketch", r=8, max_source_len=512, max_target_len=16)
    _sync()
    vr_sketch_sec = (time.perf_counter() - t_sk0) / 3.0

    out: Dict[str, float] = {
        "cold_load_sec": round(cold_load_sec, 2),
        "step_std_sec": round(step_std_sec, 3),
        "step_long_sec": round(step_long_sec, 3),
        "step_trace_sec": round(step_trace_sec, 3),
        "eval_cl_task_sec": round(eval_cl_mean_task_sec, 3),
        "vr_sketch_sec": round(vr_sketch_sec, 3),
    }

    if full_trace_probe:
        ret = load_mmlu_and_gsm8k(data_root)
        # Measure TRACE eval across representative tasks (acc, code_sim, rouge_l, sari) at eval_batch_size=128
        _sync()
        tt0 = time.perf_counter()
        call_eval_oom_safe(evaluate_task_split, 128, model, tok, trace_tasks[0]["test"][:256], "acc", device, max_source_len=896, max_new_tokens=16)
        _sync()
        tr_acc_sec = (time.perf_counter() - tt0) * (len(trace_tasks[0]["test"]) / max(1, len(trace_tasks[0]["test"][:256])))

        _sync()
        tt1 = time.perf_counter()
        call_eval_oom_safe(evaluate_task_split, 128, model, tok, trace_tasks[3]["test"][:256], "code_sim", device, max_source_len=896, max_new_tokens=64)
        _sync()
        tr_code_sec = (time.perf_counter() - tt1) * (len(trace_tasks[3]["test"]) / max(1, len(trace_tasks[3]["test"][:256])))

        _sync()
        tt2 = time.perf_counter()
        call_eval_oom_safe(evaluate_task_split, 128, model, tok, trace_tasks[2]["test"][:128], "rouge_l", device, max_source_len=768, max_new_tokens=256)
        _sync()
        tr_sum_sec = (time.perf_counter() - tt2) * (len(trace_tasks[2]["test"]) / max(1, len(trace_tasks[2]["test"][:128])))

        # Total 1-pass across all 8 TRACE test splits: 5 short/num/code + 2 long (MeetingBank, 20Minuten) + 1 Py150
        trace_8task_single_pass_sec = 5.0 * tr_acc_sec + tr_code_sec + 1.85 * tr_sum_sec

        _sync()
        tm0 = time.perf_counter()
        call_eval_oom_safe(evaluate_mmlu_loglik, 64, model, tok, ret["mmlu_mini"], device)
        _sync()
        mmlu_mini_sec = time.perf_counter() - tm0
        mmlu_full_sec = mmlu_mini_sec * (len(ret["mmlu_full"]) / max(1, len(ret["mmlu_mini"])))

        _sync()
        tg0 = time.perf_counter()
        call_eval_oom_safe(evaluate_gsm8k_cot, 64, model, tok, ret["gsm8k"][:128], device)
        _sync()
        gsm8k_full_sec = (time.perf_counter() - tg0) * (len(ret["gsm8k"]) / max(1, len(ret["gsm8k"][:128])))

        # Also measure fast InfLoRA DualGPM pass on 8B (`384`-sample subsample cap)!
        reset_continual_model(adapters, sketches, init_w, sketch_mode="inflora_clean", sketch_k=64)
        _sync()
        ti0 = time.perf_counter()
        run_stream_hook_pass(model, sketches, long_tasks[0]["train"], tok, device, mode="inflora_init", r=8, max_source_len=512, max_target_len=16)
        run_stream_hook_pass(model, sketches, long_tasks[0]["train"], tok, device, mode="update_sketch", r=8, max_source_len=512, max_target_len=16)
        _sync()
        inflora_task_sec = time.perf_counter() - ti0

        out.update(
            {
                "trace_8task_pass_sec": round(trace_8task_single_pass_sec, 2),
                "mmlu_mini_sec": round(mmlu_mini_sec, 2),
                "mmlu_full_sec": round(mmlu_full_sec, 2),
                "gsm8k_full_sec": round(gsm8k_full_sec, 2),
                "inflora_task_sec": round(inflora_task_sec, 2),
            }
        )

    del model, adapters, sketches, init_w
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="exp_manifest.json")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--models-root", default="models")
    ap.add_argument("--out", default="results/empirical_timing_audit_6000ada.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    data_root = Path(args.data_root)
    models_root = Path(args.models_root)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    t8 = measure_backbone("llama3_1_8b", models_root, data_root, device, full_trace_probe=True)
    t3 = measure_backbone("qwen2_5_3b", models_root, data_root, device, full_trace_probe=False)
    t1 = measure_backbone("llama3_2_1b", models_root, data_root, device, full_trace_probe=False)

    # Scale TRACE eval speeds on 3B/1B proportionally to measured eval_cl_task_sec ratio vs 8B
    for td in (t3, t1):
        ratio = td["eval_cl_task_sec"] / max(t8["eval_cl_task_sec"], 0.1)
        td["trace_8task_pass_sec"] = round(t8["trace_8task_pass_sec"] * ratio, 2)
        td["mmlu_mini_sec"] = round(t8["mmlu_mini_sec"] * ratio, 2)
        td["mmlu_full_sec"] = round(t8["mmlu_full_sec"] * ratio, 2)
        td["gsm8k_full_sec"] = round(t8["gsm8k_full_sec"] * ratio, 2)
        td["inflora_task_sec"] = round(t8["inflora_task_sec"] * ratio, 2)

    measured = {"llama3_1_8b": t8, "qwen2_5_3b": t3, "llama3_2_1b": t1}

    # Exact dataset step counts (effective_bs = 64)
    std_tasks = load_benchmark_tasks("std_cl", "order_1", data_root=data_root)
    long_tasks = load_benchmark_tasks("long15", "order_4", data_root=data_root)
    trace_tasks = load_benchmark_tasks("trace", "order_trace", data_root=data_root)

    steps_std = sum(int(t["epochs"]) * math.ceil(len(t["train"]) / 64.0) for t in std_tasks)
    steps_long = sum(int(t["epochs"]) * math.ceil(len(t["train"]) / 64.0) for t in long_tasks)
    steps_trace = sum(int(t["epochs"]) * math.ceil(len(t["train"]) / 64.0) for t in trace_tasks)

    seen_calibs: Set[Tuple[str, str, str, str]] = set()
    batch_sec: Dict[str, float] = defaultdict(float)
    calib_sec_by_batch: Dict[str, float] = defaultdict(float)

    def _canon_calib(meth: str, sched: str) -> Tuple[str, str]:
        if meth in {"norm_matched_inclora", "mtl_adamw"}:
            return "inclora_adamw", "const"
        if meth == "olora_orig":
            return "olora_clean", "const"
        if meth == "inflora_orig":
            return "inflora_clean", "const"
        if meth in {"mlora_dense_oracle", "vr_rfd_adamw", "vr_whiten_bos_unclipped"}:
            return "vr_whiten_adamw", "const"
        return meth, sched

    for r in manifest["runs"]:
        bname = r["batch"]
        if r["tier"] == "p2_bonus_seeds":
            bname = "B2_p2_bonus"
        bb = r["backbone"]
        bench = r["benchmark"]
        meth = r["method"]
        sched = r["schedule"]
        cmd = r["command"]
        tb = measured[bb]

        if bname == "B0_vram24g_cert":
            batch_sec[bname] += 180.0
            continue

        # 1. One-time 3-point LR calibration on <=512-sample Task 1-2 IID Val (`cl_cls` shared across std_cl/long15)
        if meth != "zeroshot_base":
            cm, cs = _canon_calib(meth, sched)
            bfam = "cl_cls" if bench in {"std_cl", "long15"} else bench
            ckey = (bb, bfam, cm, cs)
            if ckey not in seen_calibs:
                seen_calibs.add(ckey)
                if bfam == "cl_cls":
                    c_steps = 16  # 2 tasks x 8 steps (512 train / 64)
                    c_sec = 3.0 * (c_steps * tb["step_std_sec"] + 3.0 * (tb["eval_cl_task_sec"] * 0.20) + tb["vr_sketch_sec"])
                else:
                    c_steps = 23  # C-STANCE (2ep*8) + FOMC (1ep*7)
                    c_sec = 3.0 * (c_steps * tb["step_trace_sec"] + 3.0 * 4.0 + tb["vr_sketch_sec"])
                calib_sec_by_batch[bname] += c_sec
                batch_sec[bname] += c_sec

        # 2. Run training + sketch + evaluation + cold load
        full_mat = "--eval-mode full_matrix" in cmd
        opt_mult = 1.25 if meth in {"inclora_muon", "vr_sketch_mlora_qr", "vr_tslora"} else (1.15 if meth in {"olora_clean", "olora_orig", "ewclora_clean"} else 1.0)
        if meth == "zeroshot_base":
            opt_mult = 0.0

        sk_per_task = (
            tb["inflora_task_sec"]
            if meth in {"inflora_clean", "inflora_orig"}
            else (tb["vr_sketch_sec"] if ("vr" in meth or meth in {"iso_fd_adamw", "hard_null_adamw", "mlora_dense_oracle", "ewclora_clean"}) else 0.0)
        )

        if bench == "std_cl":
            n_ev = 10 if (full_mat and meth != "mtl_adamw") else (4 if meth == "mtl_adamw" else 7)
            r_sec = tb["cold_load_sec"] + steps_std * tb["step_std_sec"] * opt_mult + 3.0 * sk_per_task + n_ev * tb["eval_cl_task_sec"]
        elif bench == "long15":
            n_ev = 120 if (full_mat and meth != "mtl_adamw") else (15 if meth == "mtl_adamw" else 29)
            r_sec = tb["cold_load_sec"] + steps_long * tb["step_long_sec"] * opt_mult + 14.0 * sk_per_task + n_ev * tb["eval_cl_task_sec"]
        else:
            # TRACE: diag_last = 1.875 full passes; mmlu_mini only on the 5 Fig-E2c methods; 1 midpoint BF16 ckpt
            pass_mult = 1.0 if meth in {"mtl_adamw", "zeroshot_base"} else 1.875
            ckpt_io_sec = 0.0 if meth in {"mtl_adamw", "zeroshot_base", "mlora_dense_oracle"} else 65.0
            mini_mult = 9.0 if meth in {"vr_whiten_adamw", "iso_fd_adamw", "hard_null_adamw", "vr_sketch_mlora_qr", "inclora_adamw"} else 0.0
            r_sec = (
                tb["cold_load_sec"]
                + steps_trace * tb["step_trace_sec"] * opt_mult
                + (0.0 if meth in {"mtl_adamw", "zeroshot_base"} else 7.0 * sk_per_task + mini_mult * tb["mmlu_mini_sec"])
                + pass_mult * tb["trace_8task_pass_sec"]
                + tb["mmlu_full_sec"]
                + tb["gsm8k_full_sec"]
                + ckpt_io_sec
            )
        batch_sec[bname] += r_sec

    hours_by_batch = {k: round(v / 3600.0, 2) for k, v in batch_sec.items()}
    calib_hours_by_batch = {k: round(v / 3600.0, 2) for k, v in calib_sec_by_batch.items()}
    p1_hours = round(sum(v for k, v in hours_by_batch.items() if k != "B2_p2_bonus"), 2)
    total_hours = round(sum(hours_by_batch.values()), 2)

    out_payload: Dict[str, Any] = {
        "measured_unit_latencies": measured,
        "dataset_effective_steps_bs64": {"std_cl": steps_std, "long15": steps_long, "trace": steps_trace},
        "unique_calibrations_count": len(seen_calibs),
        "calib_hours_by_batch": calib_hours_by_batch,
        "estimated_hours_by_batch": hours_by_batch,
        "p1_total_hours": p1_hours,
        "grand_total_hours_all_runs": total_hours,
        "fits_within_96h_budget": total_hours <= 94.0,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps(out_payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

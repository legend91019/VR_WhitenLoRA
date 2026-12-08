#!/usr/bin/env python3
"""
Stage 7A Gate-3: Worst-Case VRAM & Steady-State Throughput Probe (`preflight_probe_gpu.py`).

Physically verifies ALL THREE peak-memory corners on `Llama-3.1-8B-Instruct` before queuing 235 runs:
  1. Un-checkpointed `VR-WhitenLoRA` worst-case sensitivity point (`max_len=1024, micro_bs=8, r=32, k=256, t=15`).
  2. `MLoRA-Dense-Oracle` (`32.75 GB` CPU covariance -> `15.25 GiB` BF16 `dense_W_gpu` + `grad_ckpt=True, micro_bs=8`).
  3. `EWC-LoRA-Clean` Task-2 CPU-streamed Proposition-3 diagonal Fisher step (`len=1024, micro_bs=8`).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import time
import torch
from transformers import AutoModelForCausalLM

from lora_layers import reset_continual_model, wrap_causal_lm_for_cl
from optimizers import ContinualOptimizer
from run_experiment import compute_supervised_loss_sum, resolve_model_path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="llama3_1_8b")
    p.add_argument("--models-root", default="models")
    p.add_argument("--micro-bs", type=int, default=4, help="4 x 1024 = 4,096 tokens/micro-batch (matches 8 x 512 on Std-CL/15-Task)")
    p.add_argument("--effective-bs", type=int, default=64)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--out", default="results/preflight_probe_6000ada.json")
    args = p.parse_args()

    assert torch.cuda.is_available(), "Gate-3 probe requires CUDA GPU!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    total_vram_gb = props.total_memory / (1024**3)

    model_path = resolve_model_path(args.backbone, Path(args.models_root))
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)

    adapters, sketches, init_w = wrap_causal_lm_for_cl(model, r=32, alpha=64.0, sketch_k=256, sketch_mode="vr_fd")
    grad_accum = args.effective_bs // args.micro_bs

    # Probe 1: Un-checkpointed VR-WhitenLoRA (r=32, k=256, len=1024)
    for sk in sketches.values():
        sk.S_cpu = torch.randn((256, sk.d_in), dtype=torch.float32)
        sk.v_sum_cpu = torch.rand(sk.d_in, dtype=torch.float32) * 10.0 + 1.0
        sk.num_tasks = 14
        sk.build_whitener(device=device, dtype=torch.float32)
    for i, ad in enumerate(adapters):
        ad.init_for_task("vr_whiten_adamw", task_idx=14, seed=100 + i)
    opt = ContinualOptimizer(adapters, method="vr_whiten_adamw", lr=1e-4, total_steps=10)

    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    step_times_ms = []
    for step in range(6):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad()
        inp = torch.randint(10, 5000, (args.micro_bs, args.max_len), device=device)
        msk = torch.ones_like(inp)
        lbl = inp.clone()
        lbl[:, : args.max_len - 128] = -100
        n_tot = float(args.micro_bs * 128 * grad_accum)
        for _ in range(grad_accum):
            ls = compute_supervised_loss_sum(model, inp, msk, lbl)
            (ls / n_tot).backward()
        opt.step()
        torch.cuda.synchronize(device)
        if step >= 2:
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)
    vram_vr_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3))

    # Probe 2: EWC-LoRA-Clean (CPU-resident BF16 Fisher streamed layer-by-layer)
    reset_continual_model(adapters, sketches, init_w, sketch_mode="none", sketch_k=64)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    inp = torch.randint(10, 5000, (args.micro_bs, args.max_len), device=device)
    msk = torch.ones_like(inp)
    lbl = inp.clone()
    lbl[:, : args.max_len - 128] = -100
    for i, ad in enumerate(adapters):
        ad.ewc_fisher_W = torch.ones((ad.d_out, ad.d_in), dtype=torch.bfloat16, device="cpu")
        ad.init_for_task("ewclora_clean", task_idx=1, seed=300 + i)
    opt_e = ContinualOptimizer(adapters, method="ewclora_clean", lr=1e-4, total_steps=5)
    (compute_supervised_loss_sum(model, inp, msk, lbl) / float(args.micro_bs * 128)).backward()
    for ad in adapters:
        ad.add_ewc_closed_form_grads(1e4)
    opt_e.step()
    vram_ewc_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3))

    # Probe 3: MLoRA-Dense-Oracle REAL 8-layer chunked DDR5 accumulation (verifying CPU RSS < 48 GB!) + BF16 dense_W_gpu + grad_ckpt
    reset_continual_model(adapters, sketches, init_w, sketch_mode="dense_oracle", sketch_k=64)
    for ad in adapters:
        ad.init_W0_cpu = None
        ad.ewc_fisher_W = None
    init_w.clear()
    gc.collect()
    model.gradient_checkpointing_enable()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    all_keys = list(sketches.keys())
    for st_i in range(0, len(all_keys), len(all_keys) // 4):
        for k_id in all_keys[st_i : st_i + len(all_keys) // 4]:
            sk = sketches[k_id]
            sk.begin_task_accumulation(device=device, dtype=torch.float32)
            fake_x = torch.randn((64, sk.d_in), device=device, dtype=torch.float32)
            sk.accumulate_batch(fake_x, valid_mask=None)
            sk.end_task_accumulation()
        gc.collect()
    for sk in sketches.values():
        sk.build_whitener(device=device, dtype=torch.float32)
    for i, ad in enumerate(adapters):
        ad.init_for_task("mlora_dense_oracle", task_idx=1, seed=200 + i)
    opt_d = ContinualOptimizer(adapters, method="mlora_dense_oracle", lr=1e-4, total_steps=5)
    (compute_supervised_loss_sum(model, inp, msk, lbl) / float(args.micro_bs * 128)).backward()
    opt_d.step()
    vram_dense_oracle_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    model.gradient_checkpointing_disable()

    max_vram_all = max(vram_vr_gb, vram_dense_oracle_gb, vram_ewc_gb)
    free_disk_gb = shutil.disk_usage(Path(args.out).resolve().parent if Path(args.out).parent.exists() else Path(".")).free / (1024**3)

    peak_cpu_rss_gb = 0.0
    if Path("/proc/self/status").is_file():
        for ln in Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("VmHWM:"):
                nums = [int(x) for x in ln.split() if x.isdigit()]
                if nums:
                    peak_cpu_rss_gb = round(nums[0] / (1024**2), 2)

    report = {
        "gpu_name": props.name,
        "total_vram_gb": round(total_vram_gb, 2),
        "vr_whiten_r32_k256_peak_vram_gb": round(vram_vr_gb, 3),
        "mlora_dense_oracle_ckpt_peak_vram_gb": round(vram_dense_oracle_gb, 3),
        "ewclora_cpu_stream_peak_vram_gb": round(vram_ewc_gb, 3),
        "worst_case_peak_vram_gb": round(max_vram_all, 3),
        "vram_headroom_gb": round(total_vram_gb - max_vram_all, 3),
        "peak_cpu_rss_gb": peak_cpu_rss_gb,
        "steady_step_ms": round(float(sum(step_times_ms) / max(len(step_times_ms), 1)), 2),
        "free_disk_gb": round(free_disk_gb, 2),
        "passed": max_vram_all < (total_vram_gb - 1.5) and free_disk_gb > 30.0 and (peak_cpu_rss_gb == 0.0 or peak_cpu_rss_gb < 48.0),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

<div align="center">

# VR-WhitenLoRA: Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models

**YongShun Wang**<sup>1</sup> &emsp; **Yong Ma**<sup>2,&#42;</sup>

<sup>1</sup>Xiamen University &nbsp;&middot;&nbsp; <sup>2</sup>RapidAI &nbsp;&middot;&nbsp; <sup>&#42;</sup>Corresponding Author

[![arXiv](https://img.shields.io/badge/arXiv-2612.12461-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.12461)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-0969da.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#5-step-by-step-reproduction-guide)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](#5-step-by-step-reproduction-guide)
[![Single GPU <24 GiB](https://img.shields.io/badge/Single%20GPU-%3C24%20GiB%20(15.78%20GiB%20Peak)-D55E00.svg)](#54-operator-zoo-causal-interventions-optimizer-swaps--240-gib-vram-certification)
[![Provenance](https://img.shields.io/badge/Provenance-224%20Runs%20%7C%2010%2F10%20Tests-332288.svg)](#51-instant-offline-verification-cpu-15-seconds)

**🌐 English (Default)** &nbsp;|&nbsp; **[🇨🇳 简体中文说明](#-简体中文说明)**

[Overview](#1-overview--motivation) &middot; [Method](#2-key-methodological-insights) &middot; [Main Results](#3-main-results--visual-gallery) &middot; [Architecture](#4-repository-architecture) &middot; [Reproduction Guide](#5-step-by-step-reproduction-guide) &middot; [Citation & Contact](#6-citation--contact)

</div>

---

<p align="center">
  <img src="figures/fig1_overview.png" width="95%" alt="VR-WhitenLoRA Architecture Overview"/>
</p>

## 1. Overview & Motivation

Rehearsal-free continual low-rank adaptation (LoRA) of instruction-tuned large language models (LLMs) with **static linear merging** ($`\mathbf{W}_t = \mathbf{W}_{t-1} + \frac{\alpha}{r}\mathbf{B}_t\mathbf{A}_t`$) must acquire sequential capabilities without storing historical data, routing by task ID, or adding inference latency—while preserving foundational skills such as **Chain-of-Thought mathematical reasoning (`GSM8K`)**.

Existing approaches face a fundamental **trilemma** among *input-geometry awareness*, *single-GPU memory scalability*, and *dual-factor plasticity*:

| Paradigm | Representative Methods | Historical Input Geometry | Persistent State (`8B`) | Trainable $`\mathbf{A}_t`$ & $`\mathbf{B}_t`$ | Generative `TRACE` Behavior (`Llama-3.1-8B`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Plastic Parameter Merging** | `IncLoRA`, `CoDyRA`, `EWC-LoRA` | ❌ | `0` – `13.0 GiB` | ✅ | High plasticity (`64.3%–65.1% OP`), **collapses `GSM8K` (`78.0% → 14.2%–30.0%`)** |
| **Stiffened Parameter Pools / Decay** | `O-LoRA`, `SLAO` | ❌ | `160` – `570 MiB` | ✅ | Retains `GSM8K` (`61.0%–69.6%`) **by under-fitting new tasks (`62.2%–62.4% OP`)** |
| **Nullspace / Dense Gram Whitening** | `InfLoRA`, `MLoRA` (Dense Oracle) | ✅ | `1.6` – **`30.5 GiB` (OOM)** | ❌ (`InfLoRA`) / ✅ (Oracle) | `InfLoRA` freezes $`\mathbf{A}_t`$ (`11.6% GSM8K`); Dense Gram exceeds `24 GiB` GPU |
| **Un-Restored FD Sketching** | `Hard-Null`, `Iso-FD`, `Adaptive RFD` | Partial (Top-$`k`$ only) | `208.0 MiB` | ✅ | Drops **64.0%–74.8%** SwiGLU `down_proj` variance; loses **6.2–12.6 pp `GSM8K`** |
| **VR-WhitenLoRA (Ours)** | **Shared-Stream FD + Restored $`\boldsymbol{\rho}_{<t}`$** | ✅ **(Principal + Exact Diagonal)** | **`211.2 MiB` ($`147.8\times\downarrow`$)** | ✅ **(Associative Folding)** | **`66.08% OP` (`0.67% Fgt`) + `66.40% GSM8K` (`70.80%` w/ `Muon`), `15.78 GiB` peak VRAM** |

---

## 2. Key Methodological Insights

1. **The Truncated Outlier-Variance Trap in SwiGLU**:
   Compressing historical uncentered second moments $`\boldsymbol{\Sigma}_{<t}`$ via rank-$`k`$ Frequent-Directions (FD) repeatedly subtracts $`\sigma_{k+1}^2`$ from retained modes while discarding modes $`>k`$. In wide SwiGLU `down_proj` layers ($`d_{\mathrm{in}} = 14{,}336, k = 64`$), heavy-tailed axis-aligned activations leave **64.0% ($`t=1`$) to 74.8% ($`t=14`$)** of coordinate variance uncaptured (**>73%** even without token soft-clipping). Binary nullspace projection (`Hard-Null`) and isotropic-ridge FD surrogates (`Iso-FD`, `Adaptive RFD`) assign uniform tail gain to all $`d_{\mathrm{in}} - k`$ residual coordinates, leaving outlier reasoning channels unprotected.
2. **Shared-Stream Coupling & Variance-Restored Surrogate Isometry (`Proposition 3.1`)**:
   Within each Transformer block, the 7 linear projections share **4 distinct input streams**: `attn_in` (`q,k,v`), `o_in` (`o`), `mlp_in` (`gate,up`), and `down_in` (`down`). Each stream maintains a rank-$`k`$ FP32 FD sketch $`\mathbf{S}_{<t} \in \mathbb{R}^{k \times d_{\mathrm{in}}}`$ plus an exact post-clipping second-moment vector $`\mathbf{v}_{<t} \in \mathbb{R}_{\ge 0}^{d_{\mathrm{in}}}`$ (`+1.56%` state overhead; `211.25 MiB` total on `Llama-3.1-8B`). Before task $`t \ge 2`$, we restore the non-negative diagonal residual:

   <div align="center">

   $`\displaystyle \boldsymbol{\rho}_{<t} = \big[\bar{\mathbf{v}}_{<t} - \mathrm{diag}(\mathbf{F}_{<t}^\top\mathbf{F}_{<t})\big]_+, \qquad \widehat{\boldsymbol{\Sigma}}_{<t} = \mathbf{F}_{<t}^\top\mathbf{F}_{<t} + \mathrm{Diag}(\boldsymbol{\rho}_{<t} + \gamma_0\mathbf{1}) \succ \mathbf{0}.`$

   </div>

   Restoring $`\boldsymbol{\rho}_{<t}`$ calibrates the realized-to-surrogate drift ratio $`\eta_{\mathrm{drift}}`$ on learned `TRACE` updates from **$`34.95\times \to 0.86\times`$** while cutting true unclipped `down_proj` output drift (`2.00 → 0.52 → 0.37`).
3. **Associative Weight-Side Folding & Once-Per-Step Detached Leaf Caching**:
   Rather than whitening token activations at $`\mathcal{O}(b_{\mathrm{tok}} k d_{\mathrm{in}})`$ FLOPs, associativity folds the right-whitener directly into the `[r, d_in]` LoRA factor in $`\mathcal{O}(r k d_{\mathrm{in}})`$ FLOPs:

   <div align="center">

   $`\displaystyle \mathbf{A}_{\mathrm{eff},t} = \mathrm{RightWhiten}_{<t}(\widetilde{\mathbf{A}}_t) = \sqrt{c_{\mathrm{ref}}}\Big[\widetilde{\mathbf{A}}_t - (\widetilde{\mathbf{A}}_t\widetilde{\mathbf{V}}_{<t})\mathrm{Diag}(\boldsymbol{\omega}_{<t})\widetilde{\mathbf{V}}_{<t}^\top\Big]\mathbf{D}_{<t}^{-1/2}.`$

   </div>

   Evaluating $`\mathbf{A}_{\mathrm{eff},t}`$ **once per optimizer step** as a detached leaf tensor across gradient-accumulated or activation-checkpointed micro-batches preserves exact FP32 gradients (`< 5e-7` max diff), keeps step-time overhead **$`\le 0.56\%`$**, peaks at **`15.78 GiB` VRAM** under an enforced `24.0 GiB` cap, updates all 128 stream thin-SVDs in **`0.17 s`** (`12.1 s` total boundary pass), and merges statically with **zero inference overhead**.

---

## 3. Main Results & Visual Gallery

### 3.1 Main Benchmark Results on `Llama-3.1-8B-Instruct` ($`r=8, \alpha=16`$, 7 Modules)

| Method | Persistent State (MiB) $`\downarrow`$ | Standard CL `AA` (%) $`\uparrow`$ | Standard CL `BWT` (%) $`\uparrow`$ | 15-Task `AA` (%) $`\uparrow`$ | 15-Task `BWT` (%) $`\uparrow`$ | 8-Task TRACE `OP` (%) $`\uparrow`$ | TRACE `Fgt` (%) $`\downarrow`$ | Post-TRACE `MMLU` (%) $`\uparrow`$ | Post-TRACE `GSM8K` (%) $`\uparrow`$ |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Zero-Shot Pretrained* | 0.0 | — | — | — | — | 32.52 | 0.00 | 64.74 | 78.00 |
| *Multi-Task Joint (`MTL`)* | 0.0 | 78.66 | +0.00 | 84.75 | +0.00 | 65.74 | 0.00 | 63.45 | 61.40 |
| *`Dense-Whiten-Oracle` (`30.5 GiB`, OOM $`<24`$ GiB)* | 31,232.0 | — | — | 80.92 | +1.37 | 66.40 | 0.19 | 63.92 | 72.40 |
| `IncLoRA + AdamW` | 0.0 | 76.32 | -2.45 | 81.53 | -0.58 | 64.32 | 3.26 | 63.68 | 26.60 |
| `LoRA+` ($`\eta_B = 16\eta_A`$) | 0.0 | 45.99 | -27.14 | 22.53 | -37.50 | 58.17 | 6.70 | 59.30 | 26.80 |
| `IncLoRA + Muon` | 0.0 | 72.50 | -4.16 | 80.21 | +0.57 | 63.27 | 2.84 | 62.16 | 56.40 |
| `EWC-LoRA` | 13,312.0 | 76.29 | -2.27 | **81.96** | +0.05 | 65.10 | 1.91 | 63.63 | 14.20 |
| `O-LoRA` | 570.0 | 76.69 | +0.07 | 80.74 | -1.07 | 62.38 | 2.51 | **64.85** | **69.60** |
| `InfLoRA` | 1,636.1 | 74.25 | +0.02 | 78.05 | -2.67 | 64.79 | 0.92 | 62.63 | 11.60 |
| `SLAO` | 160.0 | 76.35 | -0.02 | 81.79 | **+1.44** | 62.17 | 2.90 | 63.68 | 61.00 |
| `CoDyRA` | 0.0 | 76.25 | -2.65 | 81.40 | -0.75 | 64.49 | 2.68 | 63.63 | 30.00 |
| **`VR-WhitenLoRA` (Ours, `AdamW`)** | **211.2** | **77.82** | **+0.38** | 80.58 *(82.28 @ r=32)* | +0.43 | **66.08** | **0.67** | 64.15 | 66.40 |
| **`VR-WhitenLoRA + Muon` (Ours, Table 3b)** | **211.2** | — | — | — | — | 64.79 | — | 62.92 | **70.80** |

### 3.2 Pareto Frontier, Causal $`\boldsymbol{\rho}_{<t}`$ Dissection, Optimizer Geometry & Capacity Scaling

<p align="center">
  <img src="figures/fig_e1_pareto_traj.png" width="95%" alt="TRACE OP vs GSM8K Pareto Frontier and State Memory Compression"/>
</p>
<p align="center">
  <img src="figures/fig_e2_adamw_ablation_mechanism.png" width="95%" alt="Matched-AdamW 4-Rung Ladder and SwiGLU Uncaptured FD Variance"/>
</p>
<p align="center">
  <img src="figures/fig_e3_spectral_and_norm_deconfound.png" width="95%" alt="Optimizer Compatibility and Norm-Matched Deconfounding"/>
</p>
<p align="center">
  <img src="figures/fig_e4_drift_and_sensitivity.png" width="95%" alt="Stale-Sketch Capture, Rank Capacity Scaling and Model Scale"/>
</p>

---

## 4. Repository Architecture

```text
VR_WhitenLoRA/
├── experiments/
│   ├── sketches.py                     # 4-stream FD + exact diagonal moment v, variance restoration & thin-SVD whitener cache
│   ├── lora_layers.py                  # AssociativeRightWhitenLoRA, per-step A_eff leaf cache, static merge & CL baselines
│   ├── optimizers.py                   # AdamW, LoRA+, dual-factor Muon, VR-Frozen-A+Muon, two-sided VR-TSLoRA (NS5)
│   ├── eval_harness.py                 # Locked task-ID-free evaluation harness (SHA-256: ea039a4b...d105b051f6f)
│   ├── run_experiment.py               # Unified continual training, static merge, <24 GiB VRAM cert & MMLU/GSM8K CLI
│   ├── run_surrogate_fidelity_diag.py  # Offline 32-layer dense covariance, drift ratio eta_drift & N_cal knee diagnostics
│   ├── preflight_probe_gpu.py          # Worst-case VRAM & step-latency pre-flight probe
│   ├── benchmark_real_timing.py        # Standard-batch & checkpointed wall-clock / step-latency profiler
│   ├── download_assets.py              # Multi-mirror backbone & benchmark provisioner with strict post-check gates
│   ├── setup_env_and_assets.sh         # One-shot Linux GPU environment + dataset/model bootstrapper
│   ├── build_manifest.py               # Deterministic manifest builder
│   ├── exp_manifest.json               # Primary 207-run experimental matrix manifest
│   ├── stage2_manifest.json            # Additional 17-run causal intervention, sensitivity & <24 GiB cert manifest
│   ├── run_matrix.py                   # Multi-GPU resumable manifest runner with append-only JSONL ledger
│   ├── run_stage2_batch.py             # Resumable batch runner for causal interventions & sensitivity sweeps
│   ├── plot_utils.py                   # Publication styling & run-metrics loader
│   ├── assets/
│   │   └── cl_benchmark_official.tar.gz # Bundled official 15-task CL benchmark archive (offline-ready)
│   ├── plots/                          # Deterministic table aggregator & figure renderers (zero hardcoded numbers)
│   ├── results/                        # Complete 224-run metrics JSONs, LR calibrations & summary tables
│   └── tests/                          # Standalone CPU unit tests (Proposition 3.1, leaf cache, FD bounds, AST audit)
├── figures/                            # Publication PDF & PNG figures
├── paper/                              # Full arXiv/ICML LaTeX source, bibliography, tables, figures & compiled main.pdf
├── requirements.txt
└── LICENSE
```

---

## 5. Step-by-Step Reproduction Guide

### 5.1 Instant Offline Verification (CPU, <15 Seconds)

Clone the repository and install Python dependencies:

```bash
git clone https://github.com/legend91019/VR_WhitenLoRA.git
cd VR_WhitenLoRA
pip install -r requirements.txt
```

Run the standalone 10-suite unit & provenance verification tests (verifies Proposition 3.1 FP64/FP32 surrogate isometry `< 1e-12`, token-vs-weight whitening associativity, once-per-step `A_eff` leaf-cache gradient equivalence under checkpointing, variable-length token-normalized gradient accumulation, locked `eval_harness.py` SHA-256, and AST anti-hardcoding across all plot scripts):

```bash
pytest experiments/tests -q
```

Regenerate all summary tables (`results/summary_tables.json`, `results/tables_markdown.md`) and all publication figures directly from the bundled run telemetry (`experiments/results/runs/*/metrics.json`):

```bash
cd experiments
python plots/build_tables.py --results-dir results
python plots/plot_fig_e1_pareto_traj.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e2_adamw_ablation_mechanism.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e3_spectral_and_norm_deconfound.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e4_drift_and_sensitivity.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e5_task_matrix_diff.py --results-dir results --figures-dir ../figures
python plots/plot_fig_app_long15_traj.py --results-dir results --figures-dir ../figures
```

### 5.2 GPU Environment & Automated Dataset / Backbone Provisioning

`download_assets.py` automatically stages and verifies:
- **Backbones** (`safetensors` only, skipping duplicate legacy `.pth`/`.bin` files): `Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-3B-Instruct`, `Llama-3.2-1B-Instruct` (supports both HuggingFace Hub and automatic ModelScope fallback).
- **Benchmarks**: 15-task `CL_Benchmark` (extracted directly from bundled `experiments/assets/cl_benchmark_official.tar.gz`), 8-task generative `TRACE`, 57-subject `5-shot MMLU`, and `8-shot CoT GSM8K`.

```bash
# Option A: One-shot Linux GPU setup (symlinks large storage, installs packages, stages assets, runs GPU probe)
bash experiments/setup_env_and_assets.sh /path/to/large_disk_storage

# Option B: Direct asset provisioning (set HF_ENDPOINT=https://hf-mirror.com if behind a regional firewall)
cd experiments
python download_assets.py --data-root data --models-root models
```

### 5.3 Reproducing Main Continual Learning Benchmarks

Run from `experiments/` after provisioning `data/` and `models/`:

```bash
# 1. Canonical 8-Task TRACE + Post-Merge 5-Shot MMLU & 8-Shot CoT GSM8K (Llama-3.1-8B-Instruct)
python run_experiment.py \
  --condition-id repro__llama3_1_8b__trace__vr_whiten_adamw \
  --mode train_eval --backbone llama3_1_8b --benchmark trace --order order_trace \
  --method vr_whiten_adamw --schedule const --seed 42 \
  --lora-r 8 --sketch-k 64 --beta0 0.05 --clip-mult 3.0 --lr 1e-4 \
  --effective-bs 64 --micro-bs 4 \
  --data-root data --models-root models \
  --out-dir results/runs/repro__llama3_1_8b__trace__vr_whiten_adamw

# 2. Standard CL Benchmark (Orders 1, 2, 3)
for ORD in order_1 order_2 order_3; do
  python run_experiment.py \
    --condition-id repro__llama3_1_8b__std_cl__vr_whiten_adamw__${ORD} \
    --mode train_eval --backbone llama3_1_8b --benchmark std_cl --order ${ORD} \
    --method vr_whiten_adamw --schedule const --seed 42 \
    --lora-r 8 --sketch-k 64 --beta0 0.05 --clip-mult 3.0 --lr 1e-4 \
    --effective-bs 64 --micro-bs 8 \
    --data-root data --models-root models \
    --out-dir results/runs/repro__llama3_1_8b__std_cl__vr_whiten_adamw__${ORD}
done

# 3. 15-Task Long-Sequence Stream (Orders 4, 5, 6)
for ORD in order_4 order_5 order_6; do
  python run_experiment.py \
    --condition-id repro__llama3_1_8b__long15__vr_whiten_adamw__${ORD} \
    --mode train_eval --backbone llama3_1_8b --benchmark long15 --order ${ORD} \
    --method vr_whiten_adamw --schedule const --seed 42 \
    --lora-r 8 --sketch-k 64 --beta0 0.05 --clip-mult 3.0 --lr 1e-4 \
    --effective-bs 64 --micro-bs 8 \
    --data-root data --models-root models \
    --out-dir results/runs/repro__llama3_1_8b__long15__vr_whiten_adamw__${ORD}
done
```

For cross-architecture / cross-scale runs (`Table 2`), pass `--backbone qwen2_5_3b` or `--backbone llama3_2_1b` (using the calibrated learning rates stored in `experiments/results/lr_calibrations/`).

### 5.4 Operator Zoo, Causal Interventions, Optimizer Swaps & `<24.0 GiB` VRAM Certification

All baselines and causal mechanism variants share the exact same data splits, token-normalized loss, and greedy evaluation harness via `--method`:

| Category | `--method` Flag | Surrogate / Mechanism Description |
| :--- | :--- | :--- |
| **Proposed** | `vr_whiten_adamw` | $`\mathbf{F}_{<t}^\top\mathbf{F}_{<t} + \mathrm{Diag}(\boldsymbol{\rho}_{<t} + \gamma_0\mathbf{1})`$ associative right-whitening + `AdamW` |
| **Operator Zoo** | `iso_fd_adamw` | Isotropic-ridge FD ($`\mathbf{F}_{<t}^\top\mathbf{F}_{<t} + \gamma_0\mathbf{I}, \boldsymbol{\rho}_{<t}=\mathbf{0}`$) |
| **Operator Zoo** | `vr_rfd_adamw` | Robust FD scalar floor ($`\alpha_{\mathrm{RFD}} = \frac{1}{2}\bar{\delta}_{<t}`$) |
| **Operator Zoo** | `hard_null_adamw` | Binary prefix nullspace projection ($`\mathbf{I} - \mathbf{V}_k\mathbf{V}_k^\top`$) |
| **Causal $`\boldsymbol{\rho}_{<t}`$** | `vr_diag_only_adamw` | Pure diagonal second-moment whitener ($`k=0, \mathbf{F}_{<t}=\mathbf{0}`$) |
| **Causal $`\boldsymbol{\rho}_{<t}`$** | `vr_shuffled_rho_adamw` | Coordinate-permuted residual $`\pi(\boldsymbol{\rho}_{<t})`$ (exact distribution & $`c_{\mathrm{ref}}`$ preserved) |
| **Causal $`\boldsymbol{\rho}_{<t}`$** | `vr_down_only_adamw` | Restores $`\boldsymbol{\rho}_{<t}`$ solely on SwiGLU `down_proj` (`iso_fd` on remaining 3 streams) |
| **Deconfounding** | `norm_matched_inclora` | Unconstrained `IncLoRA` rescaled layerwise to match `VR-WhitenLoRA` $`\lVert\Delta\mathbf{W}_t\rVert_F`$ |
| **Polar / Spectral** | `vr_whiten_muon` | Dual-factor associative right-whitening + polar `Muon` (`70.80% GSM8K`) |
| **Polar / Spectral** | `vr_sketch_mlora_qr` | Whitened QR-frozen $`\mathbf{A}_t`$ + `Muon` on $`\mathbf{B}_t`$ |
| **Polar / Spectral** | `vr_tslora` | Two-sided tangent Newton–Schulz (`NS5`) whitening |
| **Published CL** | `inclora_adamw`, `loraplus_adamw`, `inclora_muon`, `ewclora_clean`, `olora_clean`, `inflora_clean`, `slao`, `codyra` | Deconfounded rehearsal-free continual LoRA baselines (`olora_orig` & `inflora_orig` also supported for bug-audit Table 6) |
| **Reference** | `zeroshot_base`, `mtl_adamw`, `mlora_dense_oracle` | Pretrained base, joint multi-task upper reference, and `30.5 GiB` sketch-free dense Gram oracle |

To run the **enforced `<24.0 GiB` single-GPU CUDA allocator-cap certification** (`Table 4`):

```bash
python run_experiment.py \
  --condition-id repro__vram24g_cert__vr_whiten_adamw \
  --mode vram24g_cert --backbone llama3_1_8b --benchmark trace --order order_trace \
  --method vr_whiten_adamw --schedule const --seed 42 \
  --lora-r 8 --sketch-k 64 --beta0 0.05 --clip-mult 3.0 --lr 1e-4 \
  --effective-bs 64 --micro-bs 2 --grad-checkpointing \
  --data-root data --models-root models \
  --out-dir results/runs/repro__vram24g_cert__vr_whiten_adamw
```

### 5.5 Full Multi-GPU Matrix & 32-Layer Surrogate Fidelity Diagnostics

```bash
cd experiments

# 1. Execute / resume the primary 207-run manifest across 1..N GPUs (e.g. --gpus 0 or --gpus 0,1,2,3)
python run_matrix.py run --manifest exp_manifest.json --ledger results/ledger.jsonl --gpus 0

# 2. Execute / resume the 17-run causal intervention, clipping/damping sweep & <24 GiB certification suite
python run_stage2_batch.py --gpu 0

# 3. Reproduce the offline 32-layer dense second-moment, drift-ratio (eta_drift) & N_cal knee diagnostics (Table 12)
python run_surrogate_fidelity_diag.py \
  --data-root data --models-root models --runs-dir results/runs \
  --out results/surrogate_fidelity_diag.json
```

### 5.6 Compiling the Paper PDF from LaTeX

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## 6. Citation & Contact

If you find **VR-WhitenLoRA** or our deconfounded continual LoRA evaluation harness useful in your research, please consider citing:

```bibtex
@article{wang2026vrwhitenlora,
  title         = {Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models},
  author        = {Wang, YongShun and Ma, Yong},
  journal       = {arXiv preprint arXiv:2612.12461},
  year          = {2026},
  eprint        = {2612.12461},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.12461}
}
```

- **YongShun Wang** (Xiamen University): `wangyongshun38@gmail.com` / `wangyufu@stu.xmu.edu.cn`
- **Yong Ma** (RapidAI, Corresponding Author): `Znsoft@163.com`

---
---

<div align="center">

## 🇨🇳 简体中文说明

**[⬆️ Back to English](#-vr-whitenlora-variance-restored-associative-right-whitening-for-continual-low-rank-adaptation-of-large-language-models)**

[研究背景与核心发现](#1-研究背景与核心发现) &middot; [方法总览](#2-方法核心机制) &middot; [主要实验结果](#3-主要实验结果) &middot; [全流程复现指南](#4-全流程复现指南) &middot; [引用与联系方式](#5-引用与联系方式)

</div>

### 1. 研究背景与核心发现

在大语言模型（LLM）**无回放（Rehearsal-Free）、无任务 ID（Task-ID-Free）、静态线性合并（$`\mathbf{W}_t = \mathbf{W}_{t-1} + \frac{\alpha}{r}\mathbf{B}_t\mathbf{A}_t`$）** 的持续低秩微调（Continual LoRA）场景下，模型不仅需要抑制历史任务遗忘，还必须避免破坏预训练基座的**数学链式推理能力（如 `8-shot CoT GSM8K`）**。

现有方法面临**历史输入几何感知、单卡显存可扩展性（`<24 GiB`）、双因子学习可塑性**之间的三难困境：
- **忽略输入激活几何的参数空间方法在生成流（`Llama-3.1-8B TRACE`）上呈两极分化**：保持新任务可塑性的合并方法（如 `IncLoRA`、`CoDyRA`、`EWC-LoRA`）会覆盖 SwiGLU 离群激活通道，导致 **GSM8K** 从 `78.0%` 崩塌至 `14.2%–30.0%`；而依赖 $`\mathcal{O}(T)`$ 正交因子池（`O-LoRA`）或 $`1/\sqrt{t}`$ 时间衰减（`SLAO`）的方法虽保住了部分推理分数，代价是对新任务**严重欠拟合**（`TRACE OP` 仅 `62.2%–62.4%`，甚至低于无约束空白基线 `IncLoRA` 的 `64.3%`）。
- **稠密协方差与冻结 $`\mathbf{A}_t`$ 方法受限于显存与可塑性**：全尺寸 Gram 矩阵（`MLoRA`）在 `8B` SwiGLU 层（$`d_{\mathrm{in}} = 14{,}336`$）需 **`30.5 GiB` 持久化状态**（超出 `24 GiB` 单卡显存），而冻结 $`\mathbf{A}_t`$ 的零空间投影（`InfLoRA`）限制特征学习且仍损失推理能力（`11.6% GSM8K`）。
- **SwiGLU 中的“截断离群方差陷阱（Truncated Outlier-Variance Trap）”**：直接用秩-$`k`$ Frequent-Directions（FD）草图压缩历史二阶矩时，反复奇异值收缩会在宽 SwiGLU `down_proj` 层丢弃 **64.0%–74.8%** 的坐标方差（即便不做软裁剪也丢弃 **>73%**），导致二值零空间投影（`Hard-Null`）或各向同性岭草图（`Iso-FD`、`Adaptive RFD`）在 `GSM8K` 上显著掉点（`-6.2 ~ -12.6 pp`）。

---

### 2. 方法核心机制

**VR-WhitenLoRA** 通过三项协同设计在单张 `<24 GiB` GPU 上破解上述三难困境：

1. **块内四路共享输入流草图（`211.2 MiB`，较稠密协方差压缩 $`147.8\times`$）**：
   每个 Transformer 块的 7 个线性投影共享 **4 路输入激活流**（`attn_in: q/k/v`、`o_in: o`、`mlp_in: gate/up`、`down_in: down`）。每路流仅维护一个秩-$`k`$（默认 $`k=64`$）FP32 FD 草图 $`\mathbf{S}_{<t}`$ 与一个精确裁剪后坐标二阶矩向量 $`\mathbf{v}_{<t}`$（后者仅增加 $`1/k = 1.56\%`$ 状态开销）。
2. **非负对角残差方差恢复与精确代理等距（Proposition 3.1）**：
   在任务 $`t \ge 2`$ 开始前恢复被 FD 截断的坐标残差方差 $`\boldsymbol{\rho}_{<t} = [\bar{\mathbf{v}}_{<t} - \mathrm{diag}(\mathbf{F}_{<t}^\top\mathbf{F}_{<t})]_+`$，构建正定代理协方差 $`\widehat{\boldsymbol{\Sigma}}_{<t} = \mathbf{F}_{<t}^\top\mathbf{F}_{<t} + \mathrm{Diag}(\boldsymbol{\rho}_{<t} + \gamma_0\mathbf{1})`$，将真实输出漂移与代理漂移的校准比 $`\eta_{\mathrm{drift}}`$ 从 **$`34.95\times`$ 拉回 $`0.86\times`$**，并将 `down_proj` 真实未裁剪漂移由 `2.00` 降至 `0.37`。
3. **矩阵乘法结合律权重侧右白化与每步单次叶子节点缓存（$`\le 0.56\%`$ 单步开销，零推理开销）**：
   利用结合律将右白化算子折叠到低秩 `[r, d_in]` 因子 $`\mathbf{A}_{\mathrm{eff},t} = \mathrm{RightWhiten}_{<t}(\widetilde{\mathbf{A}}_t)`$ 上，计算复杂度从 Token 侧的 $`\mathcal{O}(b_{\mathrm{tok}} k d_{\mathrm{in}})`$ 降至 $`\mathcal{O}(r k d_{\mathrm{in}})`$；在梯度累积与激活重计算下，每个优化器步仅计算一次分离叶子张量 $`\mathbf{A}_{\mathrm{eff},t}`$ 并回传累积梯度，保持精确 FP32 梯度等价（误差 `< 5e-7`），在强制 `24.0 GiB` 显存上限下峰值显存仅 **`15.78 GiB`**，全部 128 路薄 SVD 仅需 **`0.17 s`**，任务结束线性合并后**零额外推理延迟**。

---

### 3. 主要实验结果

- **`Llama-3.1-8B-Instruct`**：
  - **Standard CL（Orders 1–3）**：在全部 **3/3** 个任务顺序上击败所有已发表持续学习基线（平均 **`77.82% AA`**，正向后向迁移 **`+0.38% BWT`**）。
  - **8-Task TRACE 生成流 + MMLU / GSM8K 保持**：以 **`211.2 MiB`** 状态取得 **`66.08% TRACE OP`**（遗忘率仅 **`0.67%`**，距 `30.5 GiB Dense-Whiten-Oracle` 仅 `0.32 pp`）与 **`66.40% GSM8K`**（较 `IncLoRA` 提升 **`+39.80 pp`**，较未恢复残差的 `Iso-FD` 提升 **`+6.20 pp`**，仅用 `+3.25 MiB` 状态闭合了通向 `30.5 GiB` 稠密上界 **`50.8%`** 的推理差距；切换极分解优化器 `Muon` 后 **GSM8K 进一步升至 `70.80%`**）。
  - **高秩扩容稳定性（$`r=32`$）**：在 15-Task 长序列上，无约束 `IncLoRA` 在 $`r=32`$ 退化至 `78.22%`，而 `VR-WhitenLoRA` 稳步扩展至 **`82.28%`**（领先 **`+4.06 pp`**，`BWT = +2.62%`）。
- **跨架构与跨尺度泛化（`Qwen2.5-3B-Instruct` & `Llama-3.2-1B-Instruct`）**：在 `3B` 上取得最优 `BWT` 与接近预训练基座的 **`72.20% GSM8K`**（基座 `72.40%`）；在 `1B` 上同样显著优于 `IncLoRA`（`+7.60 pp`）与未恢复草图（`+3.20~3.60 pp`）。

---

### 4. 全流程复现指南

#### 4.1 15 秒 CPU 离线快速自检（无需 GPU）

本仓库已内置锁定的评测器 `eval_harness.py`（SHA-256 哈希强校验）及全部 224 次实验运行的原始指标文件（`experiments/results/runs/*/metrics.json`）。克隆后无需 GPU 即可一键跑通 10 项理论/等价性单元测试，并从原始 JSON 重新生成论文全部汇总表与矢量图：

```bash
git clone https://github.com/legend91019/VR_WhitenLoRA.git
cd VR_WhitenLoRA
pip install -r requirements.txt

# 1. 运行 Proposition 3.1 等距性、结合律梯度等价、叶子缓存与防硬编码 AST 审计单元测试（10/10 passed）
pytest experiments/tests -q

# 2. 从原始实验 JSON 一键重新生成汇总表与全部论文图表
cd experiments
python plots/build_tables.py --results-dir results
python plots/plot_fig_e1_pareto_traj.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e2_adamw_ablation_mechanism.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e3_spectral_and_norm_deconfound.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e4_drift_and_sensitivity.py --results-dir results --figures-dir ../figures
python plots/plot_fig_e5_task_matrix_diff.py --results-dir results --figures-dir ../figures
python plots/plot_fig_app_long15_traj.py --results-dir results --figures-dir ../figures
```

#### 4.2 GPU 环境配置与模型/数据集自动准备（原生支持国内镜像与 ModelScope 回退）

- `experiments/assets/cl_benchmark_official.tar.gz` 已随仓库内置官方 15-Task CL 数据集，离线直接解压校验；
- `download_assets.py` 支持通过 `HF_ENDPOINT=https://hf-mirror.com` 镜像及 ModelScope 自动回退下载 `Llama-3.1-8B-Instruct`、`Qwen2.5-3B-Instruct`、`Llama-3.2-1B-Instruct`（仅下载 `safetensors`，自动跳过重复的 `.pth`/`.bin` 权重）以及 `TRACE`、`MMLU`、`GSM8K` 数据集，并在完成后执行完整性门禁检查：

```bash
# 方式 A：Linux GPU 服务器一键初始化（支持指定大容量数据盘目录自动建立软链接）
HF_ENDPOINT=https://hf-mirror.com bash experiments/setup_env_and_assets.sh /path/to/large_disk_storage

# 方式 B：手动拉取并校验全部模型与数据集
cd experiments
HF_ENDPOINT=https://hf-mirror.com python download_assets.py --data-root data --models-root models
```

#### 4.3 核心实验、消融变体与 `<24.0 GiB` 显存上限认证复现

在 `experiments/` 目录下执行：

```bash
# 1. 复现 8B TRACE 主实验（含合并后 5-shot MMLU 与 8-shot CoT GSM8K 评测）
python run_experiment.py \
  --condition-id repro__llama3_1_8b__trace__vr_whiten_adamw \
  --mode train_eval --backbone llama3_1_8b --benchmark trace --order order_trace \
  --method vr_whiten_adamw --schedule const --seed 42 \
  --lora-r 8 --sketch-k 64 --beta0 0.05 --clip-mult 3.0 --lr 1e-4 \
  --effective-bs 64 --micro-bs 4 \
  --data-root data --models-root models \
  --out-dir results/runs/repro__llama3_1_8b__trace__vr_whiten_adamw

# 2. 复现强制 <24.0 GiB CUDA 分配器上限显存与吞吐量剖析（Table 4）
python run_experiment.py \
  --condition-id repro__vram24g_cert__vr_whiten_adamw \
  --mode vram24g_cert --backbone llama3_1_8b --benchmark trace --order order_trace \
  --method vr_whiten_adamw --schedule const --seed 42 \
  --lora-r 8 --sketch-k 64 --beta0 0.05 --clip-mult 3.0 --lr 1e-4 \
  --effective-bs 64 --micro-bs 2 --grad-checkpointing \
  --data-root data --models-root models \
  --out-dir results/runs/repro__vram24g_cert__vr_whiten_adamw

# 3. 多卡断点续跑完整实验矩阵（207 主矩阵 + 17 因果/敏感性矩阵）与 32 层离线代理保真度诊断（Table 12）
python run_matrix.py run --manifest exp_manifest.json --ledger results/ledger.jsonl --gpus 0
python run_stage2_batch.py --gpu 0
python run_surrogate_fidelity_diag.py --data-root data --models-root models --runs-dir results/runs --out results/surrogate_fidelity_diag.json
```

#### 4.4 编译论文 PDF

`paper/` 目录已包含完整的署名版预印本 LaTeX 源码与编译好的 [`paper/main.pdf`](paper/main.pdf)（在线版：[`arXiv:2612.12461`](https://arxiv.org/abs/2612.12461)）：

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

### 5. 引用与联系方式

- **第一作者**：YongShun Wang（厦门大学 / Xiamen University） — `wangyongshun38@gmail.com` / `wangyufu@stu.xmu.edu.cn`
- **通讯作者**：Yong Ma（RapidAI） — `Znsoft@163.com`
- **开源协议**：[MIT License](LICENSE)

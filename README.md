# VR-WhitenLoRA: Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models

Official reproducible codebase, evaluation harness, 224-run metrics provenance, figure/table generators, and LaTeX manuscript sources for **VR-WhitenLoRA** ([`paper/main.pdf`](paper/main.pdf)).

<p align="center">
  <img src="figures/fig1_overview.png" width="92%" alt="VR-WhitenLoRA Overview"/>
</p>

---

## Highlights

- **Truncated Outlier-Variance Trap in SwiGLU Continual LoRA**: Compressing historical activation second moments via rank-$k$ Frequent-Directions (FD) drops **64.0%–74.8%** of coordinate variance in wide SwiGLU `down_proj` streams across 15-task streams (**>73%** even unclipped), leaving outlier reasoning channels exposed under binary nullspace (`Hard-Null`) or isotropic-ridge (`Iso-FD`, `Adaptive RFD`) sketches.
- **Shared-Stream Variance-Restored Surrogate ($211.2\text{ MiB}$ on `Llama-3.1-8B`, $147.8\times$ smaller than dense Gram)**: Tracks four shared input streams per Transformer block (`attn_in`, `o_in`, `mlp_in`, `down_in`), augmenting a rank-$k$ FD sketch $\mathbf{F}_{<t}$ with exact post-clipping diagonal second moments $\bar{\mathbf{v}}_{<t}$ to restore non-negative residual variance $\boldsymbol{\rho}_{<t} = [\bar{\mathbf{v}}_{<t} - \operatorname{diag}(\mathbf{F}_{<t}^\top\mathbf{F}_{<t})]_+$.
- **Associative Weight-Side Right-Whitening ($\le 0.6\%$ step overhead, zero inference cost)**: Folds $\operatorname{RightWhiten}_{<t}(\widetilde{\mathbf{A}}_t)$ onto the low-rank $[r, d_{\mathrm{in}}]$ factor via associativity in $\mathcal{O}(r k d_{\mathrm{in}})$ FLOPs with once-per-step detached leaf caching (`15.78 GiB` peak VRAM under an enforced `24.0 GiB` CUDA allocator cap) and static linear merging $\mathbf{W}_t = \mathbf{W}_{t-1} + \frac{\alpha}{r}\mathbf{B}_t\mathbf{A}_{\mathrm{eff},t}$.
- **Retention–Plasticity Pareto Frontier Across 1B–8B Backbones**:
  - Wins **3/3 Standard CL** orders over published baselines on `Llama-3.1-8B-Instruct` (**77.82% AA**, **+0.38% BWT**).
  - Anchors the `<24 GiB` Pareto frontier on **8-Task TRACE** (**66.08% OP**, **0.67% Fgt**) and post-merge **8-shot CoT GSM8K** (**66.40%** with `AdamW`, **70.80%** with `Muon`; **+39.80 pp** over `IncLoRA` and **+6.20 pp** over `Iso-FD`, closing **50.8%** of the gap to the `30.5 GiB` `Dense-Whiten-Oracle`).

<p align="center">
  <img src="figures/fig_e1_pareto_traj.png" width="92%" alt="8-Task TRACE vs GSM8K and Memory Pareto Frontier"/>
</p>

---

## Repository Structure

```text
VR_WhitenLoRA/
├── experiments/
│   ├── sketches.py                     # 4-stream FD + diagonal moment v, variance restoration, thin-SVD whitener cache
│   ├── lora_layers.py                  # AssociativeRightWhitenLoRA, per-step A_eff leaf cache, static merge & CL baselines
│   ├── optimizers.py                   # AdamW, LoRA+, dual-factor Muon, VR-Frozen-A+Muon, two-sided VR-TSLoRA (NS5)
│   ├── eval_harness.py                 # Locked task-ID-free evaluation harness (Standard CL, 15-Task, TRACE, MMLU, GSM8K)
│   ├── run_experiment.py               # Unified continual training, static merge, <24 GiB VRAM cert & retention CLI
│   ├── run_surrogate_fidelity_diag.py  # Offline 32-layer dense covariance, drift ratio eta_drift & N_cal knee diagnostics
│   ├── preflight_probe_gpu.py          # Worst-case VRAM & latency pre-flight probe
│   ├── benchmark_real_timing.py        # Standard-batch & micro-batched wall-clock/step latency benchmark
│   ├── download_assets.py              # Automated multi-mirror model & dataset provisioner with integrity verification
│   ├── setup_env_and_assets.sh         # One-shot Linux GPU environment + dataset/model setup script
│   ├── build_manifest.py               # Deterministic manifest builder
│   ├── exp_manifest.json               # Main 207-run experimental matrix manifest
│   ├── stage2_manifest.json            # Additional 17-run causal, sensitivity & <24 GiB certification manifest
│   ├── run_matrix.py                   # Multi-GPU resumable manifest queue runner with append-only ledger
│   ├── run_stage2_batch.py             # Resumable batch runner for causal interventions & robustness sweeps
│   ├── plot_utils.py                   # Publication styling & run-metrics loader
│   ├── assets/
│   │   └── cl_benchmark_official.tar.gz # Bundled official 15-task CL benchmark (Standard CL + GLUE/SuperGLUE/IMDB)
│   ├── plots/                          # Deterministic table aggregator & figure renderers (zero hardcoded numbers)
│   ├── results/                        # Pre-computed run metrics JSONs, LR calibrations & summary tables
│   └── tests/                          # Unit tests verifying Proposition 3.1 isometry, associativity, leaf cache & FD bounds
├── figures/                            # Publication PDF & PNG figures
├── paper/                              # Full ICML LaTeX source, bibliography, tables, figures & compiled main.pdf
├── requirements.txt
└── LICENSE
```

---

## 1. Quick Start & Instant Offline Verification (CPU, <15 Seconds)

Install dependencies:

```bash
pip install -r requirements.txt
```

Verify Proposition 3.1 surrogate column-covariance isometry, token-vs-weight whitening associativity, detached leaf-cache gradient equivalence, token-normalized gradient accumulation, and operator-zoo invariants:

```bash
pytest experiments/tests -q
```

Verify the locked evaluation harness SHA-256 (`ea039a4bb29073593964d55cc891fa3d775d6f17e124d1adcfe841105b051f6f`) and regenerate all summary tables and publication figures directly from `experiments/results/runs/*/metrics.json`:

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

---

## 2. Dataset & Backbone Provisioning (GPU Server)

To provision all three instruction-tuned backbones (`Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-3B-Instruct`, `Llama-3.2-1B-Instruct`) together with all benchmarks (**Standard CL Orders 1–3**, **15-Task Orders 4–6** from `assets/cl_benchmark_official.tar.gz`, **8-Task TRACE**, **57-subject 5-shot MMLU**, and **8-shot CoT GSM8K**):

```bash
# Option A: Full one-shot setup (creates storage symlinks, installs packages, stages models/data, runs pre-flight tests)
bash experiments/setup_env_and_assets.sh /path/to/large_disk_storage

# Option B: Direct Python asset provisioner (supports HuggingFace Hub & ModelScope fallback; respects HF_ENDPOINT)
cd experiments
python download_assets.py --data-root data --models-root models
```

---

## 3. Reproducing Main Results & Key Ablations

All commands below run from `experiments/` after staging `data/` and `models/`.

### 3.1 Canonical 8-Task TRACE + Post-Merge MMLU & 8-Shot CoT GSM8K (`Llama-3.1-8B-Instruct`, Table 1)

```bash
# VR-WhitenLoRA (Ours: k=64, beta0=0.05, c_clip=3.0, AdamW)
python run_experiment.py \
  --condition-id repro__llama3_1_8b__trace__vr_whiten_adamw \
  --mode train_eval --backbone llama3_1_8b --benchmark trace --order order_trace \
  --method vr_whiten_adamw --schedule const --seed 42 \
  --lora-r 8 --sketch-k 64 --beta0 0.05 --clip-mult 3.0 --lr 1e-4 \
  --effective-bs 64 --micro-bs 4 \
  --data-root data --models-root models \
  --out-dir results/runs/repro__llama3_1_8b__trace__vr_whiten_adamw

# Unconstrained IncLoRA baseline
python run_experiment.py \
  --condition-id repro__llama3_1_8b__trace__inclora_adamw \
  --mode train_eval --backbone llama3_1_8b --benchmark trace --order order_trace \
  --method inclora_adamw --schedule const --seed 42 \
  --lora-r 8 --sketch-k 64 --beta0 0.05 --lr 1e-4 \
  --effective-bs 64 --micro-bs 4 \
  --data-root data --models-root models \
  --out-dir results/runs/repro__llama3_1_8b__trace__inclora_adamw
```

### 3.2 Standard CL (Orders 1–3) & 15-Task Long Sequence (Orders 4–6)

```bash
# Standard CL (Orders 1, 2, 3)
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

# 15-Task Long Stream (Order 4 full 15x15 evaluation; Orders 5-6)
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

### 3.3 Causal $\boldsymbol{\rho}_{<t}$ Dissection, Optimizer Swaps & Enforced `<24.0 GiB` Profile (Tables 3 & 4)

Supported `--method` choices in `run_experiment.py` include:
- **Main & Reference**: `vr_whiten_adamw`, `inclora_adamw`, `loraplus_adamw`, `inclora_muon`, `ewclora_clean`, `olora_clean`, `inflora_clean`, `slao`, `codyra`, `mtl_adamw`, `mlora_dense_oracle`, `zeroshot_base`
- **Operator Zoo & Causal $\boldsymbol{\rho}_{<t}$ Interventions**: `iso_fd_adamw`, `hard_null_adamw`, `vr_rfd_adamw`, `vr_diag_only_adamw`, `vr_shuffled_rho_adamw`, `vr_down_only_adamw`, `norm_matched_inclora`
- **Polar / Spectral Optimizer Controls**: `vr_whiten_muon`, `vr_sketch_mlora_qr`, `vr_tslora`
- **Enforced `<24.0 GiB` CUDA Allocator-Cap Profile (`Table 4`)**:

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

### 3.4 Full Multi-GPU Matrix & 32-Layer Surrogate Fidelity Diagnostics

```bash
cd experiments

# Full 207-run primary matrix (supports multi-GPU --gpus 0,1,2,3 and automatic resume via ledger.jsonl)
python run_matrix.py run --manifest exp_manifest.json --ledger results/ledger.jsonl --gpus 0

# 17-run causal intervention, sensitivity & <24 GiB certification suite
python run_stage2_batch.py --gpu 0

# Offline 32-layer dense second-moment & drift-ratio diagnostics (Table 12)
python run_surrogate_fidelity_diag.py \
  --data-root data --models-root models --runs-dir results/runs \
  --out results/surrogate_fidelity_diag.json
```

---

## 4. Compiling the Paper PDF

All LaTeX sources, tables, and vector figures are self-contained under [`paper/`](paper/):

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## License

Released under the [MIT License](LICENSE).

# SS-ADP-Net

**Sparse Segmental Asymmetric Dual-Path Predictive Supervision Network**

A parameter-efficient fine-tuning (PEFT) framework that inserts lightweight adapter modules at sparse positions in a frozen LLM backbone. Each adapter learns to predict the next layer's hidden representation using a stop-gradient self-supervised signal — no extra labels required.

---

## Overview

Standard PEFT methods (LoRA, Adapters, IA³) fine-tune a model with only the task classification loss. SS-ADP-Net adds an auxiliary **layer-prediction loss** at multiple sparse positions in the backbone:

```
Frozen LLaMA Layer l          Frozen LLaMA Layer l+1
        │                              │
        │   SS-ADP Adapter             │
        │  ┌─────────────────────┐     │
        └─►│  down: D → A        │     │
           │  ReLU               │     │
           │  up:   A → D        │     │
           │  pred: ŷ_{l+1}      │     │
           └────────┬────────────┘     │
                    │                  │
                    └──── MSE ─────────┘
                         ▲      stop_gradient
                   updates adapter   (backbone frozen)
```

**Total loss:**

```
L = L_CE  +  λ(t) · L_ADP

λ(t) = min(λ_max,  λ_max · t / warmup_epochs)     # linear warmup
L_ADP = mean over segments of MSE(ŷ_{l+1}, sg(y_{l+1}))
```

The auxiliary signal provides dense supervision from the backbone's own internal representations, improving generalization without modifying the frozen LLM.

---

## Architecture

Three segments are inserted at sparse positions in LLaMA-3-8B (32 layers):

```
Backbone layer:   6   7   8   9  15  16  17  18  24  25  26  32
                  ├───┤               ├───┤       ├──┤
               Segment 0           Segment 1   Segment 2
               depth=2, w=1.0      depth=2, w=1.0  depth=1, w=0.5
               aux_dim=128         aux_dim=128      aux_dim=64

Final classification: mean_pool( hidden[-1] ) → Linear(4096, C)
```

Segment positions cover early, middle, and deep semantic layers. Depth and auxiliary dimension are ablated in experiments.

---

## Baselines

| Method | Trainable Params | Strategy |
|--------|-----------------|----------|
| Frozen Probe | ~8 K | Linear head on last layer only |
| IA³ | ~12 K | Per-dimension scaling of last layer |
| LoReFT | ~41 K | Low-rank linear intervention |
| Deep Supervision | ~33 K | Auxiliary classification heads at 4 layers |
| Houlsby Adapter | ~537 K | Bottleneck FFN inserted after last layer |
| **SS-ADP-Net** | **~10.9 M** | Sparse segmental layer-prediction adapters |

---

## Results

Experiments on 4 text classification benchmarks, 5 random seeds each.  
Backbone: LLaMA-3-8B-Instruct (frozen), features pre-extracted and cached.

### Main Results (Accuracy %, mean ± std across 5 seeds)

| Method | SST-2 | AG News | IMDB | MNLI |
|--------|-------|---------|------|------|
| Frozen Probe | 91.0 ± 0.4 | 89.4 ± 0.5 | 100.0 ± 0.0 | 66.8 ± 0.9 |
| IA³ | — | — | — | — |
| LoReFT | — | — | — | — |
| Deep Supervision | — | — | — | — |
| Houlsby Adapter | — | — | — | — |
| **SS-ADP-Net** | — | — | — | — |

> Results are being populated as experiments complete (120 runs total: 6 methods × 4 datasets × 5 seeds). Table will be updated.

---

## Project Structure

```
SS-ADP-NET/
├── src/
│   ├── model/
│   │   ├── ss_adp_adapter.py     # SSADPAdapter: single-step predictor
│   │   ├── ss_adp_segment.py     # SSADPSegment: multi-layer segment
│   │   └── ss_adp_wrapper.py     # SSADPClassifier: full model
│   ├── baselines/
│   │   ├── frozen_probe.py
│   │   ├── ia3_baseline.py
│   │   ├── loreft_baseline.py
│   │   ├── deep_supervision.py
│   │   └── houlsby_adapter.py
│   ├── data/
│   │   ├── feature_extractor.py  # Extract & cache LLaMA hidden states
│   │   └── cached_dataset.py     # Read cached features for training
│   └── training/
│       ├── trainer.py            # Training loop with resume support
│       └── losses.py             # CE + ADP loss, lambda warmup
├── experiments/
│   ├── extract_features.py       # Step 1: cache backbone features
│   ├── run_main.py               # Step 2: train one method/dataset/seed
│   ├── run_ablation.py           # Ablation study runner
│   └── run_all.py                # Full pipeline orchestrator
├── analysis/
│   ├── collect_results.py        # Aggregate JSONs → LaTeX table
│   ├── plot_results.py           # Generate figures
│   └── stat_tests.py             # Bootstrap significance tests
├── configs/
│   ├── base.yaml                 # Shared hyperparameters
│   └── {sst2,agnews,imdb,mnli}_ss_adp.yaml
├── tests/                        # Unit tests for all modules
├── SS_ADP_Net_Tutorial.ipynb     # Step-by-step tutorial with numerical examples
└── results/main/                 # Result JSONs (committed); *.pt excluded
```

---

## Quickstart

### Requirements

```bash
pip install -r requirements.txt
```

```
torch >= 2.0
transformers >= 4.40
datasets
numpy
scipy
matplotlib
tqdm
pyyaml
```

### Step 1 — Extract backbone features (requires LLaMA-3-8B)

```bash
python experiments/extract_features.py --dataset sst2   --split train
python experiments/extract_features.py --dataset sst2   --split validation
python experiments/extract_features.py --dataset ag_news --split train
# ... repeat for all 4 datasets x 2 splits
```

Features are saved as numpy memmaps under `results/features/` (~300 GB total for all datasets). This step runs once; all training reads from cache.

### Step 2 — Run a single experiment

```bash
python experiments/run_main.py --method ss_adp --dataset sst2 --seed 42 --device cuda
```

Supported methods: `frozen_probe`, `ia3`, `loreft`, `deep_supervision`, `houlsby`, `ss_adp`

Supported datasets: `sst2`, `ag_news`, `imdb`, `mnli`

### Step 3 — Run full pipeline (120 runs)

```bash
python experiments/run_all.py --device cuda
```

The orchestrator skips completed runs automatically (checks for `_result.json`). Training supports **resume after interruption** — if a run is interrupted mid-epoch, restarting will continue from the last completed epoch via `_resume.pt`.

### Step 4 — Analysis

```bash
python analysis/collect_results.py --results_dir results/main --out_dir tables
python analysis/plot_results.py    --tables_dir tables         --out_dir figures
python analysis/stat_tests.py      --results_dir results/main  --tables_dir tables
```

---

## Ablation Study

Five axes are ablated on SST-2 (seed=42):

| Axis | Variants |
|------|---------|
| Segment position | early only, middle only, late only, early+late, all three |
| Segment depth | depth 1 / 2 / 3 |
| Auxiliary dimension | aux 32 / 64 / 128 / 256 |
| Loss lambda | λ = 0.0, 0.05, 0.1, 0.3, 1.0 |
| Number of segments | 1 / 2 / 3 segments |

```bash
python experiments/run_ablation.py --axis segment_position --dataset sst2 --device cuda
```

---

## Tutorial Notebook

`SS_ADP_Net_Tutorial.ipynb` walks through every module with:
- Concrete numerical examples (manual step-by-step tensor traces)
- Stop-gradient gradient flow verification
- Lambda warmup schedule table
- End-to-end toy training demo
- Parameter efficiency comparison across all methods

No LLaMA weights required — runs entirely on toy data.

---

## Citation

> Paper under preparation. Citation will be added upon publication.

---

## License

MIT

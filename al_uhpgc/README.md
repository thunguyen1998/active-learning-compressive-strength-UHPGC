# Active Learning Framework for Compressive Strength Prediction of UHPGC

Official implementation for the manuscript:

> **An Active Learning Framework for Modeling Compressive Strength of
> Concrete: A case study on Ultra-high Performance Geopolymer**
>
> DOI: [to be added upon publication]

---

## Overview

This repository benchmarks four active learning (AL) query strategies for
predicting the compressive strength of ultra-high performance geopolymer
concrete (UHPGC) using Gaussian Process Regression (GPR).

Given the high experimental cost of UHPGC specimens, AL intelligently
selects the most informative samples to label at each iteration —
minimising experimental effort while maximising model performance.

**Four strategies are compared:**

| Strategy    | Selection criterion                            |
|-------------|------------------------------------------------|
| Uncertainty | Highest GPR posterior standard deviation       |
| Greedy X    | Max-min distance in feature space (diversity)  |
| Greedy Y    | Largest deviation from labeled output mean     |
| Random      | Uniform random selection (baseline)            |

---

## Requirements

```bash
pip install -r requirements.txt
```

Tested on Python 3.10+.  Version-pinned dependencies are listed in
`requirements.txt` to ensure reproducibility.

---

## Data Availability

| File | Status |
|------|--------|
| `data/2nd_data.xlsx` | ✅ Included — compiled from published literature |
| `data/Origin_data.xlsx` | 🔒 Not included — original experimental data under access restriction |

The **complete source code** is provided.  The pipeline is fully functional
with any dataset that follows the column format described in `data/README.md`.

To request access to `Origin_data.xlsx` for peer review or academic
collaboration, please contact the corresponding author.

---

## Usage

```bash
python main.py
```

The pipeline runs automatically in five phases:

| Phase | Description |
|-------|-------------|
| 0 | Exploratory Data Analysis — statistics, outlier check |
| 0b | Kernel selection — 5-fold CV comparison of 5 GPR kernels |
| 1 | Main experiment: 20 seeds × 4 strategies × batch size 1 |
| 2 | Wilcoxon signed-rank tests between all strategy pairs |
| 3 | Batch-size sweep: {1, 2, 3, 5, 10} |
| 4 | All figures (learning curves, PCA/t-SNE, SHAP ×4, PDP+ICE) |

A full run log is saved to `outputs/run.log`.

---

## Outputs

All files are written to `outputs/`:

| File | Description |
|------|-------------|
| `eda_statistics.xlsx` | Descriptive statistics for both datasets |
| `kernel_comparison.xlsx` | CV results for 5 GPR kernel candidates |
| `results_main.xlsx` | Raw per-seed per-iteration metrics (batch=1) |
| `summary_main.xlsx` | Mean ± std aggregated across 20 seeds |
| `wilcoxon_tests.xlsx` | Pairwise Wilcoxon p-values (final R²) |
| `results_all_batches.xlsx` | Raw results for all batch sizes |
| `learning_curves_validation.pdf` | Figure 6 — learning curves, validation set |
| `learning_curves_test.pdf` | Learning curves, test set |
| `batch_comparison_validation.pdf` | Figure 7 — batch size comparison |
| `pca_tsne_queried.pdf` | Figure 8 — PCA & t-SNE of queried samples |
| `shap_beeswarm.pdf` | Figure 12 — SHAP beeswarm |
| `shap_bar.pdf` | Mean \|SHAP\| feature ranking |
| `shap_dependence.pdf` | SHAP dependence plots — top 4 features |
| `shap_waterfall.pdf` | SHAP waterfall for a representative sample |
| `pdp_ice.pdf` | Figure 13 — PDP with ICE curves |
| `gpr_uncertainty_final_model.pkl` | Serialised final GPR model |
| `run.log` | Full timestamped log of the run |

---

## Key Configuration

All experiment settings are centralised in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `N_SEEDS` | 20 | Number of random experiment seeds |
| `BASE_SEED` | 42 | Base random seed |
| `MAX_ITERS` | 30 | Maximum AL iterations per run |
| `BATCH_SIZE` | 1 | Default samples queried per iteration |
| `BATCH_SIZES` | [1,2,3,5,10] | Batch sizes for sweep experiment |
| `VAL_SIZE` | 10 | Samples held out for validation (from Origin) |
| `SEC_SPLIT` | 0.30 | Test fraction of Secondary dataset |
| `N_RESTARTS` | 5 | GPR kernel optimizer restarts |
| `EARLY_STOP_DELTA` | 1e-4 | Min mean ΔR² to continue AL loop |
| `EARLY_STOP_PATIENCE` | 5 | Consecutive iterations below delta before stopping |

---

## Preprocessing

**Scaler: StandardScaler** (zero mean, unit variance) fitted exclusively on
the secondary training split.

StandardScaler is used in preference to MinMaxScaler because GPR kernels
measure distances in feature space; zero-mean unit-variance features ensure
that all features contribute proportionally to the kernel regardless of their
physical scale (kg/m³, mol/L, days, …).

**Leakage prevention — verified by assertion:**

1. `Origin_data.xlsx` is split into **validation** and **pool** before the
   scaler is fitted.
2. StandardScaler is fit **exclusively** on the secondary training split.
3. Validation and pool sets are only **transformed**, never used to fit the scaler.
4. An `assert` in `make_splits()` verifies that X_train has column mean ≈ 0
   and std ≈ 1 after scaling; if violated, an informative error is raised.
5. Pool labels are revealed **one batch at a time** during the AL loop.

---

## Kernel Selection

`src/model.py::compare_kernels()` evaluates five kernels via 5-fold CV:

- RationalQuadratic + WhiteKernel  *(used in paper)*
- RBF + WhiteKernel
- Matérn-1.5 + WhiteKernel
- Matérn-2.5 + WhiteKernel
- DotProduct + WhiteKernel

Results are saved to `outputs/kernel_comparison.xlsx`.

---

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

Tests cover: data splitting, no-leakage assertion, all four query strategies
(contract + correctness), metric computation, model save/load, AL loop records,
and early stopping logic.

---

## Project Structure

```
.
├── config.py                  # All hyper-parameters and paths
├── main.py                    # Entry point
├── requirements.txt
├── data/
│   ├── README.md              # Column format specification
│   ├── 2nd_data.xlsx          # Secondary dataset (included)
│   └── Origin_data.xlsx       # Experimental dataset (NOT included)
├── src/
│   ├── data_loader.py         # Loading, EDA, StandardScaler splits
│   ├── model.py               # GPR factory, kernel CV, metrics, persistence
│   ├── strategies.py          # 4 AL query strategies
│   ├── al_loop.py             # AL loop with early stopping & checkpointing
│   ├── aggregation.py         # Mean/std summary, Wilcoxon tests
│   └── plotting.py            # All figures (learning curves, SHAP, PDP+ICE)
├── tests/
│   ├── test_data_loader.py
│   ├── test_strategies.py
│   ├── test_model.py
│   └── test_al_loop.py
└── outputs/                   # Auto-created; all results saved here
```

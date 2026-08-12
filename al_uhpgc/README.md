# An Active Learning Framework for Modeling Compressive Strength of UHPG

Reproducible code for:

> Nguyen, H. A. T., Jeong, M., Yuk, S., Ahn, Y., Lee, H., Pham, D. H.
> *An Active Learning Framework for Modeling Compressive Strength of Concrete:
> A case study on Ultra-high Performance Geopolymer.*
> Construction and Building Materials (2026).

This repository consolidates the study's analysis code (previously split
across several exploratory notebooks) into a single, clean, reproducible
pipeline. Running `run_all.py` regenerates the data-driven **figures** and
**tables** in the manuscript from the raw secondary and experimental
datasets.

## ⚠️ Data availability

This repository ships with the **secondary dataset only**
(`data/secondary_data.xlsx`, 191 samples extracted from published
literature). The **experimental (laboratory-generated) dataset** — 40
in-house UHPG mixtures — **cannot be publicly shared** by the authors and is
therefore **not included** in this Git repository (`data/experimental_data.xlsx`
is listed in `.gitignore`).

To run the full pipeline (`run_all.py`) end-to-end yourself, you need to
supply your own file at `data/experimental_data.xlsx`, in the same 13-feature
+ `CS` column format as `secondary_data.xlsx` (see Table 1/2 in the
manuscript for the exact column definitions and units). Without it, any
step that touches the experimental/candidate-pool/validation data
(Sections 2a–4, i.e. everything except Table 1 and the secondary-dataset
half of Figure 4) cannot be run.

If you only need the secondary-dataset description (Table 1), that part
runs with no additional data.

## What this reproduces

| Manuscript item | Output |
|---|---|
| Table 1 — secondary dataset statistics | `tables/table1_secondary_dataset_stats.xlsx` |
| Table 2 — experimental dataset statistics | `tables/table2_experimental_dataset_stats.xlsx` |
| Figure 4 — distribution comparison | `figures/fig04_distributions_secondary_vs_experimental.png` |
| Figure 5 — learning curve, no secondary data | `figures/fig05_learning_curve_no_secondary.png` |
| Figure 6 — learning curve, with secondary data | `figures/fig06_learning_curve_with_secondary.png` |
| Figure 7 — R²/RMSE at 5/15/30 queries | `figures/fig07_r2_rmse_5_15_30_queries.png` |
| Table 4 / Figure 8 — Wilcoxon rank-biserial effect sizes | `tables/table4_wilcoxon_effect_sizes.xlsx`, `figures/fig08_rank_biserial_effect_sizes.png` |
| Figure 9 — PCA / t-SNE of first 5 queries | `figures/fig09_pca_tsne_first5_queries.png` |
| Figure 10 — sample-selection behavior | `figures/fig10_sample_selection_behavior.png` |
| Table 5 — reliability of uncertainty acquisition | `tables/table5_uncertainty_reliability.xlsx` |
| Figures 11–12 — query batch-size effects | `figures/fig11_batch_size_uncertainty.png`, `figures/fig12_batch_size_greedy_y.png` |
| Figure 13 — SHAP summary | `figures/fig13_shap_summary.png` |
| Figure 14 — PDP + ICE | `figures/fig14_pdp_ice_all_features.png` |
| Figure 15 — clustered SHAP by binder system (one file per feature) | `figures/fig15/*.pdf` |
| Figure 16 — SHAP waterfall (2 samples) | `figures/fig16_waterfall_sample1.png`, `fig16_waterfall_sample2.png` |



## Project layout

```
├── data/
│   ├── secondary_data.xlsx        # 191 samples from published literature (included)
│   └── experimental_data.xlsx     # 40 in-house lab samples (NOT included -- see above)
├── src/
│   ├── config.py                  # all manuscript parameters in one place
│   ├── data_utils.py              # loading + seeded train/pool/val splits
│   ├── gpr_model.py               # Rational-Quadratic + White-kernel GPR
│   ├── query_strategies.py        # Uncertainty / Greedy X / Greedy Y / Random
│   ├── al_engine.py               # the AL loop (with- and without-secondary modes)
│   ├── stats_utils.py             # Wilcoxon effect sizes (Table 4), reliability metrics (Table 5)
│   ├── carbon_time.py             # optional Table-6-style time/CO2/waste calculator (not run by default)
│   ├── interpretation.py          # SHAP, PDP+ICE, clustered SHAP, waterfall
│   └── plotting.py                # figure-drawing code (Table 1/2 stats + Fig. 4-12)
├── run_all.py                     # orchestrates the pipeline (Tables 1/2/4/5, Figures 4-16)
├── requirements.txt
└── outputs/                       # created on first run
    ├── figures/                   # PNG (+ fig15/ subfolder of per-feature PDFs)
    └── tables/                    # XLSX (Tables 1, 2, 4, 5 only)
```

## Quick start

```bash
pip install -r requirements.txt
# place your own experimental_data.xlsx under data/ (see "Data availability" above)
python run_all.py
```

This runs the manuscript's full settings (20 random seeds, 5 GPR optimizer
restarts). On a laptop CPU this takes roughly 30–90 minutes because of the
GPR refits (retrained from scratch at every AL iteration, as in the
manuscript) across 20 seeds × 4 strategies × multiple configurations.

For a fast sanity check (~2 minutes) that only verifies the pipeline runs
end-to-end (results will look noisier — this is *not* meant to reproduce
publication-quality figures):

```bash
python run_all.py --quick
```

Or choose your own trade-off:

```bash
python run_all.py --seeds 10 --restarts 2
```

## Method summary

* **Model**: Gaussian Process Regression with a Rational-Quadratic + White
  kernel (Eq. 3–4), 5 random restarts of the log-marginal-likelihood
  optimizer, retrained from scratch after every query.
* **Data**: a 191-sample secondary dataset (70/30 train/test) used to
  initialize the model, and a 40-sample experimental dataset split into a
  30-sample candidate pool and a 10-sample hold-out validation set. All
  splits and the `StandardScaler` are seeded and leakage-free (scaler fit
  on the secondary training subset only).
* **Query strategies**: Uncertainty (max predictive std), Greedy X
  (feature-space diversity), Greedy Y (target-space diversity), Random —
  see Eq. 5–7.
* **Evaluation**: R² and RMSE on the secondary test set and the
  experimental validation set, aggregated across 20 seeds.
* **Interpretation**: SHAP + PDP/ICE on the Uncertainty-strategy model
  (batch k=1) at the 5th query iteration, as used in the manuscript.

## Citation

If you use this code, please cite the original manuscript above.

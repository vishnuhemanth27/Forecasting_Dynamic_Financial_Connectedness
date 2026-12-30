# Forecasting Dynamic Financial Connectedness: A Residual Approach Beyond Rolling-Window Persistence

Replication code and results for the paper.

The repository contains the forecasting notebooks and the archived results behind every table and figure in the paper. The processed return data are not in the repository; they are available from the authors on request (see Setup). With the archived results, each number can be checked and each figure redrawn in a few minutes on a CPU. The notebooks re-estimate everything from the data (several hours on a CPU; a GPU is optional and only speeds up the neural models).

## Contents

```
.
├── README.md                     this guide
├── requirements.txt
├── data/returns_hourly_core.npz  hourly returns, 10 assets, 2022–2024 (26,303 x 10); available on request (see Setup)
├── core_forecasting.ipynb        main hourly experiments: 72 configurations, all benchmarks and residual models
├── neural_forecasting.ipynb      LSTM post-processing and the ResidualAI-TCN experiment
├── dy_diagnostics/               paired inference, intensity/allocation and feature-group diagnostics
├── results/                      archived results of the main text (see RESULTS_MAP.csv)
│   ├── forecasting/  calibration/  inference/  diagnostics/  neural/  summaries/
├── figures_revised/              Figures 1–5 (PDF + PNG)
├── config/                       protocol manifests (grids, splits, data checksum, environment)
├── scripts/                      checks, figure regeneration, notebook runner
├── tests/                        unit tests for dy_diagnostics
├── RESULTS_MAP.csv               paper claim -> result file
└── AblationTests/                Appendix A (additional ablations)
    ├── Alt_Residual_DY_Connectedness_Complete_Experiments_SUBMISSION_AUDIT.ipynb   A.1 window-mean / window-median fill (hourly)
    ├── DY_Connectedness_Complete_Experiments_DAILY_TEST.ipynb                      A.2 daily data
    ├── results_reported_window_fill_revised.py                                     A.1 tables (Tables 14–17)
    ├── results_reported.py, results_reported_daily_analysis.py                     A.2 tables
    ├── regenerate_ablation_figures_revised.py                                      Figures 6–9
    ├── data/                     returns_hourly_core.npz (same file as above), returns_daily_core.npz; available on request
    ├── results/                  archived appendix results
    └── figures_revised/          Figures 6–9 (PDF + PNG)
```

## Setup

The archived runs used Python 3.9 and 3.11 (versions are recorded in `config/` and in each results folder); any recent Python 3 with the packages in `requirements.txt` works.

```bash
pip install -r requirements.txt
```

**Data.** The processed return data are available from the authors on request, as `replication_data.zip`. Unzip it at the repository root:

```bash
unzip replication_data.zip
```

This creates `data/returns_hourly_core.npz`, `AblationTests/data/returns_hourly_core.npz` (the same file) and `AblationTests/data/returns_daily_core.npz`. Their SHA-256 values are recorded in `config/core_protocol_manifest.json` (hourly) and `AblationTests/results/dy_daily_publication/protocol_manifest.json` (daily), and `scripts/verify_results.py` checks the hourly file. The data are needed by the Table 1 snippet, all notebooks and the data checks in `scripts/verify_results.py` (skipped when the file is absent); all other steps in Section 1 use only the archived results.

Run every command from the repository root unless a step says `cd AblationTests`.

## 1. Check the paper's numbers and redraw the figures (minutes)

```bash
python -m unittest discover -s tests -v         # unit tests for the diagnostics
python scripts/verify_results.py                # checks the headline numbers against the archived results
python scripts/regenerate_manuscript_figures.py # Figures 1–5 -> figures_revised/

cd AblationTests
python results_reported_window_fill_revised.py # Appendix A.1 Tables 14–17 -> results/dy_alternate_residuals_publication/reported_tables/
python results_reported.py                      # Appendix A.2 tables -> results/dy_daily_publication/reported_tables/
python results_reported_daily_analysis.py       # A.2 per-configuration SW0-vs-persistence table
python regenerate_ablation_figures_revised.py   # Figures 6–9 -> figures_revised/
```

No model is refitted in this step.

**Definitions used throughout.** Skill of model *m* against a benchmark *b* in one configuration (p, W, q) is `100 × (1 − MAE_m / MAE_b)`. Tables report the unweighted mean (or median, min, max) of this per-configuration skill over the 72 configurations (or over the 9 (p, W) pairs at one horizon q). A *win* is a configuration with skill > 0. All counts of significant results use the families stated in the paper.

## 2. Where each table and figure comes from

Paths under `results/` are relative to the repository root; paths under `AblationTests/` are relative to that folder.

| Paper item | Source | Notes |
|---|---|---|
| Table 1 (descriptive statistics) | `data/returns_hourly_core.npz` | see the snippet below |
| Table 2 (design settings) | `config/core_protocol_manifest.json`, configuration cell of `core_forecasting.ipynb` | |
| Table 3, Table 6, Table 7, Figure 2 | `results/forecasting/DY_submission_72_config_supplement.csv` | per-configuration errors and skills of persistence, SW0 and ResidualRaw |
| Table 4, Table 8, Figure 1 | `results/calibration/DY_constant_correction_full_72.csv`, `DY_constant_correction_by_horizon.csv` | training-only mean-matrix and median-TCI corrections |
| Table 5, Table 11 | `results/forecasting/core_core_model_results.csv` | all models, all 72 configurations; directional accuracies in `*_dir_acc` and `prevdir_*` columns |
| Section 5.2, Figure 3 (diagonal / off-diagonal, intensity / allocation) | `results/diagnostics/intensity_allocation_counterfactuals.csv` | |
| Table 9; Section 5.7 (raw + network vs ResidualRaw) | `results/inference/core_dependence_aware_inference.csv` | HAC (168 lags), block bootstrap, BH over the 288 tests |
| Section 5.4 (14 representative configurations, block lengths 72/168/336) | `results/neural/tcn_robustness_block_lengths.csv`, `results/calibration/DY_representative_RR_vs_constant_TCI_inference.csv` | |
| Table 10, Section 5.5 | `results/inference/RR_vs_training_median_paired_inference.csv` | BH over the 72 TCI tests |
| Section 5.6, Figure 4 (large transitions, tails) | `results/forecasting/core_large_transition_results.csv`, `results/diagnostics/tail_error_diagnostics.csv` | |
| Section 5.7 (feature groups) | `results/diagnostics/feature_group_ablations_representative.csv` | (p, W) = (2, 720), q ∈ {10, 22, 72} |
| Table 12 (LSTM) | `results/neural/tcn_lstm_existing_multiseed_summary.csv`, `results/neural/lstm_multiseed_results.csv` | |
| Table 13, Section 5.9, Figure 5 (TCN vs ridge) | `results/neural/tcn_matched_ridge_results.csv`, `tcn_residual_ai_dependence_aware_inference.csv`, `tcn_robustness_event_thresholds.csv` | |
| Appendix A.1: Tables 14–17, Figures 6–7 | `AblationTests/results/dy_alternate_residuals_publication/reported_tables/` (written by `results_reported_window_fill_revised.py` from `dy_alternate_residuals_publication/` (window mean) and `dy_alternate_residuals_median_publication/` (window median)) | the median-correction column of Table 17 is Table 8's |
| Appendix A.2: Table 18 | configuration cell of the daily notebook, `AblationTests/results/dy_daily_publication/protocol_manifest.json` | |
| Appendix A.2: Table 19 | `AblationTests/results/dy_daily_publication/reported_tables/table3_baselines_vs_persistence.csv` | written by `results_reported.py` |
| Appendix A.2: Table 20 and text | `.../reported_tables/table4_all_models_vs_SW0.csv`, `.../reported_tables/sw0_skill_vs_persistence_every_config.csv` | |
| Appendix A.2: Table 21, Figures 8–9 | `.../reported_tables/table6_RR_skill_vs_horizon.csv`, `AblationTests/results/dy_daily_publication/consolidated_skill_table.csv` | |

Figure files: Figure 1 `fig1_RR_vs_training_median`, Figure 2 `fig2_residualraw_scalar_matrix`, Figure 3 `fig2_diagonal_vs_offdiagonal`, Figure 4 `fig3_event_vs_ordinary`, Figure 5 `fig4_tcn_vs_ridge` (all in `figures_revised/`); Figure 6 `SWM_TCI_skill_vs_q`, Figure 7 `SWM_matrix_skill_vs_q`, Figure 8 `daily_TCI_skill_vs_q`, Figure 9 `daily_matrix_skill_vs_q` (in `AblationTests/figures_revised/`). `figures_revised/fig1_tci_skill_by_horizon` is an extra chart drawn by the same script; it is not in the paper.

Table 1, in percent (sample standard deviation; bias-adjusted skewness and excess kurtosis):

```python
import numpy as np, pandas as pd
z = np.load("data/returns_hourly_core.npz")
r = pd.DataFrame(z["returns"].astype(float) * 100, columns=z["assets"])
print(pd.DataFrame({"Mean": r.mean(), "Std": r.std(), "Min": r.min(), "Max": r.max(),
                    "Skew": r.skew(), "ExKurt": r.kurt()}).round(4))
```

## 3. Re-estimate the results from the data (hours)

### Main text

```bash
python scripts/run_notebook.py --mode quick         # reduced grid: wiring check only, minutes
python scripts/run_notebook.py --mode publication   # full 72-configuration grid
```

The publication run executes `core_forecasting.ipynb` and writes `results/core_forecasting_run/` (model results, inference, large transitions), `results/calibration_run/` and `results/diagnostics_run/`. The archived equivalents are `results/forecasting/core_*.csv`, `results/inference/`, `results/calibration/` and `results/diagnostics/`.

**LSTM (Table 12).** Set `RUN_LSTM = True` in the configuration cell of `core_forecasting.ipynb` before the publication run. It trains the 15 networks (W ∈ {360, 720, 1080} × seeds {11, 22, 33, 44, 55}) and writes `lstm_multiseed_results.csv` and `lstm_W*_seed*/` to `results/core_forecasting_run/`.

**ResidualAI-TCN (Table 13, Figure 5).** Run `neural_forecasting.ipynb` after the main publication run, with `RUN_MODE = "representative"` in its configuration cell: this is the paper's design (all eight horizons at (p, W) = (2, 720) plus (1, 360) and (3, 1080) at q ∈ {10, 44, 168}; seeds 11, 33, 55). It reads `results/core_forecasting_run/` and, for the LSTM summary, `results/lstm_forecasting_run/` (copy the LSTM files there). Output: `results/neural_forecasting_representative/`.

### Appendix A.1: window-mean and window-median fill (hourly)

```bash
cd AblationTests
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    Alt_Residual_DY_Connectedness_Complete_Experiments_SUBMISSION_AUDIT.ipynb \
    --output Alt_Residual_executed_mean.ipynb
```

`WINDOW_FILL = "mean"` (the default, in the configuration cell) fills the unknown returns of the shifted window with the window mean (SWM; models `WMResidual*`) and writes `results/dy_alternate_residuals_publication/`. Set `WINDOW_FILL = "median"` and run again for the window-median fill (SWMed; models `MedResidual*`), written to `results/dy_alternate_residuals_median_publication/`. Both runs use the main-text grid (72 configurations, H = 24) and take several hours each on a CPU; `RUN_MODE = "quick"` in the same cell runs a reduced grid in about a minute as a wiring check. Then run `python results_reported_window_fill_revised.py` to rebuild Tables 14–17. The `WINDOW_FILL` switch and the window-median fill were added to this notebook for the replication package; with `WINDOW_FILL = "mean"` the notebook computes exactly what it did before. The archived results in both folders were produced by this notebook (Linux, Python 3.11; see each folder's `protocol_manifest.json`). Each archived folder holds `core_model_results.csv` (every model in every configuration, the input to Tables 14–17), `consolidated_skill_table.csv` and `protocol_manifest.json`; a full run also writes diagnostic files that the paper does not use.

### Appendix A.2: daily data

```bash
cd AblationTests
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    DY_Connectedness_Complete_Experiments_DAILY_TEST.ipynb --output DAILY_TEST_executed.ipynb
python results_reported.py
python results_reported_daily_analysis.py
```

Writes `results/dy_daily_publication/` (a few minutes on a CPU). The tables in Section 1 are then rebuilt from the new run.

## Data

The data files come from `replication_data.zip` (see Setup). `data/returns_hourly_core.npz` holds three arrays: `returns` (26,303 × 10, float32, decimal hourly log returns), `timestamps` (Unix seconds, UTC) and `assets` (BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, ADAUSDT, DOGEUSDT, AVAXUSDT, LINKUSDT, LTCUSDT). The sample runs from 2022-01-01 00:59 to 2024-12-31 23:59 UTC. Hourly returns are sums of one-minute log returns computed from Binance Vision one-minute close prices (Section 4 of the paper). Adjacent timestamps are one hour apart except around 2023-03-24 (11:59 → 12:39 → 14:59 UTC), which is why there are 26,303 rather than 26,304 observations. The SHA-256 of the file is recorded in `config/core_protocol_manifest.json`.

`AblationTests/data/returns_daily_core.npz` (1,096 × 10) holds the UTC-day sums of the hourly returns. Raw price data are not included; their use is subject to the data provider's terms.

## Notes

- The archived results were produced on different machines and library versions; re-running on another platform can change results in about the sixth decimal. The direct-S ridge benchmark (`DirectS_Ridge`) is ill-conditioned and is more sensitive: its errors can move by up to about 2%.
- The notebooks cache each rolling connectedness sequence in `results/cache/` in single precision and use the cached copy on later calls. A run that reads the cache therefore differs from a fresh run in about the fifth significant digit. Delete `results/cache/` to recompute from scratch.
- Several archived files were assembled from the notebook outputs by post-processing steps that are not part of this repository, so their columns differ from what a fresh run writes: `results/forecasting/DY_submission_72_config_supplement.csv`, `results/calibration/DY_constant_correction_full_72.csv`, `results/calibration/DY_constant_correction_summary.csv`, `results/calibration/DY_representative_*.csv` and `results/summaries/`. `scripts/verify_results.py` checks these archived files; it does not read a fresh run.
- In a fresh run of `core_forecasting.ipynb`, the supplement written by its audit cell (`DY_submission_72_config_supplement.csv` in `results/calibration_run/`) has four rows per configuration, one per row of the inference table (TCI and matrix; ResidualRaw vs SW0 and ResidualRawStructure vs ResidualRaw). Its filter tests the lower-case column names `model_a` and `model_b`, while the inference table uses `model_A` and `model_B`. The error columns are correct; the archived supplement has one row per configuration.
- `dy_diagnostics` adds the training-mean matrix correction to `TCI_skill_by_horizon.csv` only if `reference_outputs/DY_constant_correction_by_horizon.csv` exists; the same numbers are in `results/calibration/DY_constant_correction_by_horizon.csv`.
- Neural-network checkpoints and origin-level neural predictions are not included (see the paper's data and code availability statement); Tables 12–13 are supported by the archived summaries in `results/neural/`.

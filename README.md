# Intraday Volatility Forecasting

IEOR 4525 (Machine Learning) team project, Fall 2026.

**Question.** How well can recent trading activity, bid–ask behavior, cross-asset
information and time-of-day effects predict an asset's realized volatility over the
next H = 5, 15 or 30 minutes? The data are one-minute trade, bid and ask bars for
17 U.S.-listed stocks from January to August 2021. We compare a historical-volatility
baseline, Ridge, Lasso and XGBoost, each trained three ways: one model per asset,
one pooled model, and a pooled model with asset-normalized features. Models are
tuned on expanding-window folds (March to June) and tested once on July.

**Report:** [`docs/final_report.md`](docs/final_report.md)

## How to run

1. Install dependencies: `pip install -r requirements.txt`
2. Download the course data from Canvas and place the 17 CSV files in `data/raw/`.
3. Run the pipeline in order:

| Step | Command | Output |
|:--|:--|:--|
| Clean and merge trade/bid/ask data | `python src/data_cleaning.py` | `data/clean/*.parquet` (about 1 min) |
| Exploratory figures | `python src/eda.py` | `outputs/figures/`, `outputs/tables/` |
| Target and trade features | `python src/trade_features.py` | `data/features/trade_features.parquet` |
| Target diagnostics (optional) | `python src/trade_diagnostics.py` | `outputs/tables/`, `outputs/figures/` |
| Quote, calendar and cross-asset features | `python src/quote_features.py` | `data/features/quote_features.parquet` |
| Validation folds | `python src/splits.py` | `outputs/tables/fold_*.csv` |
| Baseline, Ridge, Lasso (folds 1–4) | `python src/linear_models.py` (`--no-quote` for the quote ablation) | `results/` |
| XGBoost (folds 1–4) | `python src/xgb_models.py` (`--no-quote` for the ablation, `--loao` for leave-one-asset-out) | `outputs/predictions/`, `outputs/tables/xgb_*.csv` |
| Final July test (run once) | `python src/linear_models.py --final` and `python src/xgb_models.py --final` | `*_final` files |
| XGBoost figures | `python src/xgb_figures.py` | `outputs/figures/` |
| Evaluation tables and figures | `python src/evaluation.py` | `outputs/tables/eval_*.csv`, `outputs/figures/` |

The full CV runs take about an hour each for the linear models and 40 minutes for
XGBoost on a laptop. `data/`, `results/` and `outputs/predictions/` are
git-ignored; the summary tables cited in the report are in `outputs/tables/`
(linear model summaries: `linear_summary_cv*.csv`, `linear_summary_final*.csv`).

## Documents

| Doc | Contents |
|---|---|
| [`docs/final_report.md`](docs/final_report.md) | Final report |
| [`docs/data_handoff.md`](docs/data_handoff.md) | Cleaned data schema, rules for targets and features, known data issues, prediction file format |
| [`docs/trade_features.md`](docs/trade_features.md) | Targets and trade features, fold-specific high-volatility labels |
| [`docs/quote_features.md`](docs/quote_features.md) | Quote, calendar and cross-asset features; validation folds |
| [`docs/xgb_models.md`](docs/xgb_models.md) | XGBoost models, quote ablation and leave-one-asset-out |

## Repository layout

```
data/
  raw/          course CSVs (one per asset; trade | bid | ask blocks)
  clean/        cleaned 390-minute regular-hours grid, one parquet per asset
  features/     targets and features
src/
  config.py                                      shared constants (horizons, ε, windows)
  data_cleaning.py, eda.py, evaluation.py        A
  trade_features.py, trade_diagnostics.py        B
  quote_features.py, splits.py                   C
  linear_models.py                               D
  xgb_models.py, xgb_figures.py                  E
results/        linear model predictions and per-run summaries (not tracked)
outputs/
  predictions/  XGBoost predictions (not tracked)
  tables/       metrics and diagnostics tables cited in the report
  figures/      figures in the report
docs/           report and handoff notes
tests/          leakage and model tests
```

## Team

| Member | Scope |
|:--|:--|
| Angie Cheong (A) | Data cleaning and evaluation |
| Tian Lu (B) | Volatility target and trade features |
| Weihang Huang (C) | Quote, calendar and cross-asset features; validation splits |
| Sumin Hong (D) | Baseline, Ridge and Lasso; report lead |
| Manyun Chen (E) | XGBoost, quote-feature ablation and leave-one-asset-out |

## Validation rules

- Folds are calendar months with an expanding training window and a gap of at
  least H minutes; rows are never shuffled.
- Imputation, scaling, normalization, tuning and high-volatility cutoffs are fit
  on each fold's training rows only.
- July was run once, after all modeling choices were fixed.

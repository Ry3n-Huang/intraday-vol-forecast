# Intraday Volatility Forecasting

IEOR 4525 (Machine Learning) team project, Fall 2026.

**Question.** How well can recent trading activity, bid–ask behavior, cross-asset
information and time-of-day effects predict an asset's realized volatility over the
next H = 5, 15 or 30 minutes? The data are one-minute trade, bid and ask bars for
17 U.S.-listed stocks from January to August 2021. We compare a historical-volatility
baseline, Ridge, Lasso and XGBoost, each trained three ways: one model per asset,
one pooled model, and a pooled model with asset-normalized features.

## Documents

| Doc | Read it if you… |
|---|---|
| [`docs/data_handoff.md`](docs/data_handoff.md) | use the cleaned data: schema, rules for targets and features, known data issues, prediction file format |
| [`docs/trade_features.md`](docs/trade_features.md) | use B's targets and trade features, join C's table, or build fold-specific high-volatility labels |
| [`docs/quote_features.md`](docs/quote_features.md) | use C's quote, calendar and cross-asset features, or the validation folds |
| [`docs/final_report.md`](docs/final_report.md) | write the report: section owners and `TODO`s |

## Setup

```bash
pip install "pandas>=2.0" pyarrow numpy matplotlib scikit-learn xgboost
# unzip the course data (17 CSVs) into data/raw/
python src/data_cleaning.py        # writes data/clean/*.parquet (~1 min)
python src/eda.py                  # EDA figures -> outputs/figures/, tables -> outputs/tables/
python src/trade_features.py       # B: targets + predictors -> data/features/trade_features.parquet
python src/trade_diagnostics.py    # B: label coverage, training distribution and validation window study
python src/quote_features.py       # C: quote, calendar, cross-asset predictors -> data/features/quote_features.parquet
python src/splits.py               # C: fold coverage tables -> outputs/tables/
```

The `data/raw`, `data/clean` and `data/features` folders are git-ignored, so
everyone regenerates the data locally.

## Repository layout

```
data/
  raw/          course CSVs (one per asset; trade | bid | ask blocks)
  clean/        cleaned 390-minute regular-hours grid, one parquet per asset   ← A
  features/     targets + features                                            ← B, C
src/
  data_cleaning.py, eda.py                                                    ← A
  (config.py, features, splits, models, evaluation …)
outputs/
  predictions/  model predictions (format: docs/data_handoff.md §5)           ← D, E
  tables/       metrics and diagnostics tables                                ← A
  figures/      plots                                                         ← A
docs/           handoff notes and report draft
notebooks/      exploration
```

## Team & status

| Role | Scope | Status |
|---|---|---|
| A | Data cleaning + evaluation | ✅ cleaning (all 17 assets) · ✅ EDA · ⏳ evaluation code |
| B | Target + trade features | ✅ targets (5/15/30 min) · ✅ trade features · ✅ window sensitivity · ✅ report sections |
| C | Quote, calendar, cross-asset features + splits | ✅ |
| D | Baseline, Ridge, Lasso + report lead | ⏳ |
| E | XGBoost + extra experiments | ⏳ |

Please update your own row when your status changes.

## Workflow

- One branch per role, e.g. `a/data-cleaning-evaluation`. Merge to `main` through pull requests.
- Tune on the validation folds only. Run the **July test once**, after all modeling choices are locked.
- Shared constants (horizons, ε, windows) live in `src/config.py` (owned by B).

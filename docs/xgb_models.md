# XGBoost and extra experiments (Role E)

**Code:** [`src/xgb_models.py`](../src/xgb_models.py) · **Tests:** `tests/test_xgb_models.py`

Run from the repository root after B's and C's feature files exist.

```bash
python src/xgb_models.py --quick            # fold 1, one parameter set (sanity check)
python src/xgb_models.py                    # folds 1-4, 3 pipelines, regression + classifier
python src/xgb_models.py --no-quote         # same, trade-only features (quote ablation)
python src/xgb_models.py --loao             # leave-one-asset-out, fold 4, all 17 stocks
python src/xgb_models.py --final            # July test fold, run once at the end
python src/xgb_figures.py                  # report figures 7.3 and 8.1
python -m unittest tests.test_xgb_models
```

## What is fitted

| Item | Choice |
|---|---|
| Regression target | `y_log_rv_{H}m` from B; H = 5, 15, 30 |
| Classification target | top-decile `rv_fwd_{H}m`, per-asset cutoff from the fold's training rows (`src/high_volatility.py`); pooled cutoff in leave-one-asset-out |
| Features | all 112 `x_*` columns (`feature_set = all`) or the 75 non-`x_q_*` columns (`no_quote`). No imputation: trees route missing values natively. |
| Folds | C's `iter_folds`; same rows as the linear models |
| Tuning | inside each training fold: the last 15% of training days (with the H-minute gap) are the early-stopping set; the grid is depth 4/6/8 with `min_child_weight` 50/50/200, learning rate 0.05, 80% row and column subsampling. The best setting is refit on all training rows with its early-stopped number of rounds. |
| Pipelines | `per_asset`: one model per stock. `pooled`: one model, no asset identity. `pooled_norm`: features z-scored per asset with training statistics (calendar columns excluded) plus the ticker as a native categorical feature. |

Hyperparameters chosen per fit are in `outputs/tables/xgb_params*.csv`; gain
importances of the pooled models are in `outputs/tables/xgb_importance*.csv`.

## Leave-one-asset-out (`--loao`)

For each held-out stock, one pooled model is trained on the other 16 stocks in
the fold's training period and scored on the held-out stock in the fold's
evaluation month (default fold 4, so June). Following `docs/quote_features.md`
and `docs/trade_features.md`, the strict version:

1. rebuilds the `x_xs_*` cross-asset features with
   `build_cross_asset_features(clean, exclude=(held_out,))`, so the held-out
   stock contributes to nobody's market average;
2. refits the log-RV offsets with `fit_rv_epsilons` on the other 16 stocks and
   recomputes `y_true`, `y_pred` and the baseline on that scale;
3. uses a pooled high-volatility cutoff (`high_vol_labels(..., pooled=True)`).

`--loao-lenient` skips steps 1 and 2 for a quick comparison. The pipeline name
in the output is `loao`.

## Outputs

`outputs/predictions/xgb_{pipeline}_H{H}[_noquote][_final].parquet`, one row per
scored origin, in A's format (`docs/data_handoff.md` §5):

| Column | Notes |
|---|---|
| `asset`, `ts`, `H`, `model` (`xgb`), `pipeline`, `fold`, `feature_set` | keys |
| `y_true`, `y_pred` | log RV; `y_pred` NaN if the regression fit was skipped |
| `hv_true` | nullable 0/1 top-decile label |
| `hv_prob` | classifier probability; NaN if not fitted (fewer than 50 positives) |

`outputs/tables/xgb_summary*.csv` is a quick check (RMSE, MAE, R² vs the
historical baseline, Spearman rank correlation, PR-AUC); A's evaluation module
produces the report tables.

## Notes for the report

- With the per-asset cutoff the high-volatility share in the evaluation month
  differs from 10% (C's note): 16% in March, 2–5% in April–June. PR-AUC must be
  read against `hv_share` in the summary table.
- A held-out stock can have very few positives under the pooled cutoff (TSLA in
  June: 1%), so leave-one-asset-out PR-AUC is noisy.
- Quote ablation (folds 1-4, R² vs baseline, `all` minus `no_quote`): H5
  +0.00/+0.01/+0.00, H15 +0.01/+0.03/+0.01, H30 +0.01/+0.04/+0.02 for
  per_asset/pooled/pooled_norm. Quote features help most in the plain pooled
  model at longer horizons; per-asset normalisation plus the ticker recovers
  most of that gain without them.
- Leave-one-asset-out (fold 4, June; `outputs/tables/xgb_loao_by_asset.csv`):
  median R² vs baseline across held-out stocks is 0.42/0.34/0.31 for
  H5/15/30, against 0.43/0.37/0.37 for the in-sample pooled model on the same
  rows. The pooled total (0.39/0.21/0.10) is pulled down by a few stocks with
  negative R² at H15-H30: UBS, AMZN, ZNGA and TGP. Their predictions are
  biased upward by 0.1-0.3 log units (UBS and AMZN are the two quietest stocks
  in June, TGP the most irregular), i.e. an unseen stock's volatility *level*
  is not transferable, while its *ranking* is (rank correlation of the
  held-out model beats the baseline for all 17 stocks at H15 and 15 of 17 at H30). A natural
  fix for unseen assets is to model the deviation from the historical-vol
  baseline instead of the level.
- Runtime on an Apple-silicon laptop: `--quick` (fold 1, all stocks, three
  horizons, one parameter set, both tasks) takes about 2 minutes. The full grid
  over folds 1-4 is roughly 1-1.5 hours because later folds have up to 3x the
  training rows and each fit runs four times (three grid points plus the refit).
  The quote ablation took 27 minutes; strict leave-one-asset-out over 17
  stocks took 89 minutes (about 1.7 minutes per stock and horizon).

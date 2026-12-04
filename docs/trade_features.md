# Targets and trade features (Role B)

Run these commands from the repository root after A's cleaning step. The first
command rebuilds the panel from the combined cleaned Parquet; the second
regenerates the report figure and diagnostic tables.

```bash
python src/trade_features.py
python src/trade_diagnostics.py
python -m unittest discover -s tests -v
```

## Model input

`data/features/trade_features.parquet` contains one row per cleaned
`(asset, ts)`: 870,600 rows, 17 stocks. Join C's features on those two keys
with a one-to-one check. The 62 columns comprise four identifiers
(`asset`, `ts`, `date`, `minute_idx`), 52 trade predictors with prefix
`x_`, three raw targets with prefix `rv_fwd_` and three log targets with
prefix `y_log_rv_`. Each row retains its other horizons if one label is missing.

```python
import pandas as pd

b = pd.read_parquet("data/features/trade_features.parquet")
h = 15
valid = b[f"y_log_rv_{h}m"].notna()
X_trade = b.loc[valid].filter(regex="^x_")
y = b.loc[valid, f"y_log_rv_{h}m"]
# After C's file is available, use b.merge(c, on=["asset", "ts"], validate="one_to_one").
```

**Timestamps.** The 10:00 key is a bar-start label. That row's trade features
become available once the 10:00 bar closes at 10:01 ET. Its 15-minute label
uses the 15 subsequent bar returns ending with the bar labelled 10:15.
`trade_close_ffill` carries the last observed trade price within a session.
Opening minutes before the first trade have no price. A horizon requires
$H+1$ consecutive same-session grid prices; a minute without a transaction
can supply a carried price. Intraday windows stop at session breaks.

## Column guide

| Column family | Definition |
|---|---|
| `x_log_return_{W}m`, `x_rv_{W}m` | Trailing log price change and square root of the sum of squared minute log returns; W = 1, 5, 15, 30. Returns are decimal and unannualized. |
| `x_range_{W}m`, `x_below_high_{W}m`, `x_above_low_{W}m` | High minus low, high minus current close, and current close minus low over the last W bars, each divided by current close. |
| `x_rv_ratio_{S}m_{L}m` | Short RV divided by long RV for 5/15, 5/30 and 15/30 minutes. |
| `x_volume`, `x_value`, `x_ticks` | Current traded shares, dollar value, and number of trade ticks. Each also has rolling `_sum_{W}m` and `_mean_{W}m` for W = 5, 15, 30. |
| `x_volume_accel_{W}m`, `x_volume_tod_z` | Current volume divided by the preceding W-bar mean minus one; same-minute volume z-score using up to 20 preceding asset sessions, at least five observations and sample standard deviation. |
| `x_has_trade`, `x_trade_share_{W}m` | Whether this minute had a trade; fraction of the last W grid minutes with a trade. |
| `rv_fwd_{H}m`, `y_log_rv_{H}m` | Future realized volatility and its natural log after adding the offset for H from `src/config.py`; H = 5, 15, 30. Use only as outcomes. |

**Missing values.** The first bars of a session can have valid targets and
incomplete historical features. Undefined ratios and same-clock z-scores
remain missing. For models requiring imputation, fit it on training rows only.
Compare model and baseline scores on the same eligible origins.

## Shared target and baseline scale

Use the additive transform in `src/config.py` for both sides. At each horizon
the offset is the linearly interpolated first percentile of positive future
RV among January–February 2021 training origins, pooled across stocks.
The frozen full-precision values are recorded in `EPSILON_BY_HORIZON`.

```python
from src.config import fit_rv_epsilons, log_rv, rv_from_log

h = 5
y_true = log_rv(b[f"rv_fwd_{h}m"], h)
y_baseline = log_rv(b[f"x_rv_{h}m"], h)
baseline_rv = rv_from_log(y_baseline, h)
```

Rerun `python src/trade_features.py` if your panel used the original
`1e-8` scalar. Regenerate baseline predictions and refit models trained on
those old log targets before comparing scores. The raw RV fields and
high-volatility labels retain their original meaning. Raw-scale evaluation
recovers RV by subtracting the same offset after exponentiation, clipping
predicted values below zero, and squaring the result when variance is needed.

For leave-one-asset-out experiments, compute
`eps = fit_rv_epsilons(b.loc[b.asset.ne(held_out)])`. The fitter uses only
January–February observations from those assets. Recreate the log target
from raw RV and pass `epsilons=eps` to `log_rv` and `rv_from_log` for **all**
training and held-out rows in that run. This also keeps the baseline on the
same scale as the model.

## High-volatility classification

Make labels separately for each fold using C's purged training origins for the
chosen horizon. Only use training origins whose entire forward window is
inside training. Pass that same training frame when labelling training,
validation, and test observations.

```python
from src.high_volatility import high_vol_labels

# train and validation below are the data frames for one of C's folds.
train_hv = high_vol_labels(train, train, horizon=15)
validation_hv = high_vol_labels(train, validation, horizon=15)
```

The cutoff is the asset's training 90th percentile of raw forward RV. Values
strictly above it receive 1 and ties receive 0. A missing target or absent
training-asset cutoff returns a nullable label. For a leave-one-asset-out
classification experiment, `pooled=True` uses the other assets' training
observations to define a common cutoff. Apply that definition to the full
experiment and identify it when comparing results.

## Checks and diagnostics

- [Per-asset target coverage](../outputs/tables/trade_label_coverage.csv) counts valid labels by horizon and separately counts origins eligible for the matching historical baseline.
- [Target distributions](../outputs/figures/fig_trade_target_distribution.png) use the January–February training slice.
- [Window sensitivity](../outputs/tables/trade_window_sensitivity.csv) compares 5-, 15- and 30-minute lookbacks on identical origins within each horizon in March–June. Section 8.2 of the [report](final_report.md) describes the scaling and results.
- [Offset comparison](../outputs/tables/trade_baseline_epsilon_comparison.csv) reports old and new log RMSE for the matching-window historical baseline on March–June, its raw-RV RMSE, and the fraction of squared log error on zero observations.

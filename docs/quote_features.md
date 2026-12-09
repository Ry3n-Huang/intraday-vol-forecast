# Quote, calendar and cross-asset features, and validation folds (Role C)

```bash
python src/quote_features.py   # -> data/features/quote_features.parquet
python src/splits.py           # -> outputs/tables/fold_summary.csv, fold_coverage.csv
```

## Features

One row per `(asset, ts)`, 870,600 rows, same rows as B's file. Two keys plus
60 predictors. Timing and session rules are B's: features use bars closed by
the end of the row's bar, and windows restart each session.

```python
b = pd.read_parquet("data/features/trade_features.parquet")
c = pd.read_parquet("data/features/quote_features.parquet")
data = b.merge(c, on=["asset", "ts"], validate="one_to_one")

features = [col for col in data.columns if col.startswith("x_")]       # 112
no_quote = [col for col in features if not col.startswith("x_q_")]     # 75
```

| Columns | Definition |
|---|---|
| `x_q_spread` | Relative spread $(A-B)/M$, $M=(A+B)/2$. |
| `x_q_spread_chg_{W}m` | Spread now minus spread W minutes ago. W = 1, 5, 15, 30. |
| `x_q_spread_mean_{W}m`, `_std_{W}m`, `_rel_{W}m` | Rolling mean, standard deviation, and current spread relative to the mean. W = 5, 15, 30. |
| `x_q_mid_return_{W}m`, `x_q_mid_rv_{W}m` | Midpoint log return (W = 1, 5, 15, 30) and midpoint realized volatility (W = 5, 15, 30). |
| `x_q_imb_volume`, `x_q_imb_ticks`, `_{W}m` | (bid − ask) / (bid + ask) for quoted size and quote updates; current bar and W = 5, 15, 30. |
| `x_q_ticks`, `x_q_ticks_mean_{W}m` | Bid plus ask quote updates; W = 5, 15, 30. |
| `x_q_has_quote`, `x_q_quote_share_{W}m` | Minute had both a bid and an ask bar; share of the last W minutes that did. |
| `x_cal_minute` | Minutes since the open (0–389). |
| `x_cal_tod_sin{k}`, `x_cal_tod_cos{k}` | Smooth time-of-day terms, k = 1, 2, 3. |
| `x_cal_open_30m`, `x_cal_close_30m` | First and last 30 minutes of the session. |
| `x_cal_dow_tue` … `x_cal_dow_fri` | Day of week; Monday is the reference. |
| `x_cal_home_closed` | ASML and UBS after their home exchange closes (11:30 ET; 12:30 ET on 15–26 March). |
| `x_xs_return_{W}m`, `x_xs_rv_{W}m` | Mean of the **other** stocks' trade return and RV at the same minute. W = 1, 5, 15, 30. |
| `x_xs_n_assets` | Number of other stocks in that mean. |

**Missing values.** The first 30 minutes of a session lack full 30-minute
windows, as in B's file. Imbalance is missing when neither side quoted (TGP,
USX). A cross-asset mean needs at least 3 other stocks. Fit any imputation on
training rows only.

## Folds

| Fold | Train | Evaluate |
|---|---|---|
| `1` | Jan – Feb | Mar |
| `2` | Jan – Mar | Apr |
| `3` | Jan – Apr | May |
| `4` | Jan – May | Jun |
| `test` | Jan – Jun | Jul |

```python
from src.splits import iter_folds

for fold, train, evaluate in iter_folds(data, 15):     # folds 1-4
    X_train, y_train = data.loc[train, features], data.loc[train, "y_log_rv_15m"]
    X_eval, y_eval = data.loc[evaluate, features], data.loc[evaluate, "y_log_rv_15m"]
```

`train` and `evaluate` are boolean masks on `data`. Rules built in:

- Rows without a label for the horizon are in neither mask.
- A training row is kept only if its forward window ends before evaluation
  starts. The shortest gap in practice is 1,050 minutes.
- A stock is scored in a fold only if it has 10+ training days there. This
  only drops COIN from fold 2.
- August rows are in no fold.
- The test fold is locked: pass `include_test=True` (or `unlock_test=True` to
  `fold_masks`) for the single final run.

Fit scaling, imputation, tuning and the high-volatility cutoff on `train`
rows only. Per-stock sizes are in `outputs/tables/fold_coverage.csv`.

**Note for classification.** With the cutoff from training data, the
high-volatility share at H = 15 is 15.8% in March but 2.4%, 5.0% and 2.3% in
April–June, because volatility fell after the first quarter.

## Leave-one-asset-out

```python
from src.splits import loao_masks

train, evaluate = loao_masks(data, 15, held_out="TSLA", fold="4")
```

Trains on the other 16 stocks in the fold's training period and scores the
held-out stock in the fold's evaluation month. For a strict run, rebuild the
cross-asset features with `build_cross_asset_features(clean, exclude=("TSLA",))`
and refit the target offsets as in `docs/trade_features.md`.

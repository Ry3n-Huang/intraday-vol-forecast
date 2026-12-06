# Cleaned Data — Handoff Guide (Role A)

**Owner:** A (data cleaning + evaluation) · **Status:** cleaned data for all 17 assets ready · **Code:** [`src/data_cleaning.py`](../src/data_cleaning.py)

This page tells you how to get the cleaned data, what each column means, and which
rules to follow when building targets/features on top of it. The full write-up of
the cleaning decisions is in [`final_report.md` §2](final_report.md#2-data).

---

## 1. Quickstart (≈1 min)

```bash
# 1) unzip the course data into data/raw/  (17 CSVs: ABR.csv ... ZNGA.csv)
# 2) from the repo root:
python src/data_cleaning.py                # all assets  (~1 min)
python src/data_cleaning.py --assets TSLA  # TSLA only
```

Outputs (git-ignored, so everyone regenerates locally):

| Path | What |
|---|---|
| `data/clean/{ASSET}.parquet` | one file per asset |
| `data/clean/all_assets.parquet` | all 17 stacked — 870,600 rows × 32 cols |
| `outputs/tables/cleaning_diagnostics.csv` | per-asset data-quality summary (committed) |
| `outputs/tables/missing_by_minute.csv` | missing-bar share by minute of day (committed) |

```python
import pandas as pd
df = pd.read_parquet("data/clean/TSLA.parquet")
```

Requires `pandas>=2.0`, `pyarrow`.

---

## 2. Schema

One row per **(asset, regular-hours minute)** on a full 390-minute grid per trading
day (09:30–15:59 US/Eastern). Each bar is labelled by its **start** minute.

| Column | Type | Meaning |
|---|---|---|
| `asset` | str | ticker |
| `ts` | datetime | bar start, US/Eastern (naive) |
| `date` | datetime | trading day (midnight) |
| `minute_idx` | int | minutes since open: 0 = 09:30, 389 = 15:59 |
| `minutes_to_close` | int | later minutes left in the same session (389 at open, 0 at last bar) |
| `has_trade`, `has_bid`, `has_ask` | 0/1 | 1 if that block actually had a bar this minute |
| `{trade,bid,ask}_{open,close,high,low}` | float | **raw** bar values; NaN if no bar |
| `{trade,bid,ask}_{value,volume,ticks}` | float | raw activity; **0** if no bar |
| `{trade,bid,ask}_close_ffill` | float | last observed close, carried forward **within the day only** |

---

## 3. Rules for B / C (please read)

1. **Use `trade_close_ffill` as $P_t$** for returns. Never forward-fill across days —
   the column is already NaN at the start of a day until the first trade.
2. **Forward target validity:** a row has a valid $RV_{t,H}$ only if
   `minutes_to_close >= H`. Drop the rest (PDF §3 step 7). This also handles the
   truncated last day of each asset.
3. **Do not compute the overnight return.** The first return of each day is
   `NaN` (or drop it) — group by `["asset", "date"]` before any `shift`/`rolling`.
4. **Activity features:** volume/value/ticks are already 0 on minutes with no bar,
   so rolling sums are correct as-is.
5. **Quote features:** use `bid_close_ffill` / `ask_close_ffill` for spread and
   midpoint. Crossed quotes are essentially absent (2 of 811,693 minutes).
6. Want only actually-traded minutes? Filter `has_trade == 1` — nothing was deleted.

---

## 4. Known data issues → decisions needed

| # | Issue | Who | Suggested action |
|---|---|---|---|
| 1 | **Asset date ranges differ** (Jan 4 / Jan 11 / Feb 1 / Apr 14 starts; Jul 13 – Aug 13 ends). TSLA, AMZN, NET, USX have only ~8 July trading days; COIN has no Jan–Mar data. | **C** (splits), all | Decide whether folds are defined on calendar months for all assets (unbalanced folds) or restricted to a common window. Report per-asset test sizes. |
| 2 | **Illiquid assets:** TGP has no trade in 61% of minutes, USX 45%. Spreads 26 / 38 bps vs 2–10 bps for the rest. | **B**, D, E | Many zero returns → targets pile up at $\log\epsilon$. Proposal: keep them, flag as illiquid, and report results with and without TGP/USX. |
| 3 | ASML 13%, ABR 6%, UBS 6% minutes without trades (quotes nearly complete). | B | Fine with forward-fill; mention in report. |
| 4 | `trade_close_ffill` is NaN in 5 opening minutes. On 4 NET days the first trade came at 09:31. On NFLX 2021-02-01 the raw 09:30 trade bar had a corrupted `#NAME?` timestamp and was dropped. | B | Drop rows with NaN price before computing returns. |
| 5 | **BA, GS, UAL are missing 2021-06-03 and 06-04** (a download gap; other assets have those days). | C | Nothing to fix; just be aware that the June fold has 20 days for these three. |
| 6 | **ASML loses liquidity after the European close**: trade gaps rise from ~4% to ~20% at 11:30 ET (12:30 ET on Mar 15–26, when only the U.S. was on DST). UBS shows a weaker version of the same effect. | B, C | A possible feature: an "after the home market closes" dummy for ASML/UBS. Remember the DST shift. See report Fig 2.1; numbers in `outputs/tables/eu_close_dst_check.csv`. |
| 7 | **Closing auction likely excluded for NYSE names.** We keep 09:30–15:59 bars. For the 9 NYSE-listed stocks a 16:00 trade bar exists almost every day, usually with more volume than 15:59 (likely the closing auction). Nasdaq names have one on only 15–33 days. | all | Current choice follows the PDF (regular hours end at 16:00). Say so if you think the 16:00 bar should be kept. |
| 8 | **Zero targets for illiquid names at H = 5:** RV over the next 5 min is exactly 0 for 20.9% of TGP and 10.7% of USX rows (≤ 1.9% at H = 15, ~0 at H = 30). | B | Choose $\epsilon$ with this in mind; see issue #2. |

Trading days per asset and month: `outputs/tables/coverage_by_month.csv` (report Table 2.2).

---

## 5. What A needs from D / E — prediction file format

So the evaluation code can be written now against fake data, please save
predictions in this format:

**Path:** `outputs/predictions/{model}_{pipeline}_H{H}.parquet`
e.g. `xgb_pooled_H15.parquet`, `ridge_per_asset_H5.parquet`, `baseline_none_H30.parquet`

| Column | Type | Notes |
|---|---|---|
| `asset` | str | |
| `ts` | datetime | forecast origin time $t$ |
| `H` | int | 5, 15, 30 |
| `model` | str | `baseline`, `ridge`, `lasso`, `xgb` |
| `pipeline` | str | `per_asset`, `pooled`, `pooled_norm`, `loao`; `none` for the baseline (no training) |
| `fold` | str | `1`–`4` (validation) or `test` (July) |
| `feature_set` | str | `all`, `no_quote` (for the quote-feature ablation) |
| `y_true` | float | $\log(RV_{t,H}+\epsilon)$ |
| `y_pred` | float | predicted log RV |
| `hv_true` | 0/1 | realized RV in top decile (threshold from training data) |
| `hv_prob` | float | predicted probability of top decile (NaN if not modeled) |

Open for discussion — reply in the group chat if you want changes.

---

## 6. Status

| Item | Status |
|---|---|
| Parse / merge / RTH filter / grid — all 17 assets | ✅ done |
| Data-quality diagnostics tables | ✅ done |
| EDA: coverage table + 3 figures (`src/eda.py`, report §2.4–2.5) | ✅ done |
| Evaluation code (metrics, breakdowns) | ✅ done (`src/evaluation.py`, `tests/test_evaluation.py`) |
| Final tables & plots | ✅ done (`outputs/tables/eval_*.csv`, `outputs/figures/fig_eval_*.png`, report §6–7) |

# Forecasting Intraday Volatility from Trade and Quote Activity

### A Multi-Asset Comparison of Regularized Regression and Gradient-Boosted Trees

IEOR 4525: Machine Learning · Fall 2026 · Team project

---

## Abstract

Short-horizon volatility is persistent, which makes it far more forecastable
than the direction of returns. Using one-minute trade, bid and ask bars for 17
U.S. stocks in 2021, we forecast realized volatility over the next 5, 15 and
30 minutes from recent trading activity, bid-ask behaviour, cross-asset
conditions and time of day. We compare a historical-volatility baseline with
Ridge, Lasso and XGBoost under three training pipelines (per-asset, pooled,
and pooled with asset normalization), tuned in expanding-window folds and
tested once on July. On the test month the best linear model reduces squared
log error relative to the baseline by 45%, 38% and 37% at the three horizons,
and XGBoost by 46%, 41% and 39%, in line with cross-validation. XGBoost's
edge is modest and needs enough data, from pooling across stocks or a longer
per-stock history. Naive pooling hurts linear models but not trees, and
asset-normalized pooling is the best or tied-best pipeline throughout. Quote
features help most at longer horizons and for models that lack stock identity
or data. Gains over the baseline are largest after the open and when the
whole market is volatile.

---

## 1. Introduction

Predicting the next one-minute return of a stock is close to predicting noise: returns at this frequency are nearly uncorrelated beyond the first lag (Figure 2.3). The size of price moves behaves very differently. Absolute returns remain positively autocorrelated for hours, so a turbulent minute is usually followed by more turbulence. Forecasting volatility rather than returns therefore exploits a persistent, economically meaningful signal. Short-horizon volatility forecasts feed directly into risk limits, the scheduling and sizing of large orders, and position sizing.

This project asks: **how accurately can recent trading activity, bid-ask behaviour, cross-asset information and time-of-day effects predict an asset's realized volatility over the next $H \in \{5, 15, 30\}$ minutes?** We build predictors from one-minute trade, bid and ask bars for 17 U.S.-listed stocks, forecast log realized volatility, and compare three model families of increasing flexibility: a historical-volatility baseline, regularized linear regression (Ridge and Lasso), and gradient-boosted trees (XGBoost).

The study is organized around four questions:

1. Do nonlinear boosted-tree models materially outperform the historical-volatility baseline and regularized linear models?
2. Do bid-ask and quote-activity variables add predictive value beyond trade data?
3. Does a pooled multi-asset model outperform independently fitted per-asset models?
4. How does forecast accuracy vary across assets, horizons and times of day?

Because adjacent minutes are nearly identical, careless validation can make almost any model look good. We therefore use expanding-window folds with a gap of at least $H$ minutes, fit every preprocessing and tuning step on training rows only, and keep July untouched until all modelling choices are fixed (§4). The rest of the report describes the data (§2), target and features (§3), validation design (§4), models (§5) and evaluation metrics (§6), then presents results (§7), additional experiments (§8) and conclusions (§9).

---

## 2. Data

### 2.1 Raw data

The data consist of one-minute bars for 17 U.S.-listed stocks (ABR, AMZN, ASML,
BA, COIN, GS, NET, NFLX, NIO, NKE, NVDA, TGP, TSLA, UAL, UBS, USX, ZNGA) between
January and August 2021. Each asset file contains three independent blocks
(**trade**, **bid** and **ask**), each with open, close, high, low, dollar value,
volume and number of ticks per minute.

The blocks are stored side by side in the same CSV but are **not aligned by row**:
they have different lengths. The quote blocks include pre- and post-market
activity (bars from 03:59 to 19:59 ET). The trade block starts at 09:30 and
runs only slightly past the 16:00 close.
For TSLA, for example, the trade block has 51,625 rows while the bid and ask
blocks have 121,213 and 120,955. Rows in the same CSV line therefore generally
refer to different timestamps, and each block must be parsed separately.

### 2.2 Cleaning pipeline

Following the project specification, preprocessing proceeds in six steps
(`src/data_cleaning.py`):

1. **Parse each block independently.** Timestamps appear in two formats
   (`1/4/21 9:30` in four files, ISO `2021-01-04 09:30:00` in the rest), and seven
   timestamps had been corrupted to `#NAME?` by a spreadsheet program (first row
   of the AMZN, NFLX and NKE files); these rows are dropped. Six of the seven
   are pre-market quote bars, which fall outside our sample anyway. The
   seventh is NFLX's first trade bar, whose 09:30 stamp on 1 February 2021 is
   lost. Some quote bars carry a `:01` seconds stamp. These are every quote bar
   on the first day of nine files (ABR, ASML, BA, GS, NIO, TGP, UAL, UBS,
   ZNGA), plus a few out-of-hours bars. All timestamps are
   floored to the minute, and no duplicate timestamps remained after flooring.
2. **Time zone.** Timestamps are already in U.S. Eastern local time. The quote
   blocks start at 03:59 and the trade blocks at 09:30 both before and after
   the 14 March 2021 U.S. daylight-saving switch, whereas UTC timestamps would
   shift by an hour. No conversion is applied.
3. **Regular trading hours.** We keep bars labelled 09:30–15:59 (390 per full
   day), which removes 4,882 trade bars stamped 16:00 or later and about
   1.1 million extended-hours quote bars. For the nine NYSE-listed stocks,
   this also drops a 16:00 trade bar that appears on nearly every day and is
   likely the closing auction.
4. **Merge on a minute grid.** For each asset we build a complete 390-minute grid
   for every trading day and left-join the three blocks on timestamp. The first
   and last day are clipped to the observed range, so no minutes are created
   before COIN's first trade (its direct listing on 14 April 2021, 13:25) or
   after the end of the download.
5. **Missing minutes.** Minutes without a bar keep `NaN` raw prices and zero
   value/volume/ticks; indicator columns `has_trade`, `has_bid`, `has_ask`
   record which minutes were actually observed. A forward-filled close is
   provided separately, carried **within the day only** (previous-tick
   sampling). This follows standard practice in the realized-volatility
   literature: the last traded price is the best available price at a minute
   with no trade, and the implied zero return reflects that no price change was
   observed. Linear interpolation, which uses future prices and biases realized
   volatility downward, is avoided.
6. **Target-window bookkeeping.** Each row stores `minutes_to_close`, the number
   of later minutes in the same session. Downstream, a forward target over $H$
   minutes is kept only if `minutes_to_close` $\ge H$, so no target crosses the
   close, the overnight gap or the end of the sample.

The result is a panel of **870,600 asset-minutes**.

### 2.3 Data quality

**Table 2.1: Coverage and quality by asset (regular hours).**
*Missing* = share of grid minutes without a bar; spread = median of
$(A_t-B_t)/M_t$ over minutes with both quotes.

| Asset | Period (2021) | Days | Minutes | Trade missing % | Bid missing % | Ask missing % | Crossed % | Median spread (bps) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| ABR  | 02/01–08/13 | 136 | 53,040 | 6.19  | 2.93  | 2.89  | 0      | 5.82  |
| AMZN | 01/04–07/13 | 132 | 51,480 | 0.67  | 0.00  | 0.00  | 0      | 4.18  |
| ASML | 02/01–08/13 | 136 | 53,040 | 13.04 | 0.44  | 0.52  | 0      | 7.53  |
| BA   | 01/11–07/23 | 133 | 51,870 | 0.01  | 0.01  | 0.01  | 0      | 2.13  |
| COIN | 04/14–08/13 | 86  | 33,305 | 0.26  | 0.07  | 0.05  | 0      | 9.62  |
| GS   | 01/11–07/23 | 133 | 51,870 | 0.25  | 0.01  | 0.01  | 0      | 4.10  |
| NET  | 01/04–07/13 | 132 | 51,466 | 0.14  | 0.03  | 0.03  | 0      | 8.40  |
| NFLX | 02/01–08/13 | 136 | 53,040 | 0.34  | 0.00  | 0.00  | 0      | 4.09  |
| NIO  | 01/11–07/23 | 135 | 52,650 | 0.01  | 0.01  | 0.01  | 0.0038 | 2.47  |
| NKE  | 01/11–07/26 | 136 | 53,031 | 0.02  | 0.01  | 0.01  | 0      | 1.86  |
| NVDA | 01/04–07/15 | 134 | 52,260 | 0.01  | 0.00  | 0.00  | 0      | 3.86  |
| TGP  | 02/01–08/13 | 136 | 53,040 | 61.15 | 47.73 | 48.66 | 0      | 26.32 |
| TSLA | 01/04–07/13 | 132 | 51,480 | 0.02  | 0.00  | 0.00  | 0      | 2.90  |
| UAL  | 01/11–07/23 | 133 | 51,870 | 0.00  | 0.00  | 0.00  | 0      | 2.01  |
| UBS  | 02/01–08/13 | 136 | 53,040 | 5.96  | 0.29  | 0.34  | 0      | 6.40  |
| USX  | 01/04–07/13 | 132 | 51,468 | 45.38 | 31.22 | 30.76 | 0      | 38.20 |
| ZNGA | 01/11–07/23 | 135 | 52,650 | 0.01  | 0.03  | 0.07  | 0      | 9.56  |

Source: `outputs/tables/cleaning_diagnostics.csv`.

**Bid–ask consistency.** Among 811,693 minutes with both quotes, the bid close
exceeds the ask close in only 2 (both NIO); locked quotes are below 0.15% for
every asset. There is no systematic crossing. OHLC bars are internally
consistent (low ≤ open, close ≤ high; positive prices) in all three blocks.

**Liquidity.** Twelve of the 17 assets have a trade in more than 99% of
regular-hours minutes. Two exceptions stand out: **TGP** (no trade in 61% of
minutes) and **USX** (45%), which also have by far the widest spreads (26 and
38 bps, against at most 10 bps for the rest). With forward-filled prices,
68.5% of TGP's and 56.6% of USX's one-minute returns are exactly zero.
Realized volatility over the next 5 minutes is exactly zero for 20.9% (TGP)
and 10.7% (USX) of valid rows. Over 15 minutes the shares fall to 1.9% and
0.4%, and over 30 minutes to about 0. A zero RV sends the target to
$\log \epsilon_H$. Comparing results with and without these two assets
shows how strongly they influence the pooled metrics. ASML, ABR and UBS
have moderate trade gaps (6–13%), with quotes missing in at most 3% of minutes.

![Figure 2.1](../outputs/figures/fig_missing_by_minute.png)

**Figure 2.1: Share of minutes with no trade, by time of day** (5-minute bins).
The five assets with the most gaps are shown. The other 12 stay below 3% at
every time of day, so they are not drawn.
TGP and USX, the two illiquid names, have the largest gaps, which peak at
midday. ABR and UBS show a milder midday lull. **ASML's** gaps jump from about
4% to 20% at 11:30 ET, when its home exchange (Euronext Amsterdam) closes. The
jump moves to 12:30 ET during the two weeks in March when only the U.S. was on
daylight-saving time, so it is a market effect, not a data error.

### 2.4 Sample coverage and implications for the study design

**Table 2.2: Trading days per asset and month (2021).**

| Asset | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Total |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ABR  | 0  | 19 | 23 | 21 | 20 | 22 | 21 | 10 | 136 |
| AMZN | 19 | 19 | 23 | 21 | 20 | 22 | 8  | 0  | 132 |
| ASML | 0  | 19 | 23 | 21 | 20 | 22 | 21 | 10 | 136 |
| BA   | 14 | 19 | 23 | 21 | 20 | 20 | 16 | 0  | 133 |
| COIN | 0  | 0  | 0  | 13 | 20 | 22 | 21 | 10 | 86  |
| GS   | 14 | 19 | 23 | 21 | 20 | 20 | 16 | 0  | 133 |
| NET  | 19 | 19 | 23 | 21 | 20 | 22 | 8  | 0  | 132 |
| NFLX | 0  | 19 | 23 | 21 | 20 | 22 | 21 | 10 | 136 |
| NIO  | 14 | 19 | 23 | 21 | 20 | 22 | 16 | 0  | 135 |
| NKE  | 14 | 19 | 23 | 21 | 20 | 22 | 17 | 0  | 136 |
| NVDA | 19 | 19 | 23 | 21 | 20 | 22 | 10 | 0  | 134 |
| TGP  | 0  | 19 | 23 | 21 | 20 | 22 | 21 | 10 | 136 |
| TSLA | 19 | 19 | 23 | 21 | 20 | 22 | 8  | 0  | 132 |
| UAL  | 14 | 19 | 23 | 21 | 20 | 20 | 16 | 0  | 133 |
| UBS  | 0  | 19 | 23 | 21 | 20 | 22 | 21 | 10 | 136 |
| USX  | 19 | 19 | 23 | 21 | 20 | 22 | 8  | 0  | 132 |
| ZNGA | 14 | 19 | 23 | 21 | 20 | 22 | 16 | 0  | 135 |

Source: `outputs/tables/coverage_by_month.csv`.

Sample periods differ by asset (four start dates; end dates from 13 July to
13 August). With calendar-month folds (§4), some assets contribute little or
no data to some folds:

- six assets have no January data, and COIN has none before 14 April;
- in July, the final test month, TSLA, AMZN, NET and USX have only 8 trading
  days and NVDA 10, while ABR, ASML, COIN, NFLX, TGP and UBS have all 21;
- BA, GS and UAL are missing **3–4 June 2021** (2 trading days present for
  every other asset), so this is a gap in the download, not a market closure.

We keep calendar-month folds for every stock instead of restricting the study
to a common window, so the folds are unbalanced by design. A stock enters a
fold's training set from its first available day and is scored in a fold only
once it has at least 10 training days there; this removes COIN from the April
fold and nothing else. The two missing June days need no adjustment. Rows
after 31 July belong to no fold. Because July coverage ranges from 8 to 21
days, test results are reported by stock as well as pooled (§7.4).

### 2.5 Exploratory analysis

The figures below use one-minute log returns computed from the forward-filled
trade price within each day. They motivate three design choices: time-of-day
features, evaluation by time of day, and the premise that volatility is
forecastable.

![Figure 2.2](../outputs/figures/fig_intraday_pattern.png)

**Figure 2.2: Intraday pattern.** For each asset, the minute-of-day mean of each
measure is divided by that asset's own daily mean, so a value of 1 means
"typical for this asset". The line shows the median across the 17 assets and
the band the interquartile range. All three measures peak at the open, but
only volume is U-shaped:

- Absolute returns start about **3.6×** the daily average at the open, decay
  to about 0.8× by midday, and rise only slightly into the close: back to
  about 1× in the last few minutes and 1.3× in the final minute.
- Volume is U-shaped. It reaches about **11×** the daily average in the first
  and last minute of the session, against about 0.6× at midday.
- Spreads start about 2.7× the daily average at the open and narrow through
  the day, to about 0.6× just before the close. They then jump to about 3×
  in the final minute.

The narrow band shows that the pattern is common to all assets once each is
normalized to its own level. This supports time-of-day features, normalizing
volume by time of day (§3.3), and the pooled model with asset-normalized
features (§5.4). Because volatility is highest and changes fastest just after
the open, forecast errors may be largest there, so we report accuracy by time
of day.

![Figure 2.3](../outputs/figures/fig_vol_persistence.png)

**Figure 2.3: Volatility persistence.** Autocorrelation of one-minute returns
and absolute returns, computed only over pairs within the same trading day
(median and interquartile range across assets).

| Lag (minutes) | 1 | 5 | 15 | 30 | 60 | 120 |
|:--|--:|--:|--:|--:|--:|--:|
| Returns (median across assets) | −0.028 | −0.001 | 0.001 | −0.001 | 0.003 | 0.002 |
| Absolute returns (median across assets) | 0.275 | 0.243 | 0.200 | 0.169 | 0.125 | 0.075 |

Returns are essentially uncorrelated beyond the first lag. The small negative
lag-1 value is consistent with bid–ask bounce. Absolute returns stay
positively correlated over the whole two-hour range we measured (0.075 at lag
120) and decay slowly. Recent
volatility therefore carries information about future volatility, while
recent returns carry little about future returns. This is the empirical basis
for predicting $RV_{t,H}$ rather than returns, and for the historical-volatility
baseline.

---

## 3. Prediction Target and Features

### 3.1 Target
For each stock, $P_t$ is the last observed trade close as of the end of bar $t$.
The timestamp identifies the **start** of the bar. For example, the close in
the 10:00 row is available at 10:01. At that point the 5-minute target uses
the closes of bars labelled 10:01 through 10:05, with the 10:00 close as the
starting price. We calculate decimal log returns $r_t=\log P_t-\log P_{t-1}$
within a trading day and predict

$$RV_{t,H}=\sqrt{\sum_{j=1}^{H}r_{t+j}^{2}},\qquad
y_{t,H}=\log(RV_{t,H}+\epsilon_H),\qquad H\in\{5,15,30\}.$$

We fit one additive offset per horizon to the first percentile of strictly
positive forward RV, pooling eligible origins across the 16 stocks with data
in January–February 2021. Each target window ends within its trading session.
We freeze these offsets for all subsequent calendar folds. At 5, 15 and 30
minutes the offsets in decimal RV units are 0.000349785, 0.000953055 and
0.001552804, respectively. The 5-minute zero maps to −7.96 under this rule.
Positive values also shift; for example, the January–February median
30-minute target moves by 0.288 log units relative to the former offset.
For leave-one-asset-out runs, fit the offsets using only the remaining
stocks' January–February data and transform both sides with that mapping.
Each horizon has its own validity
mask, so an origin can supply a 5-minute target even when 30 minutes would
cross the close. Across all 17 stocks, the grid provides 859,430, 837,100
and 803,605 valid origins at 5, 15 and 30 minutes, respectively. Adjacent
origins have overlapping returns.

![Forward log volatility over three horizons in the January–February training period](../outputs/figures/fig_trade_target_distribution.png)

*Figure 3.1.* Among valid January–February training origins, exactly zero RV
accounts for 1.30% of 5-minute windows, 0.074% of 15-minute windows and
0.0029% of 30-minute windows. At 5 minutes the corresponding shares for
TGP and USX are 15.52% and 7.65%. A carried trade price measures the last
observed transaction price during these quiet intervals.

For the secondary classification task, an origin is labelled high volatility
when its raw RV strictly exceeds the asset's training-fold 90th percentile
for that horizon. Ties at the cutoff are negative. Missing RV or an asset
without a training cutoff gives a missing label. For an unseen-stock experiment,
a pooled training-asset cutoff is available as a separate definition.

### 3.2 Price and volatility features
At each origin we calculate the trailing log return and realized volatility
over 1, 5, 15 and 30 minutes. A trailing $W$-minute RV contains returns
$r_{t-W+1},\ldots,r_t$. The same-window historical baseline can therefore
be evaluated against the forward target without sharing any returns.
For each lookback we also measure the rolling high–low range, the distance
below the window high and the distance above its low, each divided by the
current close. A minute with no trade contributes its last observed same-day
price as both the high and low. The 5/15, 5/30 and 15/30 RV ratios measure
how much of the longer window's volatility came from its most recent minutes.
Ratios with a zero denominator are missing.

### 3.3 Trading-activity features
The activity measures are traded volume, dollar value and trade tick count.
We retain each current-bar value and its trailing 5-, 15- and 30-minute sums
and means. To measure a volume surge, we divide current volume by mean volume
over the **preceding** $W$ bars and subtract one. We also record whether the
current bar had a trade and what fraction of each trailing window traded.
These features distinguish an unchanged price with trades from an unchanged
price carried through quiet minutes.

To compare activity at the same time of day, we standardize each stock's
current volume against its volume at that minute in the preceding 20
available trading sessions. We require at least five observations and use
the sample standard deviation. Short histories and constant comparison
samples yield a missing value. A zero-volume bar on the observed grid
contributes a genuine zero to this history.

### 3.4 Quote and liquidity features
Let $A_t$ and $B_t$ be the last observed ask and bid closes of the session as
of bar $t$, and $M_t=(A_t+B_t)/2$ their midpoint. The relative spread is

$$S_t=\frac{A_t-B_t}{M_t}.$$

It is missing before the day's first quote and on the two minutes in the
sample where the bid exceeds the ask. From the spread we calculate its change
over 1, 5, 15 and 30 minutes, its mean and sample standard deviation over the
last 5, 15 and 30 bars, and the current spread relative to that mean, which
shows whether the spread is widening against its recent level.

From the midpoint we calculate log returns over 1, 5, 15 and 30 minutes and
the realized volatility of one-minute midpoint returns over 5, 15 and 30
minutes. Trades alternate between the bid and the ask, so trade-based RV
includes that bounce; midpoint RV does not.

Bid-versus-ask imbalance is $(b_t-a_t)/(b_t+a_t)$, where $b_t$ and $a_t$ are
the bid-side and ask-side totals of either quoted size or number of quote
updates. We calculate it for the current bar and for trailing 5-, 15- and
30-minute sums. It lies between −1 and 1 and is missing when neither side was
active. We omit a dollar-value version because value is price times size and
duplicates the size imbalance within a stock.

Last, we record the number of quote updates per bar and its trailing means,
whether the minute had both a bid and an ask bar, and the share of trailing
minutes that did. These separate an active quote from a stale carried one,
which matters for TGP and USX, where 61% and 44% of minutes have no such bar.

### 3.5 Calendar and cross-asset features
**Calendar.** We use minutes since the open and three sine–cosine pairs with a
period of one session, which let a linear model fit the intraday pattern in
Figure 2.2 as a smooth curve. Indicators mark the first and last 30 minutes.
Day of week enters as four indicators with Monday as the reference. One more
indicator equals 1 for ASML and UBS after their home exchange closes at 17:30
local time, following the liquidity drop documented in §2.3. That is 11:30 ET,
or 12:30 ET on 15–26 March when only the U.S. was on daylight saving time.

**Cross-asset.** For stock $i$ at minute $t$ and a trailing quantity $x$
(the log return or RV of §3.2 over 1, 5, 15 or 30 minutes) we take the mean
over the other stocks observed at that minute:

$$\bar{x}_{-i,t}=\frac{1}{|S_{i,t}|}\sum_{j\in S_{i,t}}x_{j,t},\qquad
S_{i,t}=\{\,j\neq i:\ x_{j,t}\ \text{is observed}\,\}.$$

The stock's own value is excluded, so the feature measures market conditions
instead of repeating the stock's own history. We require at least three
contributors and record their number as a feature. That number is 16 only
from 14 April to 13 July; it is at most 10 in January, 15 before COIN lists,
and 5 in August. The averages are in raw units, so their level shifts when a
volatile stock enters or leaves.

### 3.6 Leakage controls
Trade features include information available by the end of the current bar.
Intraday windows restart at a new stock, session or gap in the minute grid.
The same-clock volume history uses only earlier sessions. Forward RV and
log RV are target columns and are excluded from the predictor set. Decile
thresholds must be fitted on the eligible training origins for each fold
after the horizon gap described in §4. Unit tests change future prices and
activity and verify that every earlier trade feature stays identical.

Quote features follow the same rules as trade features. Cross-asset features
for bar $t$ use the other stocks' bars with the same timestamp. Those bars
close at the same moment as the stock's own bar, so the averages become
available together with its own features. Calendar features are fixed in
advance. Unit tests change every bid, ask and activity value from a given
minute onward, for all stocks at once, and verify that every earlier quote,
calendar and cross-asset feature stays identical.

Fold boundaries fall at midnight between two sessions (§4). No target window
and no intraday feature window spans a boundary. The same-clock volume score
is the only predictor that reaches across sessions, and it looks backward.

---

## 4. Validation Design

### 4.1 Chronological folds
Adjacent origins share $H-1$ of their $H$ forward returns and almost all of
their trailing windows. A random split would place these near-duplicates on
both sides and overstate accuracy, so we split by time only. Each fold trains
on all data from the start of the sample to a month boundary and evaluates on
the next calendar month. The training set grows from fold to fold.

**Table 4.1: Folds and labelled origins at H = 15.**

| Fold | Training period | Evaluation period | Stocks | Training origins | Evaluation origins | Shortest gap (min) |
|:--|:--|:--|--:|--:|--:|--:|
| 1 | 4 Jan – 26 Feb | 1 – 31 Mar | 16 | 181,124 | 137,999 | 3,930 |
| 2 | 4 Jan – 31 Mar | 1 – 30 Apr | 16 | 319,123 | 125,999 | 1,050 |
| 3 | 4 Jan – 30 Apr | 3 – 28 May | 17 | 449,762 | 127,499 | 3,930 |
| 4 | 4 Jan – 28 May | 1 – 30 Jun | 17 | 577,261 | 137,999 | 5,370 |
| Test | 4 Jan – 30 Jun | 1 – 30 Jul | 17 | 715,260 | 99,340 | 1,050 |

Source: `outputs/tables/fold_summary.csv`, which also lists H = 5 and H = 30;
their counts differ from these by at most 4%. An origin is counted when it has
a label for the horizon.

### 4.2 Gap between training and evaluation
The label of origin $t$ uses bars up to $t+H$, the last of which closes $H+1$
minutes after $t$. A training origin is kept only if that time is no later
than the start of the evaluation period. Targets end within their session
(§3.1) and folds change at a month boundary, so this rule removes no rows in
our sample; it keeps the property in place if a boundary is ever moved. The
shortest gap between the end of the last training label and the first
evaluation bar is 1,050 minutes, from 16:00 to 09:30 the next day, against a
longest horizon of 30 minutes.

### 4.3 Uneven coverage
Folds use calendar months for every stock, so stocks contribute different
amounts (Table 2.2). A stock is scored in a fold only if it has at least 10
training days there. This keeps per-asset and pooled models on the same rows.
It removes only COIN from fold 2 (4,640 labelled origins at H = 15); COIN
enters in fold 3 with 13 training days. The 23,400 rows from 2–13 August,
which exist for six stocks, are in no fold because the final test is July.

### 4.4 What is fitted inside a fold
Every data-dependent step uses the fold's training origins only: imputation,
scaling, per-asset normalization, feature selection, hyperparameters and the
high-volatility cutoff. The one quantity fixed in advance is the target
offset $\epsilon_H$, fitted on January–February (§3.1), which lies inside
every fold's training period.

Volatility fell after the first quarter of 2021. With each stock's cutoff
set at its training 90th percentile, the share of high-volatility evaluation
origins among those scored at H = 15 is 13.3%, 1.3%, 3.0% and 1.2% in folds 1 to 4 (§7.5). Folds
therefore cover different regimes, and classification scores are not directly
comparable across them.

### 4.5 Final test
July stays untouched until every modeling choice is fixed. Each chosen model
is then refitted on January–June and scored on July once. The split code
enforces this: it returns the test fold only on an explicit request.

### 4.6 Leave-one-asset-out design
For a held-out stock and a fold, we train a pooled model on the other 16
stocks over the fold's training period and score the held-out stock over the
fold's evaluation month. Separating by time as well as by stock prevents a
market-wide move from appearing on both sides at the same minute. The
training-history rule of §4.3 does not apply to the held-out stock. For these
runs the cross-asset averages are rebuilt without the held-out stock, and the
target offsets are refitted on the remaining stocks (§3.1). Results are in
§8.1.

Both steps are applied in the §8.1 runs: `src/xgb_models.py --loao` rebuilds the cross-asset averages with `build_cross_asset_features(exclude=(held_out,))`, refits $\epsilon_H$ on the other 16 stocks and recomputes the target, the forecast and the baseline on that scale. The high-volatility cutoff is the pooled training 90th percentile of the other 16 stocks, since the held-out stock has no training rows.

---

## 5. Models and Training Pipelines

### 5.1 Historical-volatility baseline

The baseline assumes that volatility over the next $H$ minutes equals
volatility over the preceding $H$ minutes:

$$\hat y^{\text{base}}_{t,H} = \log\left(RV^{\text{past}}_{t,H} + \epsilon_H\right),$$

where $RV^{\text{past}}_{t,H}$ is the trailing $H$-minute realized volatility
(§3.2) and $\epsilon_H$ is the same offset used for the target (§3.1). The
baseline has no parameters. It is undefined in the first $H$ minutes of each
session, where no full trailing window exists, so all models are scored only
on origins where the baseline exists; every model and pipeline is evaluated
on exactly the same rows (536,556, 508,316 and 465,956 origins at 5, 15 and
30 minutes over folds 1 to 4). Every out-of-sample $R^2$ in this report is
measured against this baseline. A trailing window of the same length as the
horizon is the natural persistence forecast, but not the strongest one: §8.2
shows that a 30-minute lookback, rescaled to the horizon, has lower error at
every horizon. Our $R^2_{OOS}$ values should therefore be read as gains over
the simplest persistence rule. The fitted models receive all trailing windows
as features, so they can learn this effect themselves.

### 5.2 Ridge and Lasso

Ridge ($\ell_2$; Hoerl and Kennard, 1970) and Lasso ($\ell_1$; Tibshirani,
1996) regressions of $y_{t,H}$ on all 112 predictors (52 trade, 37 quote, and
23 calendar and cross-asset) serve as interpretable benchmarks
(`src/linear_models.py`). The predictor set is large and highly collinear:
realized volatility, high-low range and distance from highs and lows are each
measured over overlapping 1- to 30-minute windows. Ridge shrinks correlated
coefficients together and stays stable under this collinearity. Lasso sets
some coefficients exactly to zero, which shows which predictor groups carry
information.

**Preprocessing.** All steps are fit on the training rows of each fold and
then applied unchanged to the evaluation rows.

1. Infinite values are set to missing.
2. Non-negative, heavy-tailed activity levels (volume, dollar value and tick
   counts, with their rolling sums and means) are transformed with
   $\log(1+x)$. Signed or bounded features, such as volume acceleration,
   trade share, standardized volume and quote imbalances, are left unchanged.
3. Each feature is winsorized at its 0.1% and 99.9% training quantiles.
   Without this step, a few evaluation rows with extreme values (such as RV
   ratios with a near-zero denominator) produced explosive Ridge forecasts.
4. Missing values are imputed with the training median, and features are
   standardized to zero mean and unit variance.
5. Predictions are clipped to the range of training targets.

**Hyperparameter tuning.** The penalty $\alpha$ is chosen within each training
fold by an inner time-ordered cross-validation (three expanding splits) with a
gap of $H$ minutes between inner training and validation rows. Ridge searches
13 values of $\alpha$ on a log grid from $10^{-4}$ to $10^{2}$, and Lasso
searches 9 values from $10^{-4}$ to $1$. Rows are never shuffled. For pooled
Lasso fits, tuning and fitting use the most recent 200,000 training rows to
keep coordinate descent tractable; Ridge uses all training rows.

### 5.3 XGBoost
Gradient-boosted regression trees (Chen and Guestrin, 2016; `src/xgb_models.py`, XGBoost 3.4) are the nonlinear model. Trees need none of the preprocessing of §5.2: the fit is invariant to monotone transforms of the predictors, extreme values only move a row to an end leaf, and missing values are routed by a learned default direction at each split, so there is no log transform, winsorization, imputation or standardization. The same 112 predictors are used, and the regression target is $y_{t,H}$.

Hyperparameters. Within each training fold the last 15% of training days form an early-stopping set; a training origin is used for fitting only if its label window ends before the first early-stopping day, which carries the §4.2 gap inside the fold. Three settings are compared on that set, all with learning rate 0.05, 80% row and column subsampling per tree and $\ell_2$ penalty 1: tree depth 4 with at least 50 observations per leaf, depth 6 with 50, and depth 8 with 200. Boosting stops when the early-stopping RMSE has not improved for 50 rounds (at most 3,000). The best setting is then refitted on all training origins of the fold with its early-stopped number of rounds. Depth 4 was chosen in 14 of the 24 pooled fits (two pipelines, three horizons, four folds) and in about 70% of the per-asset fits; per-asset models stop after about 90 rounds, pooled models typically after 200 to 500. The shallow trees and early stopping are the regularization; the signal is strongly persistent and a deep interaction structure is not needed.

High-volatility classifier. The classifier is a separate XGBoost model with the log-loss objective, the same predictor set, grid and early-stopping rule, trained on the top-decile label of §3.1 computed from the fold's training origins. Per-asset classifiers would be skipped for a stock with fewer than 50 positive training origins; no fit was skipped in folds 1 to 4. Probabilities are used as produced; no post-hoc calibration is applied.

Runtime. On a laptop the four folds take about 40 minutes for all three pipelines, horizons and both tasks (`docs/xgb_models.md`).

### 5.4 Training pipelines

Each model is trained in three ways, to test whether patterns learned on one
stock transfer to others.

- **Per-asset.** A separate model is fit for each of the 17 stocks, using only
  that stock's history. This allows fully asset-specific coefficients but uses
  the least data per model.
- **Pooled.** One model is fit on all stocks together, with the raw features.
  It has the most data but treats every stock alike, so it cannot directly
  account for differences in typical volatility, liquidity and spread levels.
- **Pooled with asset normalization.** One model is fit on all stocks, but each
  feature is first standardized within its stock using that stock's
  training-period mean and standard deviation, and the stock's identity is
  added as a feature. The identity lets the model shift its forecast level by
  stock, while normalization puts features on a comparable "relative to this
  stock's usual" scale. Figure 2.2 motivates this design: intraday patterns
  are nearly identical across stocks once each is measured relative to its
  own level.

All three pipelines are scored on the same evaluation rows. For the linear
models, stock identity enters as 17 one-hot indicators, and the inner
cross-validation gap for pooled fits is $17H$ rows, because rows are ordered
by time and then by stock.

XGBoost follows the same three pipelines with two differences. In the
asset-normalized pipeline the stock indicator is a single native categorical
feature rather than 17 one-hot columns, so one split can separate any subset
of stocks; the per-stock standardization is identical to the linear case
(calendar indicators are left unscaled). Because trees are invariant to
monotone transforms, normalization changes the fit only through interactions:
a split on "volatility is high *for this stock*" becomes available where the
raw-scale model can only split on "volatility is high". Early stopping uses
the fold's last training days for all pipelines, so the inner gap is in
calendar time and needs no row-count adjustment for pooled data.

---

## 6. Evaluation Methodology

Let $\sigma^2_t = RV^2_{t,H}$ be realized variance and $h_t$ the forecast
variance, recovered as $h_t=[\max(0,\exp(\hat y_t)-\epsilon_H)]^2$ from
predicted log volatility. Every model is scored on the same origins: those
where the historical-volatility baseline exists, which excludes the first $H$
minutes of each session (no trailing $H$-minute window there). All metrics are
computed by `src/evaluation.py` from the prediction files of §5, and its check
mode reproduces the $R^2_{OOS}$ and row counts of the model scripts exactly.

### 6.1 Regression metrics
- **MAE** and **RMSE** of $\hat y_{t,H}$ versus $y_{t,H}$ (log volatility).
- **Out-of-sample $R^2$ relative to the baseline:**
  $R^2_{OOS} = 1 - \sum (y-\hat y_{model})^2 / \sum (y-\hat y_{base})^2$.
  A positive value means the model beats the historical-volatility forecast.
- **QLIKE:** $L(\sigma^2, h) = \sigma^2/h - \log(\sigma^2/h) - 1$. This is the quasi-likelihood
  loss implied by a Gaussian likelihood. It is robust to noise in the volatility
  proxy (Patton, 2011): ranking models with a noisy but unbiased proxy gives the
  same ordering as ranking them with true variance. It penalizes
  under-prediction more than over-prediction, which matters for risk control.
  *Zero-volatility intervals.* Thinly traded stocks have intervals with no
  price change, where $\sigma^2 = 0$ and QLIKE is undefined. We floor both
  $\sigma^2$ and $h$ at $\epsilon_H^2$, the square of the offset in the log
  target (§3.1, the 1st percentile of positive training RV), so an interval
  below the smallest typical RV is scored as if it were at it. On the July
  test 4 to 5% of scored origins fall below the floor, concentrated in TGP
  (30% at 5 minutes) and, at 30 minutes, in NKE and UBS (26% and 13%), which
  were unusually quiet in July. These rows contribute at most 9% of any
  model's total QLIKE, and dropping them changes QLIKE by at most 0.05 and
  leaves the ordering of models essentially unchanged, so the floor does not
  drive the comparison.
- **Rank correlation (Spearman's ρ)** between predicted and realized volatility.
  It measures whether the model orders intervals correctly regardless of scale,
  which is what matters for ranking or allocating across assets and times.

### 6.2 High-volatility classification metrics
- **PR-AUC:** area under the precision–recall curve. With a rare positive class
  it is more informative than ROC-AUC; a random classifier scores the positive
  share, which is below 10% in our evaluation months (§7.5).
- **Recall and precision at the top 10%:** we flag the 10% of origins with the
  highest predicted probability and report the share of truly high-volatility
  intervals that are flagged (recall) and the share of flags that are correct
  (precision). The threshold is set over all origins of a model before any
  breakdown, so subgroup values use the same operating point.
- **Calibration:** whether predicted probabilities match observed frequencies.
  We assess it with a reliability diagram and the Brier score.

### 6.3 Breakdowns
All metrics are reported by asset, by horizon, by time of day of the forecast
origin (open 09:30–10:30, midday, close 15:00–16:00) and by market-volatility
regime. The regime is the tercile of the cross-asset average trailing
volatility at the origin: each stock's log trailing RV (the baseline forecast)
is centred on its own median, so the regime does not depend on which stocks
trade at that minute, and it uses only information available at the origin.

---

## 7. Results

### 7.1 Overall comparison

Table 7.1 reports the July test. Every model was refitted once on
January to June with the settings chosen in cross-validation and scored once
on July, on the origins where the baseline exists (100,665, 95,365 and 87,415
at 5, 15 and 30 minutes).

**Table 7.1: July test, $R^2_{OOS}$ vs. the historical-volatility baseline.**

| Horizon | Model | Per-asset | Pooled | Pooled + asset norm. |
|:--|:--|--:|--:|--:|
| 5 min | Ridge | 0.446 | 0.401 | 0.446 |
| 5 min | Lasso | 0.439 | 0.409 | 0.447 |
| 5 min | XGBoost | **0.459** | 0.453 | 0.458 |
| 15 min | Ridge | 0.379 | 0.254 | 0.384 |
| 15 min | Lasso | 0.361 | 0.280 | 0.379 |
| 15 min | XGBoost | 0.405 | 0.404 | **0.406** |
| 30 min | Ridge | 0.357 | 0.164 | 0.372 |
| 30 min | Lasso | 0.341 | 0.209 | 0.369 |
| 30 min | XGBoost | 0.389 | 0.389 | **0.395** |

Baseline RMSE in log units: 0.569, 0.297 and 0.230. Sources:
`outputs/tables/linear_summary_final.csv`, `outputs/tables/xgb_summary_final.csv`.

The test month confirms the cross-validation results.

- **Every model beats the baseline.** The best linear model reduces squared
  log error by 45%, 38% and 37% at 5, 15 and 30 minutes, and XGBoost by 46%,
  41% and 39%. Rank correlation of the asset-normalized XGBoost model with
  realized volatility is 0.71, 0.84 and 0.87, against 0.56, 0.76 and 0.83 for
  the baseline.
- **Test scores are at or above cross-validation scores** for every model and
  pipeline (by 0.01 to 0.07 for the best pipelines), so there is no sign of
  overfitting to the validation months. Part of the difference may reflect
  July's conditions and the longer training history (six months against two
  to five in folds 1 to 4).
- **XGBoost is best at every horizon,** ahead of the best linear model by
  0.012, 0.022 and 0.023.
- **The pipeline ranking is unchanged.** Asset-normalized pooling is best or
  within 0.002 of best for all three model families. Naive pooling remains
  costly for linear models (0.16 to 0.21 at 30 minutes against 0.37) and
  nearly free for XGBoost (within 0.007 of the best pipeline).
- **Ridge and Lasso differ more than in cross-validation** for per-asset
  models, where Ridge is ahead by 0.007 to 0.017.

Table 7.1b adds the other regression metrics of §6.1 for every model in
Table 7.1, on the same origins.

**Table 7.1b: July test, MAE, RMSE and QLIKE (lower is better) and Spearman
rank correlation with realized volatility (higher is better).** Bold marks the
best fitted model at each horizon.

| Horizon | Model | Pipeline | MAE | RMSE | QLIKE | Spearman ρ |
|:--|:--|:--|--:|--:|--:|--:|
| 5 min | Baseline | – | 0.405 | 0.569 | 2.045 | 0.564 |
| 5 min | Ridge | Per-asset | 0.308 | 0.424 | 0.663 | 0.701 |
| 5 min | Ridge | Pooled | 0.326 | 0.440 | 0.702 | 0.671 |
| 5 min | Ridge | Pooled + asset norm. | 0.307 | 0.424 | 0.637 | 0.704 |
| 5 min | Lasso | Per-asset | 0.309 | 0.426 | **0.625** | 0.698 |
| 5 min | Lasso | Pooled | 0.322 | 0.438 | 0.728 | 0.676 |
| 5 min | Lasso | Pooled + asset norm. | 0.311 | 0.423 | 0.773 | 0.702 |
| 5 min | XGBoost | Per-asset | 0.305 | **0.419** | 0.708 | 0.707 |
| 5 min | XGBoost | Pooled | **0.304** | 0.421 | 0.659 | **0.710** |
| 5 min | XGBoost | Pooled + asset norm. | 0.306 | **0.419** | 0.778 | 0.705 |
| 15 min | Baseline | – | 0.218 | 0.297 | 0.374 | 0.765 |
| 15 min | Ridge | Per-asset | 0.173 | 0.234 | 0.225 | 0.827 |
| 15 min | Ridge | Pooled | 0.194 | 0.257 | 0.268 | 0.794 |
| 15 min | Ridge | Pooled + asset norm. | 0.172 | 0.234 | 0.219 | 0.829 |
| 15 min | Lasso | Per-asset | 0.176 | 0.238 | 0.219 | 0.819 |
| 15 min | Lasso | Pooled | 0.188 | 0.252 | 0.269 | 0.804 |
| 15 min | Lasso | Pooled + asset norm. | 0.173 | 0.234 | 0.258 | 0.829 |
| 15 min | XGBoost | Per-asset | 0.169 | **0.229** | 0.234 | 0.834 |
| 15 min | XGBoost | Pooled | **0.168** | 0.230 | **0.213** | **0.836** |
| 15 min | XGBoost | Pooled + asset norm. | 0.169 | **0.229** | 0.240 | **0.836** |
| 30 min | Baseline | – | 0.172 | 0.230 | 0.223 | 0.834 |
| 30 min | Ridge | Per-asset | 0.136 | 0.184 | 0.157 | 0.862 |
| 30 min | Ridge | Pooled | 0.160 | 0.210 | 0.198 | 0.825 |
| 30 min | Ridge | Pooled + asset norm. | 0.134 | 0.182 | 0.152 | 0.865 |
| 30 min | Lasso | Per-asset | 0.138 | 0.186 | 0.154 | 0.856 |
| 30 min | Lasso | Pooled | 0.153 | 0.204 | 0.199 | 0.842 |
| 30 min | Lasso | Pooled + asset norm. | 0.133 | 0.182 | 0.179 | 0.868 |
| 30 min | XGBoost | Per-asset | 0.132 | **0.179** | 0.162 | 0.869 |
| 30 min | XGBoost | Pooled | **0.131** | **0.179** | **0.144** | 0.871 |
| 30 min | XGBoost | Pooled + asset norm. | **0.131** | **0.179** | 0.161 | **0.873** |

MAE and RMSE are in log units. Source: `outputs/tables/eval_test_overall.csv`
(`src/evaluation.py`).

MAE, RMSE and rank correlation agree with $R^2_{OOS}$: XGBoost is best or
tied-best on all three at every horizon, and its three pipelines are within
0.002 of each other in RMSE. QLIKE ranks the models differently. Every model
cuts the baseline's QLIKE by 60 to 70% at 5 minutes and by up to 35% at 30
minutes, but the asset-normalized Lasso and XGBoost models score worse than
their RMSE suggests (0.77 and 0.78 at 5 minutes, against 0.62 to 0.66 for the
best models). In July these two models predict 0.01 to 0.03 log units too low
on average, and 75 to 82% of their QLIKE comes from under-predicted intervals.
QLIKE penalizes under-prediction more than over-prediction (§6.1), so a small
downward bias costs more than it does in squared log error. The median QLIKE
of the fitted models lies within 0.04 at every horizon, so the differences
come from a minority of badly under-predicted intervals. If under-predicting
volatility is the costlier error, as in risk control, the strongest models
by QLIKE are per-asset Lasso and asset-normalized Ridge at 5 minutes and the
naively pooled XGBoost model, which has a small upward bias, at 15 and 30
minutes.

### 7.2 Value of quote features
**XGBoost.** We refit all three pipelines without the 37 quote predictors (`--no-quote`). Table 7.2a gives $R^2_{OOS}$ over folds 1–4.

**Table 7.2a: XGBoost $R^2_{OOS}$ with and without quote features (CV, folds 1–4).**

| Horizon | Pipeline | Without quotes | With quotes | Gain |
|:--|:--|--:|--:|--:|
| 5 min | Per-asset | 0.429 | 0.430 | +0.002 |
| 5 min | Pooled | 0.433 | 0.441 | +0.008 |
| 5 min | Pooled + asset norm. | 0.442 | 0.444 | +0.002 |
| 15 min | Per-asset | 0.313 | 0.326 | +0.013 |
| 15 min | Pooled | 0.328 | 0.360 | +0.032 |
| 15 min | Pooled + asset norm. | 0.352 | 0.363 | +0.011 |
| 30 min | Per-asset | 0.275 | 0.288 | +0.014 |
| 30 min | Pooled | 0.298 | 0.341 | +0.043 |
| 30 min | Pooled + asset norm. | 0.330 | 0.348 | +0.018 |

Source: `outputs/tables/xgb_summary.csv`, `xgb_summary_noquote.csv`.

The direction matches the linear models: quote features always help, and more at longer horizons. The size does not. For per-asset and asset-normalized models the gain is 0.01 to 0.02 at 30 minutes, roughly a third to half of the linear gain (0.03 to 0.05), and the naively pooled model gains 0.04, against 0.07 for Lasso. The gain importances explain the difference. In the pooled model the quote group carries 40% of the total split gain at 5 minutes and 16% at longer horizons, led by the 30-minute midpoint realized volatility, which is the single most used predictor at 5 minutes. Midpoint volatility is computed from quotes that update even in minutes without trades, so for the illiquid stocks it is a cleaner measure of the stock's volatility level than trade-based RV, and the pooled model, which has no other way to learn a stock's level, leans on it. Once the stock identity and normalized features are available, the quote share falls to about 20% and spreads out over spread levels and quote activity, and removing the group costs little. In the tree models, then, quote features act mainly as a proxy for which stock and which liquidity regime the row belongs to, and only secondarily as incremental information about the next half hour. The high-volatility classifier shows the same pattern: PR-AUC of the asset-normalized model falls by 0.01 to 0.02 without quotes.

**Linear models.** We refit Ridge and Lasso without the 37 quote and liquidity
predictors (`x_q_*`), keeping the trade, calendar and cross-asset features.
Quote features improve $R^2_{OOS}$ in every pipeline and at every horizon, and
the gain grows with the horizon.

**Table 7.2b: Lasso $R^2_{OOS}$ with and without quote features (CV, folds 1–4).**

| Horizon | Pipeline | Without quotes | With quotes | Gain |
|:--|:--|--:|--:|--:|
| 5 min | Per-asset | 0.419 | 0.428 | +0.009 |
| 5 min | Pooled | 0.377 | 0.385 | +0.008 |
| 5 min | Pooled + asset norm. | 0.415 | 0.427 | +0.012 |
| 15 min | Per-asset | 0.292 | 0.320 | +0.028 |
| 15 min | Pooled | 0.150 | 0.198 | +0.048 |
| 15 min | Pooled + asset norm. | 0.288 | 0.323 | +0.036 |
| 30 min | Per-asset | 0.264 | 0.296 | +0.031 |
| 30 min | Pooled | 0.050 | 0.118 | +0.068 |
| 30 min | Pooled + asset norm. | 0.262 | 0.310 | +0.048 |

Source: `outputs/tables/linear_summary_cv.csv`, `linear_summary_cv_noquote.csv`.

Spreads and quote activity describe slowly varying liquidity conditions, which
matter more for volatility further ahead, whereas at 5 minutes recent trade
activity already carries most of the information. As for XGBoost, the
naively pooled model gains most, consistent with quote variables also helping
it tell stocks apart. Ridge results are within 0.015 of Lasso.

Lasso coefficients of the pooled model point the same way. Among the 15
predictors with the largest average absolute standardized coefficient across
the 12 pooled fits (3 horizons × 4 folds), three are quote variables: 30-minute
midpoint realized volatility, the current relative spread and its 30-minute
mean. All three are retained in every fit. The other leading predictors are
recent trade intensity (5-minute tick counts), the opening-30-minutes
indicator, short-window high-low ranges and the cross-asset 30-minute RV.
Because many predictors are nearly collinear (for example, 5-minute tick sums
and means differ only by a constant factor), coefficient magnitudes are shared
among correlated features and indicate which information is selected rather
than individual effect sizes. In the pooled model, spread levels may also
partly proxy for asset identity.

**July test.** The test month keeps the direction (quote features never hurt
by more than 0.001) but splits the effect more sharply by pipeline.

**Table 7.2c: Gain in $R^2_{OOS}$ from quote features on the July test.**

| Horizon | Model | Per-asset | Pooled | Pooled + asset norm. |
|:--|:--|--:|--:|--:|
| 5 min | Lasso | +0.027 | +0.008 | +0.001 |
| 5 min | Ridge | +0.019 | +0.013 | +0.005 |
| 5 min | XGBoost | +0.003 | +0.012 | +0.001 |
| 15 min | Lasso | +0.088 | +0.038 | −0.001 |
| 15 min | Ridge | +0.059 | +0.053 | +0.016 |
| 15 min | XGBoost | +0.015 | +0.044 | +0.006 |
| 30 min | Lasso | +0.129 | +0.051 | +0.000 |
| 30 min | Ridge | +0.093 | +0.080 | +0.022 |
| 30 min | XGBoost | +0.022 | +0.069 | +0.011 |

Sources: `outputs/tables/linear_summary_final*.csv`, `outputs/tables/xgb_summary*_final.csv`.

For the asset-normalized pooled models, quote data add at most 0.02, and
nothing for Lasso. For naively pooled models of both families and for
per-asset linear models, the gain at 30 minutes is 0.05 to 0.13. The value of
quote data is therefore largest where the rest of the model is weakest:
without stock identity, quotes help the model place each stock's volatility
level, and in a per-asset linear fit on one stock's data, midpoint volatility
is a less noisy volatility measure than trade-based RV, especially for stocks
with stale trade prices. Once a model is fitted on all stocks with
stock-relative features, the trade, calendar and cross-asset predictors
already carry most of the same information. These test gains rest on one
month, and on 8 to 10 trading days for five stocks.

### 7.3 Pooled versus per-asset models
**Linear models.** Table 7.3a reports out-of-sample $R^2$ relative to the
historical-volatility baseline, pooled over the four validation months (March
to June). Ridge and Lasso give almost identical results, so we show Lasso.

**Table 7.3a: Linear models, $R^2_{OOS}$ vs. baseline (Lasso, CV, folds 1–4; Ridge within 0.015).**

| Horizon | Per-asset | Pooled | Pooled + asset norm. | Baseline RMSE |
|:--|--:|--:|--:|--:|
| 5 min  | 0.428 | 0.385 | 0.427 | 0.582 |
| 15 min | 0.320 | 0.198 | 0.323 | 0.303 |
| 30 min | 0.296 | 0.118 | 0.310 | 0.240 |

Source: `outputs/tables/linear_summary_cv.csv`.

Three patterns stand out.

1. **Linear models beat the baseline at every horizon,** reducing squared log
   error by 43%, 32% and 31% at 5, 15 and 30 minutes. The gain is largest at
   5 minutes, where a 5-minute trailing window is a noisy forecast; longer
   trailing windows average out much of that noise (baseline RMSE falls from
   0.58 to 0.24), leaving less for the model to add.
2. **Naive pooling hurts, and more so at longer horizons.** Without asset
   information the pooled model falls to $R^2_{OOS} = 0.20$ at 15 minutes and
   0.12 at 30 minutes, less than half of the other pipelines. A single set of
   raw-scale coefficients cannot represent stocks whose typical volatility,
   volume and spreads differ widely (Table 2.1).
3. **Asset-normalized pooling matches or beats per-asset models** (0.427 vs.
   0.428 at 5 minutes, 0.323 vs. 0.320 at 15, 0.310 vs. 0.296 at 30). Once
   level differences are removed, the stocks share enough structure that one
   model serves all 17, and the extra data helps most at the longest horizon.

**XGBoost.** Table 7.3b repeats the comparison for XGBoost on the same rows.

**Table 7.3b: XGBoost, $R^2_{OOS}$ vs. baseline (CV, folds 1–4).**

| Horizon | Per-asset | Pooled | Pooled + asset norm. | Best linear (Table 7.3a) |
|:--|--:|--:|--:|--:|
| 5 min | 0.430 | 0.441 | 0.444 | 0.428 |
| 15 min | 0.326 | 0.360 | 0.363 | 0.323 |
| 30 min | 0.288 | 0.341 | 0.348 | 0.310 |

Spearman rank correlation of the asset-normalized model with realized volatility is 0.73, 0.85 and 0.88 at the three horizons, against 0.60, 0.79 and 0.84 for the baseline.

![Figure 7.3](../outputs/figures/fig_xgb_r2_by_pipeline.png)

**Figure 7.3: $R^2_{OOS}$ vs. the historical-volatility baseline by pipeline and horizon** (CV, folds 1–4). Lasso from Table 7.3a, XGBoost from Table 7.3b. Source: `src/xgb_figures.py`.

Three points follow. First, XGBoost beats the best linear model at every horizon, by 0.016 at 5 minutes, 0.040 at 15 and 0.038 at 30; the 30-minute error reduction relative to the baseline rises from 31% to 35%. In cross-validation the advantage comes entirely from pooled training. Per-asset XGBoost and per-asset Lasso are within 0.01 of each other at every horizon (0.430 vs. 0.428, 0.326 vs. 0.320, 0.288 vs. 0.296), so with the two to five months of per-stock history in folds 1 to 4 the flexibility of trees buys nothing over a regularized linear fit. On the July test, where each per-asset model is trained on six months, per-asset XGBoost leads per-asset Lasso by 0.020, 0.044 and 0.048 (Table 7.1). Trees therefore need more data than linear models to pay off, whether that data comes from other stocks or from a longer history of the same stock. With all stocks' data, trees can exploit nonlinear structure (saturation in the response to recent activity, interactions with time of day) that a linear model cannot represent, and this matters more at 15 and 30 minutes than at 5.

Second, the pipeline ranking differs from the linear case. Naive pooling does not hurt XGBoost; it is the second-best pipeline everywhere and beats per-asset models by 0.03 to 0.05 at 15 and 30 minutes. Trees can carve the feature space into regions that correspond to individual stocks (the pooled model's heavy use of midpoint volatility and spread levels in §7.2 is this mechanism), so a single raw-scale model is not forced to share one slope across stocks the way a linear model is. Asset normalization still adds a consistent 0.003 to 0.007 and is the best pipeline at every horizon, but the large linear penalty for pooling is a property of linear models, not of pooling itself.

Third, per-asset models are the weakest tree pipeline, and the gap widens with the horizon (0.014 at 5 minutes, 0.06 at 30). With 10,000 to 40,000 training origins per stock in the early folds, each per-asset model stops after about 90 boosting rounds, against several hundred for the pooled models. The extra data matter more for a flexible model than for Ridge or Lasso.

By fold, every XGBoost pipeline is weakest in fold 2 (April, the quietest month relative to its training period) and strongest in folds 3 and 4; the asset-normalized model's 15-minute $R^2_{OOS}$ is 0.38, 0.32, 0.37 and 0.38 in folds 1 to 4 (`outputs/tables/xgb_by_fold.csv`).

**July test.** The pipeline comparison holds on the test month (Table 7.1).
For linear models, naive pooling is still the weakest pipeline by a wide
margin (Lasso 0.209 against 0.369 at 30 minutes), and asset-normalized pooling
beats per-asset Lasso by 0.008 to 0.028. For XGBoost the three pipelines
converge to within 0.007 of each other, and asset-normalized pooling is best
at 15 and 30 minutes.

### 7.4 Accuracy by asset, horizon and time of day

This section breaks the July test down by stock, by time of day and by
market-volatility regime (§6.3). It compares the baseline with the
asset-normalized pooled Lasso and XGBoost models, the best pipeline of each
family; variation by horizon is in Table 7.1. Breakdowns for every model and
pipeline, and the same breakdowns over folds 1–4, are in
`outputs/tables/eval_test_by_*.csv` and `eval_cv_by_*.csv`. The
cross-validation patterns are the same unless noted.

**By stock.**

**Table 7.4a: July test, $R^2_{OOS}$ vs. the baseline by stock and horizon
(asset-normalized pooled models).**

| Stock | Baseline RMSE, 5 min | Lasso 5 | Lasso 15 | Lasso 30 | XGBoost 5 | XGBoost 15 | XGBoost 30 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ABR | 0.484 | 0.44 | 0.37 | 0.39 | 0.42 | 0.32 | 0.29 |
| AMZN | 0.401 | 0.35 | 0.12 | 0.04 | 0.39 | 0.23 | 0.28 |
| ASML | 0.457 | 0.45 | 0.41 | 0.43 | 0.44 | 0.38 | 0.41 |
| BA | 0.392 | 0.41 | 0.38 | 0.28 | 0.44 | 0.43 | 0.34 |
| COIN | 0.516 | 0.40 | 0.39 | 0.35 | 0.40 | 0.38 | 0.29 |
| GS | 0.409 | 0.44 | 0.42 | 0.46 | 0.46 | 0.45 | 0.47 |
| NET | 0.420 | 0.35 | 0.29 | 0.33 | 0.38 | 0.32 | 0.35 |
| NFLX | 0.402 | 0.43 | 0.39 | 0.41 | 0.45 | 0.42 | 0.48 |
| NIO | 0.459 | 0.43 | 0.33 | 0.36 | 0.48 | 0.44 | 0.51 |
| NKE | 0.362 | 0.44 | 0.43 | 0.44 | 0.45 | 0.44 | 0.43 |
| NVDA | 0.386 | 0.45 | 0.35 | 0.43 | 0.47 | 0.38 | 0.45 |
| TGP | 1.211 | 0.48 | 0.41 | 0.41 | 0.49 | 0.43 | 0.42 |
| TSLA | 0.434 | 0.45 | 0.39 | 0.48 | 0.45 | 0.39 | 0.44 |
| UAL | 0.415 | 0.36 | 0.22 | 0.23 | 0.43 | 0.40 | 0.44 |
| UBS | 0.413 | 0.42 | 0.26 | 0.27 | 0.44 | 0.33 | 0.33 |
| USX | 1.096 | 0.46 | 0.45 | 0.41 | 0.47 | 0.47 | 0.39 |
| ZNGA | 0.524 | 0.44 | 0.38 | 0.31 | 0.45 | 0.41 | 0.39 |

Source: `outputs/tables/eval_test_by_asset.csv`.

![Figure 7.4](../outputs/figures/fig_eval_test_r2_by_asset.png)

**Figure 7.4: $R^2_{OOS}$ vs. the historical-volatility baseline by stock,
July test** (asset-normalized pooled Lasso and XGBoost). Source:
`src/evaluation.py`.

- **The thinly traded stocks are the hardest to forecast in absolute terms,
  not relative to the baseline.** TGP and USX have two to three times the
  baseline log RMSE of the other stocks at 5 minutes (1.21 and 1.10, against
  0.36 to 0.52), because intervals without a price change make their log RV
  jumpy. Yet both models reduce squared log error for them as much as for any
  stock ($R^2_{OOS}$ 0.39 to 0.49).
- **XGBoost is more uniform across stocks.** At 30 minutes its per-stock
  $R^2_{OOS}$ ranges from 0.28 (AMZN) to 0.51 (NIO), against 0.04 (AMZN) to
  0.48 (TSLA) for Lasso, and the standard deviation across stocks is a
  quarter to a third lower at 15 and 30 minutes. XGBoost is ahead on 13, 13
  and 11 of the 17 stocks at 5, 15 and 30 minutes.
- **Lasso's weak cases are quiet, liquid stocks.** At 15 and 30 minutes Lasso
  reaches only 0.04 to 0.27 for AMZN, UAL and UBS, against 0.23 to 0.44 for
  XGBoost. AMZN and UBS are also the stocks whose volatility level the
  unseen-stock model misjudges in §8.1. One set of linear slopes on
  standardized features fits these stocks less well than the rest, whereas
  trees can treat them separately. In cross-validation the weakest stock for
  both models is COIN, which has the shortest training history (it is scored
  only in folds 3 and 4, §4.3): Lasso reaches −0.05 at 30 minutes and
  XGBoost 0.24.

**By time of day.** Because the first $H$ minutes of each session are not
scored and the forecast window must end by 16:00, the open and close bins hold
fewer origins at longer horizons (at 30 minutes they cover 10:00–10:30 and
15:00–15:30).

**Table 7.4b: July test, accuracy by time of day of the forecast origin.**

| Horizon | Time of day | Origins | Baseline RMSE | Lasso $R^2_{OOS}$ | XGBoost $R^2_{OOS}$ | Lasso QLIKE | XGBoost QLIKE |
|:--|:--|--:|--:|--:|--:|--:|--:|
| 5 min | Open | 14,575 | 0.596 | 0.415 | 0.441 | 0.714 | 0.678 |
| 5 min | Midday | 71,550 | 0.574 | 0.456 | 0.460 | 0.788 | 0.830 |
| 5 min | Close | 14,540 | 0.513 | 0.436 | 0.470 | 0.760 | 0.622 |
| 15 min | Open | 11,925 | 0.323 | 0.410 | 0.459 | 0.223 | 0.211 |
| 15 min | Midday | 71,550 | 0.297 | 0.379 | 0.395 | 0.250 | 0.237 |
| 15 min | Close | 11,890 | 0.271 | 0.335 | 0.405 | 0.345 | 0.288 |
| 30 min | Open | 7,950 | 0.290 | 0.561 | 0.594 | 0.152 | 0.141 |
| 30 min | Midday | 71,550 | 0.222 | 0.346 | 0.366 | 0.163 | 0.149 |
| 30 min | Close | 7,915 | 0.225 | 0.244 | 0.320 | 0.351 | 0.286 |

Source: `outputs/tables/eval_test_by_tod.csv`.

- **The gains are largest after the open at 15 and 30 minutes** (XGBoost
  0.46 and 0.59, against 0.40 and 0.37 at midday). At those origins the
  trailing window still contains the opening burst, whose volatility decays
  quickly, so the baseline overpredicts the next interval by 0.12 and 0.19
  log units on average, and its RMSE is highest there. The models learn this
  decay from the time-of-day features; their bias at the open is small and
  slightly negative (−0.05 to −0.06).
- **The close is the hardest period at 30 minutes** (Lasso 0.24, XGBoost
  0.32). Here the baseline underpredicts slightly (by 0.04 to 0.05 at 15 and
  30 minutes), and at 30 minutes Lasso's QLIKE is twice its midday value.
  XGBoost's lead over Lasso is largest at the close in July (0.07 to 0.08 at
  15 and 30 minutes) and
  is 0.05 there in cross-validation, consistent with a nonlinear end-of-day
  pattern that trees capture more easily.

**By market regime.**

**Table 7.4c: July test, accuracy by market-volatility regime** (terciles of
the cross-asset average trailing volatility, §6.3).

| Horizon | Market regime | Origins | Baseline RMSE | Lasso $R^2_{OOS}$ | XGBoost $R^2_{OOS}$ | Lasso QLIKE | XGBoost QLIKE |
|:--|:--|--:|--:|--:|--:|--:|--:|
| 5 min | Low | 33,332 | 0.566 | 0.464 | 0.470 | 0.766 | 0.812 |
| 5 min | Middle | 33,791 | 0.564 | 0.448 | 0.456 | 0.863 | 0.866 |
| 5 min | High | 33,542 | 0.577 | 0.429 | 0.448 | 0.690 | 0.655 |
| 15 min | Low | 32,327 | 0.290 | 0.395 | 0.410 | 0.227 | 0.219 |
| 15 min | Middle | 30,980 | 0.292 | 0.336 | 0.358 | 0.329 | 0.301 |
| 15 min | High | 32,058 | 0.310 | 0.402 | 0.442 | 0.221 | 0.201 |
| 30 min | Low | 29,680 | 0.208 | 0.296 | 0.318 | 0.147 | 0.138 |
| 30 min | Middle | 28,937 | 0.226 | 0.298 | 0.330 | 0.246 | 0.211 |
| 30 min | High | 28,798 | 0.254 | 0.475 | 0.499 | 0.144 | 0.134 |

Source: `outputs/tables/eval_test_by_regime.csv`.

At 5 minutes the regime hardly matters ($R^2_{OOS}$ 0.43 to 0.47). At 30
minutes the models add most when the whole market is volatile: XGBoost
reaches 0.50 in the high-volatility third, against 0.32 to 0.33 in the other
two (0.48 against 0.23 to 0.29 in cross-validation). In calm periods the
trailing window is already a good forecast of the next half hour, so there is
less for trade and quote activity to add.

### 7.5 High-volatility classification
Table 7.5 reports the top-decile classifier of §5.3 over folds 1–4. Because each stock's cutoff is its training 90th percentile and volatility fell through the spring, the positive share in the evaluation months is 6.2%, 4.8% and 3.8% at the three horizons rather than 10% (§4.4), and it ranges from 13% in March to about 1% in June at 15 minutes. PR-AUC is therefore reported next to the positive share, which is also the score of a random classifier.

**Table 7.5: XGBoost top-decile classifier (CV, folds 1–4, all four months pooled).**

| Horizon | Pipeline | PR-AUC | Positive share | Recall at top 10% flagged | Precision at top 10% | Brier (model / constant) |
|:--|:--|--:|--:|--:|--:|--:|
| 5 min | Per-asset | 0.511 | 0.062 | 0.65 | 0.41 | 0.041 / 0.058 |
| 5 min | Pooled | 0.509 | 0.062 | 0.64 | 0.40 | 0.041 / 0.058 |
| 5 min | Pooled + asset norm. | 0.536 | 0.062 | 0.66 | 0.41 | 0.040 / 0.058 |
| 15 min | Per-asset | 0.594 | 0.048 | 0.77 | 0.37 | 0.028 / 0.046 |
| 15 min | Pooled | 0.593 | 0.048 | 0.77 | 0.37 | 0.029 / 0.046 |
| 15 min | Pooled + asset norm. | 0.634 | 0.048 | 0.79 | 0.38 | 0.027 / 0.046 |
| 30 min | Per-asset | 0.605 | 0.038 | 0.81 | 0.31 | 0.022 / 0.037 |
| 30 min | Pooled | 0.632 | 0.038 | 0.82 | 0.31 | 0.022 / 0.037 |
| 30 min | Pooled + asset norm. | 0.663 | 0.038 | 0.83 | 0.32 | 0.021 / 0.037 |

Sources: `outputs/tables/xgb_summary.csv` (PR-AUC, positive share) and `outputs/tables/eval_cv_hv_overall.csv` (recall, precision, Brier; `src/evaluation.py`). All columns use the same origins as the regression results (the first $H$ minutes of each session are not scored, §6). Because only 3.8 to 6.2% of origins are positive, precision when flagging 10% of origins is at most 0.38 to 0.62.

The classifier separates high-volatility intervals well above chance: PR-AUC is nine to seventeen times the positive share, and flagging the 10% of origins with the highest probability recovers two thirds to over four fifths of the true top-decile intervals, with roughly one true positive in every three flags (precision 0.32 to 0.41). The asset-normalized pipeline is best at every horizon, by a larger margin than in the regression task (0.03 to 0.04 PR-AUC over the pooled model at 15 and 30 minutes). Scores improve with the horizon, in line with the regression results. Probabilities are well calibrated without any adjustment: in the top probability decile the mean predicted probability and the observed positive rate agree within 0.04 (0.42 vs. 0.41 at 5 minutes, 0.37 vs. 0.38 at 15, 0.28 vs. 0.32 at 30), and the Brier score is 31 to 43% below that of a constant forecast at the observed positive rate. The probabilities are slightly too high in the low-probability deciles at 15 and 30 minutes, which reflects the fall in volatility between the training and evaluation months (Figure 7.5).

![Figure 7.5](../outputs/figures/fig_eval_cv_reliability.png)

**Figure 7.5: Reliability diagram of the XGBoost top-decile classifier** (CV, folds 1–4). Each point is a decile of predicted probability; points on the dashed line are perfectly calibrated. Source: `src/evaluation.py`, `outputs/tables/eval_cv_hv_reliability.csv`.

By fold the picture is less uniform. PR-AUC of the asset-normalized model is 0.64 to 0.76 in March, when 12 to 14% of origins are positive, and 0.17 to 0.34 in April and June, when 1 to 3% are. Part of this is the base rate; part is that a cutoff fixed in the more volatile first quarter becomes an extreme-tail label once the market calms, and extreme tails are harder to predict. A rolling or evaluation-month cutoff would give more comparable scores across months.

**By stock and time of day.** Scores differ more across stocks than across pipelines. PR-AUC of the asset-normalized model is highest for NIO, TSLA and BA (0.65 to 0.86, with 5 to 8% positives) and lowest for TGP, USX, COIN and ZNGA (0.18 to 0.48, with 1 to 5% positives): the two illiquid stocks, whose zero-volatility intervals make the label noisy, COIN with its short history, and ZNGA. By time of day, high-volatility intervals cluster after the open, where 12 to 23% of origins are positive against 1.4 to 3.5% at midday and the close, and the classifier catches 83 to 93% of them in its top 10%. PR-AUC is lowest at the close (0.25 to 0.55), but relative to the base rate the close is not the harder period: there PR-AUC is 11 to 39 times the positive share, against 3 to 6 times at the open. The classifier's strength at the open therefore reflects that high-volatility intervals are common there, as much as skill. Per-stock and per-period values are in `outputs/tables/eval_cv_hv_by_asset.csv` and `eval_cv_hv_by_tod.csv`.

---

## 8. Additional Experiments

### 8.1 Leave-one-asset-out generalization
Can a model forecast the volatility of a stock it has never seen? For each of the 17 stocks we train the pooled XGBoost model (raw features, no stock indicator, since the held-out stock has none) on the other 16 stocks over January–May and score the held-out stock in June, following §4.6. Cross-asset averages are rebuilt without the held-out stock and $\epsilon_H$ is refitted on the other stocks. The comparison is the in-sample pooled model of §7.3 on the same June rows of the same stock (fold 4).

**Table 8.1: Leave-one-asset-out, $R^2_{OOS}$ vs. baseline in June, by held-out stock.**

| | H = 5 | | H = 15 | | H = 30 | |
|:--|--:|--:|--:|--:|--:|--:|
| | Unseen | Seen | Unseen | Seen | Unseen | Seen |
| Median over 17 stocks | 0.42 | 0.43 | 0.34 | 0.37 | 0.31 | 0.37 |
| All rows pooled | 0.39 | 0.44 | 0.21 | 0.37 | 0.10 | 0.38 |
| Stocks with $R^2_{OOS}<0$ | 0 | 0 | 3 (UBS, AMZN, ZNGA) | 0 | 4 (UBS, AMZN, ZNGA, TGP) | 0 |
| Stocks with rank correlation above the baseline | 17 | | 17 | | 15 | |

"Seen" is the pooled model of §7.3 trained on all 17 stocks, scored on the same rows. Per-stock values are in `outputs/tables/xgb_loao_by_asset.csv`.

![Figure 8.1](../outputs/figures/fig_loao_by_asset.png)

**Figure 8.1: Leave-one-asset-out at H = 30 by held-out stock.** Left: $R^2_{OOS}$ in June of the model that never saw the stock (diamonds) against the pooled model trained on all stocks (circles). Right: mean forecast error of the unseen-stock model, with each stock's mean June log RV. Stocks are ordered by that level, quietest at the top. Source: `src/xgb_figures.py`.

For the typical stock, very little is lost: the median $R^2_{OOS}$ of the unseen-stock model is within 0.01 of the seen-stock model at 5 minutes and within 0.03 to 0.06 at 15 and 30 minutes, and NVDA, GS, UAL, ASML, COIN, TSLA and NFLX are forecast about as well unseen as seen at every horizon. The volatility dynamics that the model learns, how recent realized volatility, ranges, trade intensity and time of day map into the next half hour, transfer across stocks.

The pooled totals are much lower at 15 and 30 minutes because a few stocks fail. UBS, AMZN, ZNGA and TGP have negative $R^2_{OOS}$ at 30 minutes (UBS: −3.0), and the failure is a level error, not a ranking error. UBS and AMZN are the two quietest stocks in June (mean 30-minute log RV of −5.66 and −5.60, against −4.8 to −5.5 for the others), and the model's forecasts for them are 0.19 to 0.26 log units too high; TGP, the most irregular stock, is overpredicted by 0.30; USX, the most volatile, is underpredicted by 0.20. Without a stock indicator, the model infers the level from features that are themselves stock-specific (spread, midpoint volatility, volume), and for a stock outside the range of the 16 it has seen that inference is biased toward the training stocks. The baseline has no such bias, since it is the stock's own trailing volatility, and at 30 minutes, where the baseline is already accurate (RMSE 0.24), a bias of 0.25 is enough to lose to it. Rank correlation tells the other half of the story: within each held-out stock the unseen model orders intervals better than the baseline for all 17 stocks at 5 and 15 minutes and for 15 of 17 at 30 minutes, including UBS and AMZN.

Two conclusions follow for §9. Pooling transfers *relative* volatility structure well, but the volatility *level* of an unseen stock has to come from the stock itself. A model for unseen assets should therefore predict the deviation from the stock's own trailing volatility (that is, $y_{t,H}-\hat y^{\text{base}}_{t,H}$) rather than the level, or be given a few days of the new stock's history to anchor it. This is also the mechanism behind the asset-normalized pipeline's advantage in §7.3: the stock indicator and per-stock standardization supply exactly the level information that the unseen-stock model lacks. The high-volatility classifier was also run in this design with a pooled cutoff, but under that cutoff the quiet stocks have fewer than 1% positives in June (UBS and AMZN have none at 15 and 30 minutes), so its PR-AUC is not informative and is not reported.

### 8.2 Sensitivity to rolling-window length

We held the prediction horizon $H$ fixed and varied the length $W$ of past
volatility history in a simple forecast, $\widehat{RV}_{t,H} =
RV^{past}_{t,W}\sqrt{H/W}$. The scale factor projects the historical
per-minute variance rate over $H$ minutes. When $W=H$ this recovers the
project's historical-volatility baseline. Within each horizon we scored
all three lookbacks on identical asset-minute origins. Errors are calculated
after applying $\log(RV+\epsilon_H)$ to both the observation and forecast,
using the offset for the forecast horizon even when $W$ differs from $H$.

| Forecast horizon | Matched origins, March–June | RMSE, past 5 min | RMSE, past 15 min | RMSE, past 30 min |
|---|---:|---:|---:|---:|
| 5 min | 505,636 | 0.577 | 0.493 | 0.491 |
| 15 min | 491,386 | 0.429 | 0.301 | 0.281 |
| 30 min | 470,011 | 0.399 | 0.264 | 0.240 |

The 30-minute lookback gave the lowest MAE and RMSE for this forecast in
each of the four validation months at all three horizons. For the 5-minute
horizon, pooled RMSE moved from 0.493 to 0.491 when extending the
lookback from 15 to 30 minutes. Short periods with no price movement can
produce large log errors when volatility resumes, so the chosen offset and
the mix of liquid and thinly traded stocks matter to this comparison.
The experiment uses a fixed persistence rule. The effect of window choice
on fitted models remains a separate question. [Monthly MAE and RMSE](../outputs/tables/trade_window_sensitivity.csv)

For the offset comparison we require only the matching lookback at each
horizon, so more 5- and 15-minute origins qualify. In March–June, 2.23% of
541,261 eligible 5-minute origins had zero forward RV. Under the former
offset of 1e-8, those rows accounted for 46.2% of squared log error. Rows
with zero RV on either side accounted for 93.1%. With the calibrated offset
the latter share was 37.2%, and baseline log RMSE moved from 2.305 to 0.582.
The raw baseline forecast is the same in both calculations, with 5-minute
raw-RV RMSE of 0.001496 under either transform. The change in log RMSE
measures a change in the error scale. [All three horizons](../outputs/tables/trade_baseline_epsilon_comparison.csv)

---

## 9. Conclusions

**1. Nonlinear models versus baselines.** Every fitted model beats the
historical-volatility baseline by a wide margin. On the July test, the best
linear model reduces squared log error by 45%, 38% and 37% at 5, 15 and 30
minutes, and XGBoost by 46%, 41% and 39%; cross-validation gives a similar
picture. XGBoost is the best model at every horizon in both, but its margin
over the best linear model is modest (0.01 to 0.04 in $R^2_{OOS}$) and depends
on data. In cross-validation, with two to five months of history per stock,
per-asset trees match per-asset Lasso and the whole advantage comes from
pooling; on the test month, with six months per stock, per-asset trees lead
per-asset Lasso by 0.02 to 0.05. XGBoost's edge therefore needs enough data,
from pooling across stocks or from a longer per-stock history. The nonlinear
structure it exploits (saturation and interactions with time of day) matters
more at 15 and 30 minutes than at 5. QLIKE, which penalizes under-prediction
more heavily, orders the fitted models differently: the asset-normalized Lasso
and XGBoost models carry a small downward bias in July and score worse than
per-asset Lasso, asset-normalized Ridge and naively pooled XGBoost (§7.1). The
best model therefore also depends on whether over- or under-prediction is the
costlier error.

**2. Value of quote features.** Bid-ask and quote-activity variables never hurt
and help most at longer horizons, but how much they add depends on the rest of
the model. They add 0.05 to 0.13 in $R^2_{OOS}$ at 30 minutes for naively
pooled models and per-asset linear models on the test month, and at most 0.02
for asset-normalized pooled models. Lasso consistently retains spread and
midpoint-volatility variables, and the trees lean on them most when stock
identity is missing. Quote data are thus most valuable as a cleaner measure
of each stock's volatility and liquidity level; beyond a well-specified pooled
model, their incremental information about the next half hour is small.

**3. Pooled versus per-asset models.** Pooling helps when the model can account
for differences between stocks. The asset-normalized pooled model is the best
or tied-best pipeline for both model families at every horizon, in
cross-validation and on the test month. For linear models, naive pooling is
costly ($R^2_{OOS}$ of 0.21 against 0.37 at 30 minutes in July), because one
set of raw-scale coefficients must fit stocks with very different levels.
Trees can isolate stock-specific regions of the feature space on their own,
so naive pooling costs XGBoost little (at most 0.007 in cross-validation and
in July). Leave-one-asset-out confirms the mechanism: a pooled model
applied to an unseen stock keeps most of its skill for the typical stock
(median $R^2_{OOS}$ within 0.01 to 0.06 of the seen-stock model) and ranks
intervals better than the baseline for almost every stock, but misjudges the
volatility level of the quietest stocks by 0.2 to 0.3 log units, which turns
$R^2_{OOS}$ negative for four of 17 stocks at 30 minutes. What transfers across
stocks is relative structure; the level must come from the stock itself.

**4. Variation across assets, horizons and times of day.** Gains over the
baseline are largest at 5 minutes, where a short trailing window is a noisy
forecast, and smaller at 15 and 30 minutes, where it is already accurate.
Accuracy also varies over time: every XGBoost pipeline is weakest in April,
the quietest month relative to its training period, and all models score
slightly higher in July than in cross-validation. Across stocks (§7.4), the
illiquid TGP and USX have two to three times the error of the other stocks in
absolute terms, but the models improve on the baseline as much for them as
for any stock. The weakest relative gains are for quiet, liquid stocks: at 15
and 30 minutes Lasso falls to $R^2_{OOS}$ of 0.04 to 0.27 for AMZN, UAL and
UBS, while XGBoost stays at 0.23 to 0.44, so trees are also the more uniform
model across stocks. Within the day, the gains are largest after the open,
where the trailing window still contains the opening burst and overpredicts
the next interval, and smallest near the close at 30 minutes. Across market
conditions, they are largest when the whole market is volatile (XGBoost
reaches 0.50 at 30 minutes in the most volatile third of origins, against 0.32
to 0.33 in the others).

**High-volatility classification.** The XGBoost top-decile classifier separates
high-volatility intervals well above chance (PR-AUC about nine to seventeen
times the positive share), catches two thirds to four fifths of them in its
top 10% of flags, and is well calibrated without adjustment (§7.5). Its scores
track the base rate, which fell from 13% in March to about 1% in June at 15 minutes because each cutoff is fixed in the more volatile first quarter; a
rolling cutoff would make scores comparable across months.

**Limitations.** The sample covers about seven months of 2021, essentially a
single market regime, and volatility fell after the first quarter (§4.4). The
July test month contains only 8 to 10 trading days for TSLA, AMZN, NET, USX
and NVDA, so test-month differences of 0.01 to 0.02 between models should not
be over-read. Two thinly traded stocks (TGP and USX) have many zero-volatility
5-minute windows, so results at that horizon depend on the choice of
$\epsilon_H$ (§3.1, §8.2). The baseline uses a same-length trailing window,
which §8.2 shows is not the strongest persistence rule, so $R^2_{OOS}$ partly
reflects the weakness of that rule. All models are scored from the $H$-th
minute of each session onward, so the first minutes after the open, where
volatility is highest, are not evaluated. Pooled Lasso fits use the most
recent 200,000 training rows for computational reasons.

**Future work.** Natural extensions are a stronger econometric benchmark such
as HAR-RV (Corsi, 2009), longer samples covering several volatility regimes,
horizon-specific lookback windows, forecasting the deviation from a stock's
own trailing volatility so that pooled models transfer to new stocks (§8.1),
and evaluating forecasts directly in an execution or risk-control task.

---

## References

- Andersen, T. G., & Bollerslev, T. (1998). Answering the skeptics: Yes, standard volatility models do provide accurate forecasts. *International Economic Review*, 39(4), 885–905.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267–288.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.

## Appendix

- A.1 Reproducing the cleaned data: see [`data_handoff.md`](data_handoff.md).
- A.2 Full per-asset diagnostics: `outputs/tables/cleaning_diagnostics.csv`.
- A.3 Code: `src/data_cleaning.py` and `src/eda.py` (§2), `src/trade_features.py`
  (§3.1 to 3.3), `src/quote_features.py` (§3.4, 3.5), `src/splits.py` (§4),
  `src/linear_models.py` (§5.1, 5.2), `src/xgb_models.py` and
  `src/xgb_figures.py` (§5.3, 8.1), `src/evaluation.py` (§6, 7). Tables cited
  in the text are in `outputs/tables/`, figures in `outputs/figures/`.

### A.4 Contributions

| Member | Code | Report sections |
|:--|:--|:--|
| A (Angie) | Data cleaning, evaluation metrics, tables and plots | 2, 6, 7.1 (Table 7.1b), 7.4, 7.5 |
| B (Tian) | Volatility target, price, volatility and trading-activity features | 3.1 to 3.3, 8.2 |
| C (Weihang) | Quote, calendar and cross-asset features; validation splits | 3.4 to 3.6, 4 |
| D (Sumin) | Baseline, Ridge and Lasso across the three pipelines; report lead | Abstract, 1, 5.1, 5.2, 5.4, 7.1 to 7.3 (linear), 9 |
| E (Manyun) | XGBoost across the three pipelines, quote ablation, leave-one-asset-out | 5.3, 5.4 (XGBoost), 7.2, 7.3 (XGBoost), 7.5, 8.1 |

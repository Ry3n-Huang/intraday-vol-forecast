"""Build Role C's quote, calendar and cross-asset predictors.

Run from the repository root with `python src/quote_features.py`. Rows and
timing follow Role B: the timestamp identifies the start of a completed bar,
and every value in a row uses only bars that have closed by the end of it.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

if __package__:
    from .config import WINDOWS
else:
    from config import WINDOWS


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["asset", "ts"]
ROLL_WINDOWS = tuple(w for w in WINDOWS if w > 1)  # rolling statistics need > 1 bar
IMBALANCE = ("volume", "ticks")
MINUTES_PER_SESSION = 390
TOD_HARMONICS = 3
EDGE_MINUTES = 30
XS_MIN_ASSETS = 3
# Stocks whose primary listing is in Europe: (home time zone, home close in
# minutes after local midnight). Converting time zones handles the two weeks
# in March when only the U.S. was on daylight saving time.
HOME_MARKET_CLOSE = {
    "ASML": ("Europe/Amsterdam", 17 * 60 + 30),
    "UBS": ("Europe/Zurich", 17 * 60 + 30),
}
# Column-name prefixes, so a model can drop a whole family (e.g. the quote ablation).
FAMILIES = {"quote": "x_q_", "calendar": "x_cal_", "cross_asset": "x_xs_"}
INPUT_COLUMNS = [
    *KEYS, "date", "minute_idx", "has_bid", "has_ask",
    "bid_close_ffill", "ask_close_ffill", "trade_close_ffill",
    *(f"{side}_{name}" for side in ("bid", "ask") for name in IMBALANCE),
]


def family_columns(columns, family: str) -> list:
    """Return the columns that belong to 'quote', 'calendar' or 'cross_asset'."""
    return [c for c in columns if c.startswith(FAMILIES[family])]


def _sorted(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("The cleaned frame contains no rows.")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Expected nonmissing keys and a unique row per (asset, ts).")
    return frame.sort_values(KEYS).reset_index(drop=True)


def _runs(frame: pd.DataFrame):
    """Mark the first row of each unbroken same-session stretch, as Role B does."""
    new_run = frame["date"].ne(frame["date"].shift()) | frame["ts"].diff().ne(
        pd.Timedelta(minutes=1)
    )
    steps = frame.groupby(new_run.cumsum(), sort=False).cumcount()
    return new_run, steps


def _rv(returns: pd.Series, window: int) -> pd.Series:
    """Square root of the sum of the last `window` squared returns.

    A run's first return is missing, so a window that would reach across a
    session break is missing too. Summing directly keeps an exact zero.
    """
    squared = returns.to_numpy(dtype=float) ** 2
    rv = np.full(len(squared), np.nan)
    if len(rv) >= window:
        rv[window - 1:] = np.sqrt(sliding_window_view(squared, window).sum(axis=1))
    return pd.Series(rv, index=returns.index)


def _imbalance(bid: pd.Series, ask: pd.Series) -> pd.Series:
    """(bid - ask) / (bid + ask), between -1 and 1; missing with no activity."""
    total = bid + ask
    return (bid - ask) / total.where(total > 0)


# --------------------------------------------------------------------------
# 1. Quote and liquidity (PDF section 4.3)
# --------------------------------------------------------------------------
def _quote_one_asset(frame: pd.DataFrame) -> pd.DataFrame:
    new_run, steps = _runs(frame)
    bid = frame["bid_close_ffill"].where(frame["bid_close_ffill"] > 0)
    ask = frame["ask_close_ffill"].where(frame["ask_close_ffill"] > 0)
    # A missing or crossed quote (bid above ask) has no meaningful spread.
    usable = ask.ge(bid)
    mid = ((ask + bid) / 2).where(usable)
    spread = ((ask - bid) / mid).where(usable)
    log_mid = np.log(mid)
    mid_return = log_mid.diff().where(~new_run)
    has_quote = (frame["has_bid"].eq(1) & frame["has_ask"].eq(1)).astype(float)
    ticks = frame["bid_ticks"] + frame["ask_ticks"]

    features = {
        "x_q_spread": spread,
        "x_q_has_quote": has_quote.astype("int8"),
        "x_q_ticks": ticks,
    }
    for name in IMBALANCE:
        features[f"x_q_imb_{name}"] = _imbalance(frame[f"bid_{name}"], frame[f"ask_{name}"])

    for window in WINDOWS:
        suffix = f"{window}m"
        # A change over W minutes needs W+1 rows of the same run.
        apart = steps.ge(window)
        features[f"x_q_spread_chg_{suffix}"] = (spread - spread.shift(window)).where(apart)
        features[f"x_q_mid_return_{suffix}"] = (log_mid - log_mid.shift(window)).where(apart)
        if window not in ROLL_WINDOWS:
            continue

        # A statistic over W bars needs W rows of the same run.
        full = steps.ge(window - 1)
        mean = spread.rolling(window).mean().where(full)
        features[f"x_q_spread_mean_{suffix}"] = mean
        features[f"x_q_spread_std_{suffix}"] = spread.rolling(window).std(ddof=1).where(full)
        features[f"x_q_spread_rel_{suffix}"] = spread / mean.where(mean > 0) - 1
        features[f"x_q_mid_rv_{suffix}"] = _rv(mid_return, window)
        features[f"x_q_ticks_mean_{suffix}"] = ticks.rolling(window).mean().where(full)
        features[f"x_q_quote_share_{suffix}"] = has_quote.rolling(window).mean().where(full)
        for name in IMBALANCE:
            features[f"x_q_imb_{name}_{suffix}"] = _imbalance(
                frame[f"bid_{name}"].rolling(window).sum().where(full),
                frame[f"ask_{name}"].rolling(window).sum().where(full),
            )
    return pd.DataFrame(features)


def build_quote_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Spread, midpoint and bid-versus-ask features, one row per asset-minute."""
    frame = _sorted(frame)
    parts = [
        _quote_one_asset(asset.reset_index(drop=True))
        for _, asset in frame.groupby("asset", sort=True, observed=True)
    ]
    return pd.concat([frame[KEYS], pd.concat(parts, ignore_index=True)], axis=1)


# --------------------------------------------------------------------------
# 2. Calendar (PDF section 4.4)
# --------------------------------------------------------------------------
def _home_market_closed(frame: pd.DataFrame) -> np.ndarray:
    closed = np.zeros(len(frame), dtype="int8")
    for asset, (zone, close_minute) in HOME_MARKET_CLOSE.items():
        rows = frame["asset"].eq(asset).to_numpy()
        if not rows.any():
            continue
        local = frame.loc[rows, "ts"].dt.tz_localize("America/New_York").dt.tz_convert(zone)
        closed[rows] = (local.dt.hour * 60 + local.dt.minute).ge(close_minute)
    return closed


def build_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Time-of-day and day-of-week features. All are known before the bar opens."""
    frame = _sorted(frame)
    minute = frame["minute_idx"].to_numpy(dtype=float)
    features = {"x_cal_minute": frame["minute_idx"].astype("int16")}
    # Sine/cosine pairs give a linear model a smooth intraday curve.
    for k in range(1, TOD_HARMONICS + 1):
        phase = 2 * np.pi * k * minute / MINUTES_PER_SESSION
        features[f"x_cal_tod_sin{k}"] = np.sin(phase)
        features[f"x_cal_tod_cos{k}"] = np.cos(phase)
    features["x_cal_open_30m"] = (minute < EDGE_MINUTES).astype("int8")
    features["x_cal_close_30m"] = (minute >= MINUTES_PER_SESSION - EDGE_MINUTES).astype("int8")
    # Monday is the reference day.
    weekday = frame["date"].dt.dayofweek
    for number, name in enumerate(("tue", "wed", "thu", "fri"), start=1):
        features[f"x_cal_dow_{name}"] = weekday.eq(number).astype("int8")
    features["x_cal_home_closed"] = _home_market_closed(frame)
    return pd.concat([frame[KEYS], pd.DataFrame(features)], axis=1)


# --------------------------------------------------------------------------
# 3. Cross-asset (PDF section 4.4)
# --------------------------------------------------------------------------
def _trade_stats_one_asset(frame: pd.DataFrame) -> pd.DataFrame:
    """Trailing trade return and RV, defined exactly as Role B's x_log_return / x_rv."""
    new_run, _ = _runs(frame)
    price = frame["trade_close_ffill"].where(frame["trade_close_ffill"] > 0)
    log_price = np.log(price)
    returns = log_price.diff().where(~new_run)
    stats = {}
    for window in WINDOWS:
        rv = _rv(returns, window)
        stats[f"return_{window}m"] = (log_price - log_price.shift(window)).where(rv.notna())
        stats[f"rv_{window}m"] = rv
    return pd.DataFrame(stats)


def build_cross_asset_features(frame: pd.DataFrame, *, exclude=(),
                               min_assets: int = XS_MIN_ASSETS) -> pd.DataFrame:
    """Average return and RV of the OTHER assets at the same minute.

    The row's own asset never enters its average. Assets without a value at
    that minute are skipped, and fewer than `min_assets` contributors gives a
    missing value. Assets named in `exclude` contribute to nobody's average
    (use it for a leave-one-asset-out run) but still receive features.
    """
    frame = _sorted(frame)
    stats = pd.concat(
        [_trade_stats_one_asset(asset.reset_index(drop=True))
         for _, asset in frame.groupby("asset", sort=True, observed=True)],
        ignore_index=True,
    )
    times = pd.Index(np.sort(frame["ts"].unique()))
    assets = pd.Index(np.sort(frame["asset"].unique()))
    row = times.get_indexer(frame["ts"])
    column = assets.get_indexer(frame["asset"])
    donor = ~assets.isin(list(exclude))

    def others(values: np.ndarray):
        wide = np.full((len(times), len(assets)), np.nan)
        wide[row, column] = values
        mean = np.full(wide.shape, np.nan)
        count = np.zeros(wide.shape, dtype=int)
        for j in range(len(assets)):
            keep = donor.copy()
            keep[j] = False
            peers = wide[:, keep]
            n = np.isfinite(peers).sum(axis=1)
            total = np.nansum(peers, axis=1)
            mean[:, j] = np.where(n >= min_assets, total / np.maximum(n, 1), np.nan)
            count[:, j] = n
        return mean[row, column], count[row, column]

    features = {}
    for window in WINDOWS:
        suffix = f"{window}m"
        features[f"x_xs_return_{suffix}"], n = others(stats[f"return_{suffix}"].to_numpy())
        features[f"x_xs_rv_{suffix}"], _ = others(stats[f"rv_{suffix}"].to_numpy())
        if window == min(WINDOWS):
            features["x_xs_n_assets"] = n.astype("int16")
    return pd.concat([frame[KEYS], pd.DataFrame(features)], axis=1)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def build_features(frame: pd.DataFrame, *, exclude=()) -> pd.DataFrame:
    """All Role C features: one row per input asset-minute, sorted by asset/time."""
    quote = build_quote_features(frame)
    calendar = build_calendar_features(frame)
    cross = build_cross_asset_features(frame, exclude=exclude)
    return pd.concat([quote, calendar.drop(columns=KEYS), cross.drop(columns=KEYS)], axis=1)


def write_features(input_path: Path, output_path: Path) -> pd.DataFrame:
    features = build_features(pd.read_parquet(input_path, columns=INPUT_COLUMNS))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name first so a failed run never leaves a partial file.
    temporary = output_path.with_name(output_path.name + ".tmp")
    features.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(output_path)
    return features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/clean/all_assets.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/features/quote_features.parquet")
    args = parser.parse_args()
    written = write_features(args.input, args.output)
    counts = {family: len(family_columns(written.columns, family)) for family in FAMILIES}
    print(f"Wrote {args.output}: {len(written):,} rows, {counts}")

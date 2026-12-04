"""Build Role B's trade predictors and future realized-volatility targets.

Run from the repository root with `python src/trade_features.py`. The timestamp
identifies the start of the completed bar; its close is known one minute later.
"""

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

if __package__:
    from .config import EPSILON, HORIZONS, TOD_LOOKBACK, TOD_MIN_HISTORY, WINDOWS
else:
    from config import EPSILON, HORIZONS, TOD_LOOKBACK, TOD_MIN_HISTORY, WINDOWS


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["asset", "ts", "date", "minute_idx"]
ACTIVITY = ("volume", "value", "ticks")
INPUT_COLUMNS = [
    *KEYS, "minutes_to_close", "has_trade", "trade_close_ffill",
    "trade_high", "trade_low", *(f"trade_{name}" for name in ACTIVITY),
]


def _past_rv(squared_returns: np.ndarray, window: int) -> pd.Series:
    """Sum each window directly so an unchanged price yields exactly zero."""
    rv = np.full(len(squared_returns), np.nan)
    if len(rv) >= window:
        windows = sliding_window_view(squared_returns, window)
        rv[window - 1:] = np.sqrt(windows.sum(axis=1))
    return pd.Series(rv)


def _tod_volume_z(frame: pd.DataFrame) -> np.ndarray:
    """Compare each minute with the same minute from previous asset sessions."""
    volume = frame.pivot(index="date", columns="minute_idx", values="trade_volume")
    prior = volume.shift(1).rolling(TOD_LOOKBACK, min_periods=TOD_MIN_HISTORY)
    std = prior.std(ddof=1)
    # An exactly constant history has undefined z-score even if a rolling
    # variance implementation retains a small positive numerical residual.
    varying = prior.max().gt(prior.min())
    zscore = (volume - prior.mean()) / std.where(varying & std.gt(0))
    rows = volume.index.get_indexer(frame["date"])
    columns = volume.columns.get_indexer(frame["minute_idx"])
    return zscore.to_numpy()[rows, columns]


def _one_asset(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("ts").reset_index(drop=True)
    # Also break windows on a missing grid minute if given a subset of A's grid.
    new_run = frame["date"].ne(frame["date"].shift()) | frame["ts"].diff().ne(
        pd.Timedelta(minutes=1)
    )
    run = new_run.cumsum()
    steps = frame.groupby(run, sort=False).cumcount()
    price = frame["trade_close_ffill"].where(frame["trade_close_ffill"] > 0)
    log_price = np.log(price)
    returns = log_price.diff().where(~new_run)
    squared_returns = returns.to_numpy() ** 2
    observed = frame["has_trade"].eq(1)
    # A grid minute without a trade represents a flat previous-tick price bar.
    high = frame["trade_high"].where(observed, price)
    low = frame["trade_low"].where(observed, price)
    features = {"x_has_trade": frame["has_trade"]}
    for name in ACTIVITY:
        features[f"x_{name}"] = frame[f"trade_{name}"]

    past_rv = {}
    for window in sorted(set(WINDOWS) | set(HORIZONS)):
        suffix = f"{window}m"
        past_rv[window] = _past_rv(squared_returns, window)
        if window not in WINDOWS:
            continue

        # W returns require W+1 closes. W bars of OHLC or activity require W rows.
        valid_bars = steps.ge(window - 1)
        features[f"x_log_return_{suffix}"] = (
            log_price - log_price.shift(window)
        ).where(past_rv[window].notna())
        features[f"x_rv_{suffix}"] = past_rv[window]
        recent_high = high.rolling(window).max().where(valid_bars)
        recent_low = low.rolling(window).min().where(valid_bars)
        features[f"x_range_{suffix}"] = (recent_high - recent_low) / price
        features[f"x_below_high_{suffix}"] = (recent_high - price) / price
        features[f"x_above_low_{suffix}"] = (price - recent_low) / price

        if window > 1:
            for name in ACTIVITY:
                total = frame[f"trade_{name}"].rolling(window).sum().where(valid_bars)
                features[f"x_{name}_sum_{suffix}"] = total
                features[f"x_{name}_mean_{suffix}"] = total / window
            prior_volume = features[f"x_volume_mean_{suffix}"].shift(1).where(
                steps.ge(window)
            )
            features[f"x_volume_accel_{suffix}"] = (
                frame["trade_volume"] / prior_volume.where(prior_volume > 0) - 1
            )
            features[f"x_trade_share_{suffix}"] = observed.rolling(window).mean().where(
                valid_bars
            )

    for short, long in combinations(sorted(HORIZONS), 2):
        features[f"x_rv_ratio_{short}m_{long}m"] = (
            past_rv[short] / past_rv[long].where(past_rv[long] > 0)
        )
    features["x_volume_tod_z"] = _tod_volume_z(frame)

    labels = {}
    for horizon in HORIZONS:
        # RV ending at t+H uses returns t+1,...,t+H exactly.
        valid = run.eq(run.shift(-horizon)) & frame["minutes_to_close"].ge(horizon)
        future_rv = past_rv[horizon].shift(-horizon).where(valid)
        labels[f"rv_fwd_{horizon}m"] = future_rv
        labels[f"y_log_rv_{horizon}m"] = np.log(future_rv + EPSILON)

    return pd.concat([frame[KEYS], pd.DataFrame(features), pd.DataFrame(labels)], axis=1)


def _asset_frames(frame: pd.DataFrame):
    if frame.empty:
        raise ValueError("The cleaned frame contains no rows.")
    if frame[KEYS].isna().any().any() or frame.duplicated(["asset", "ts"]).any():
        raise ValueError("Expected nonmissing keys and a unique row per (asset, ts).")
    for _, asset in frame.groupby("asset", sort=True, observed=True):
        yield _one_asset(asset)


def build_trade_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build one row per input asset-minute and return rows sorted by asset/time."""
    return pd.concat(_asset_frames(frame), ignore_index=True)


def write_trade_features(input_path: Path, output_path: Path) -> None:
    """Write one row group per stock and publish only the completed file."""
    frame = pd.read_parquet(input_path, columns=INPUT_COLUMNS)
    tables = (
        pa.Table.from_pandas(asset, preserve_index=False) for asset in _asset_frames(frame)
    )
    first = next(tables)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        with pq.ParquetWriter(temp_path, first.schema, compression="zstd") as writer:
            writer.write_table(first)
            for table in tables:
                writer.write_table(table)
        temp_path.replace(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/clean/all_assets.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/features/trade_features.parquet")
    args = parser.parse_args()
    write_trade_features(args.input, args.output)
    print(f"Wrote {args.output}")

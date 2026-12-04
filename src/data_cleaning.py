"""Parse, clean and merge the raw trade / bid / ask files (role A).

Raw layout (one CSV per asset, Bloomberg export):
    row 1  : BarTp, Trade, ..., BarTp, Bid, ..., BarTp, Ask, ...
    row 3  : "<TICKER> US Equity"
    row 4  : Dates, Open, Close, High, Low, Value, Volume, Number Ticks  (x3 blocks)
    row 5+ : data. Trade = cols 0-7, Bid = cols 9-16, Ask = cols 18-25.
The three blocks have different lengths and are NOT aligned by row, so each
block is parsed on its own and merged on timestamp.

Output: one row per (asset, regular-trading-hours minute) on a full
390-minute grid per trading day.
    * raw OHLC columns stay NaN where the block had no bar that minute;
    * value / volume / ticks are 0 where there was no bar (true zero activity);
    * has_trade / has_bid / has_ask flag which minutes were actually observed;
    * *_ffill columns carry the last observed close forward WITHIN the day
      (previous-tick sampling, never across the overnight gap);
    * minutes_to_close tells how many later minutes exist in the same session,
      so a forward-H target is valid only when minutes_to_close >= H.

Timestamps in the raw files are already US/Eastern local time (quotes start at
03:59 and trades at 09:30 on both sides of the 2021-03-14 U.S. DST switch),
so no conversion is done.

Usage (from the repo root):
    python src/data_cleaning.py                 # all assets
    python src/data_cleaning.py --assets TSLA   # just TSLA
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
TABLE_DIR = ROOT / "outputs" / "tables"

RTH_OPEN_MIN = 9 * 60 + 30   # 09:30, first bar of the session
RTH_CLOSE_MIN = 16 * 60      # 16:00, exclusive -> last bar is 15:59
MINUTES_PER_DAY = RTH_CLOSE_MIN - RTH_OPEN_MIN  # 390

BLOCKS = {"trade": 0, "bid": 9, "ask": 18}  # first column of each block
FIELDS = ["open", "close", "high", "low", "value", "volume", "ticks"]
ACTIVITY_FIELDS = ["value", "volume", "ticks"]
HEADER_ROWS = 4  # rows before the first data row


def list_assets(raw_dir: Path = RAW_DIR) -> list[str]:
    return sorted(p.stem for p in raw_dir.glob("*.csv"))


# --------------------------------------------------------------------------
# 1. Parse
# --------------------------------------------------------------------------
def parse_block(raw: pd.DataFrame, first_col: int) -> tuple[pd.DataFrame, dict]:
    """Extract one block, parse timestamps, floor to the minute, drop dups."""
    block = raw.iloc[:, first_col:first_col + 8].copy()
    block.columns = ["ts"] + FIELDS
    block = block.dropna(subset=["ts"])
    n_raw = len(block)

    # Excel mangled a few timestamps into "#NAME?" (first row of some files).
    bad_ts = block["ts"].str.strip().eq("#NAME?")
    block = block[~bad_ts]

    # Files mix "1/4/21 9:30" and "2021-01-04 09:30:00"; some quote bars
    # (the whole first day in nine files, plus a few out-of-hours bars)
    # carry ":01" seconds -> floor everything to the minute.
    block["ts"] = pd.to_datetime(block["ts"], format="mixed").dt.floor("min")
    for col in FIELDS:
        block[col] = pd.to_numeric(block[col], errors="coerce")

    block = block.sort_values("ts", kind="stable")
    dup = block["ts"].duplicated(keep="first")
    block = block[~dup]

    stats = {"raw_rows": n_raw, "bad_ts": int(bad_ts.sum()), "dup_ts": int(dup.sum())}
    return block.reset_index(drop=True), stats


def read_raw(asset: str, raw_dir: Path = RAW_DIR) -> tuple[dict[str, pd.DataFrame], dict]:
    path = raw_dir / f"{asset}.csv"
    raw = pd.read_csv(path, header=None, skiprows=HEADER_ROWS, dtype=str,
                      encoding="utf-8-sig")
    blocks, stats = {}, {}
    for name, col in BLOCKS.items():
        blocks[name], s = parse_block(raw, col)
        stats.update({f"{name}_{k}": v for k, v in s.items()})
    return blocks, stats


# --------------------------------------------------------------------------
# 2. Regular trading hours + grid
# --------------------------------------------------------------------------
def minute_of_day(ts: pd.Series) -> pd.Series:
    return ts.dt.hour * 60 + ts.dt.minute


def filter_rth(block: pd.DataFrame) -> pd.DataFrame:
    m = minute_of_day(block["ts"])
    return block[(m >= RTH_OPEN_MIN) & (m < RTH_CLOSE_MIN)]


def build_grid(blocks: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Full 390-minute grid for every day with any RTH observation.

    The very first and last day are clipped to the observed range so we do
    not invent minutes before a listing (COIN starts 13:25 on 2021-04-14) or
    after the end of the download (NET's last bar is 15:45 on its last day).
    """
    all_ts = pd.concat([b["ts"] for b in blocks.values()])
    if all_ts.empty:
        return pd.DatetimeIndex([])
    days = pd.DatetimeIndex(sorted(all_ts.dt.normalize().unique()))
    offsets = pd.to_timedelta(np.arange(RTH_OPEN_MIN, RTH_CLOSE_MIN), unit="min")
    grid = (days.values[:, None] + offsets.values[None, :]).ravel()
    grid = pd.DatetimeIndex(grid)
    return grid[(grid >= all_ts.min()) & (grid <= all_ts.max())]


# --------------------------------------------------------------------------
# 3. Merge
# --------------------------------------------------------------------------
def merge_on_grid(asset: str, blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    grid = build_grid(blocks)
    df = pd.DataFrame({"ts": grid})

    for name, block in blocks.items():
        b = block.rename(columns={c: f"{name}_{c}" for c in FIELDS})
        b[f"has_{name}"] = 1
        df = df.merge(b, on="ts", how="left")
        df[f"has_{name}"] = df[f"has_{name}"].fillna(0).astype("int8")
        for c in ACTIVITY_FIELDS:
            df[f"{name}_{c}"] = df[f"{name}_{c}"].fillna(0.0)

    df.insert(0, "asset", asset)
    df["date"] = df["ts"].dt.normalize()
    mod = minute_of_day(df["ts"])
    df["minute_idx"] = (mod - RTH_OPEN_MIN).astype("int16")          # 0..389
    # Later minutes left in this session (uses the clipped grid, so the
    # truncated last day is handled too).
    df["minutes_to_close"] = (
        df.groupby("date")["minute_idx"].transform("max") - df["minute_idx"]
    ).astype("int16")

    # Previous-tick prices, within the day only.
    for name in BLOCKS:
        df[f"{name}_close_ffill"] = df.groupby("date")[f"{name}_close"].ffill()

    front = ["asset", "ts", "date", "minute_idx", "minutes_to_close",
             "has_trade", "has_bid", "has_ask"]
    return df[front + [c for c in df.columns if c not in front]]


# --------------------------------------------------------------------------
# 4. Diagnostics
# --------------------------------------------------------------------------
def ohlc_violations(df: pd.DataFrame, name: str) -> int:
    o, c, h, l = (df[f"{name}_{x}"] for x in ("open", "close", "high", "low"))
    bad = (l > h) | (o > h) | (o < l) | (c > h) | (c < l) | (l <= 0)
    return int(bad.sum())  # NaN comparisons are False -> missing bars ignored


def diagnose(asset: str, df: pd.DataFrame, parse_stats: dict,
             rth_stats: dict) -> dict:
    n_days = df["date"].nunique()
    both = (df["has_bid"] == 1) & (df["has_ask"] == 1)
    bid_c, ask_c = df.loc[both, "bid_close"], df.loc[both, "ask_close"]
    first_trade = df.loc[df["has_trade"] == 1].groupby("date")["minute_idx"].min()

    d = {
        "asset": asset,
        "first_ts": df["ts"].min(),
        "last_ts": df["ts"].max(),
        "n_days": n_days,
        "grid_rows": len(df),
        **parse_stats,
        **rth_stats,
    }
    for name in BLOCKS:
        d[f"{name}_missing_pct"] = round(100 * (1 - df[f"has_{name}"].mean()), 2)
        d[f"{name}_ohlc_violations"] = ohlc_violations(df, name)
    d.update({
        "quote_both_rows": int(both.sum()),
        "crossed_rows": int((bid_c > ask_c).sum()),
        "crossed_pct": round(100 * (bid_c > ask_c).mean(), 4) if both.any() else np.nan,
        "locked_pct": round(100 * (bid_c == ask_c).mean(), 4) if both.any() else np.nan,
        "median_rel_spread_bps": round(
            1e4 * ((ask_c - bid_c) / ((ask_c + bid_c) / 2)).median(), 2),
        "days_no_trade_at_open": int((first_trade > 0).sum()),
        "trade_price_nan_after_ffill": int(df["trade_close_ffill"].isna().sum()),
    })
    return d


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def clean_asset(asset: str, raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict]:
    blocks, parse_stats = read_raw(asset, raw_dir)
    rth_stats = {}
    for name in list(blocks):
        before = len(blocks[name])
        blocks[name] = filter_rth(blocks[name])
        rth_stats[f"{name}_outside_rth"] = before - len(blocks[name])
    df = merge_on_grid(asset, blocks)
    return df, diagnose(asset, df, parse_stats, rth_stats)


def missing_by_minute(df: pd.DataFrame) -> pd.DataFrame:
    """Share of days each minute-of-day lacks a trade/bid/ask bar."""
    out = 1 - df.groupby("minute_idx")[["has_trade", "has_bid", "has_ask"]].mean()
    out.columns = ["trade_missing", "bid_missing", "ask_missing"]
    out.insert(0, "asset", df["asset"].iat[0])
    return out.reset_index()


def main(assets: list[str] | None = None, combine: bool = True) -> None:
    assets = assets or list_assets()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    frames, diags, miss = [], [], []
    for asset in assets:
        df, diag = clean_asset(asset)
        df.to_parquet(CLEAN_DIR / f"{asset}.parquet", index=False)
        frames.append(df)
        diags.append(diag)
        miss.append(missing_by_minute(df))
        print(f"{asset:5s} rows={len(df):6d} days={diag['n_days']:3d} "
              f"trade_missing={diag['trade_missing_pct']:5.1f}% "
              f"crossed={diag['crossed_pct']}%")

    suffix = "" if combine and len(assets) == len(list_assets()) else "_" + "_".join(assets)
    pd.DataFrame(diags).to_csv(TABLE_DIR / f"cleaning_diagnostics{suffix}.csv", index=False)
    pd.concat(miss).to_csv(TABLE_DIR / f"missing_by_minute{suffix}.csv", index=False)
    if combine and len(frames) > 1:
        pd.concat(frames, ignore_index=True).to_parquet(
            CLEAN_DIR / "all_assets.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--assets", nargs="*", help="tickers to clean (default: all)")
    ap.add_argument("--no-combine", action="store_true",
                    help="skip writing data/clean/all_assets.parquet")
    args = ap.parse_args()
    main(args.assets, combine=not args.no_combine)

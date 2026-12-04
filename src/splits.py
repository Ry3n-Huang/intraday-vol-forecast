"""Chronological validation folds for all models (Role C, PDF section 6).

Models import `iter_folds`, `fold_masks` or `loao_masks`. Run
`python src/splits.py` from the repository root to write the coverage tables.

Each fold trains on everything from the start of the sample up to a month
boundary and evaluates on the following calendar month:

    fold   training period        evaluation period
    1      January - February     March
    2      January - March        April
    3      January - April        May
    4      January - May          June
    test   January - June         July      (locked until all choices are final)

Rows after July (six stocks have data to 13 August) belong to no fold.
"""

import argparse
from pathlib import Path

import pandas as pd

if __package__:
    from .config import HORIZONS
else:
    from config import HORIZONS


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_START = "2021-01-01"
# fold -> (first evaluation day, first day after the evaluation period)
FOLDS = {
    "1": ("2021-03-01", "2021-04-01"),
    "2": ("2021-04-01", "2021-05-01"),
    "3": ("2021-05-01", "2021-06-01"),
    "4": ("2021-06-01", "2021-07-01"),
    "test": ("2021-07-01", "2021-08-01"),
}
TEST_FOLD = "test"
VALIDATION_FOLDS = tuple(fold for fold in FOLDS if fold != TEST_FOLD)
# A stock is scored in a fold only if it has at least this many training days
# there, so per-asset and pooled models are compared on the same rows.
MIN_TRAIN_DAYS = 10
INPUT_COLUMNS = ["asset", "ts", "date", *(f"rv_fwd_{h}m" for h in HORIZONS)]


def fold_masks(panel: pd.DataFrame, horizon: int, fold, *,
               min_train_days: int = MIN_TRAIN_DAYS, unlock_test: bool = False):
    """Return boolean (train, evaluate) masks aligned with `panel` for one fold.

    `panel` needs `asset`, `ts`, `date` and `rv_fwd_{horizon}m` (Role B's file).
    Rows without a label for this horizon are in neither mask. A training row
    is kept only if its whole forward window ends before the evaluation
    period starts, which gives the gap of at least H minutes.
    """
    fold = str(fold)
    if fold not in FOLDS:
        raise ValueError(f"Expected a fold in {tuple(FOLDS)}, got {fold!r}")
    if horizon not in HORIZONS:
        raise ValueError(f"Expected a horizon in {HORIZONS}, got {horizon}")
    if fold == TEST_FOLD and not unlock_test:
        raise PermissionError(
            "The July test fold is locked. Pass unlock_test=True only for the "
            "single final run, after every modeling choice is fixed."
        )

    start, end = (pd.Timestamp(day) for day in FOLDS[fold])
    labelled = panel[f"rv_fwd_{horizon}m"].notna()
    date = panel["date"]
    # The label of origin t uses bars t+1 ... t+H; the last one closes H+1
    # minutes after t.
    label_end = panel["ts"] + pd.Timedelta(minutes=horizon + 1)
    train = labelled & date.ge(SAMPLE_START) & date.lt(start) & label_end.le(start)

    train_days = panel.loc[train].groupby("asset", observed=True)["date"].nunique()
    known = panel["asset"].map(train_days).fillna(0).ge(min_train_days)
    evaluate = labelled & date.ge(start) & date.lt(end) & known
    return train.rename("train"), evaluate.rename("evaluate")


def iter_folds(panel: pd.DataFrame, horizon: int, *, include_test: bool = False,
               min_train_days: int = MIN_TRAIN_DAYS):
    """Yield (fold, train, evaluate) for folds 1-4, plus the test fold on request."""
    folds = VALIDATION_FOLDS + ((TEST_FOLD,) if include_test else ())
    for fold in folds:
        train, evaluate = fold_masks(panel, horizon, fold, min_train_days=min_train_days,
                                     unlock_test=include_test)
        yield fold, train, evaluate


def loao_masks(panel: pd.DataFrame, horizon: int, held_out: str, fold="4", *,
               unlock_test: bool = False):
    """Leave-one-asset-out: train on the other stocks, evaluate on `held_out`.

    The time split of `fold` still applies, so the held-out stock is scored
    on a later period than any training row. Otherwise a market-wide move
    would appear on both sides at the same minute.
    """
    own = panel["asset"].eq(held_out)
    if not own.any():
        raise ValueError(f"Asset {held_out!r} is not in the panel")
    # The held-out stock is unseen on purpose, so it needs no training history.
    train, evaluate = fold_masks(panel, horizon, fold, min_train_days=0,
                                 unlock_test=unlock_test)
    return (train & ~own).rename("train"), (evaluate & own).rename("evaluate")


# --------------------------------------------------------------------------
# Coverage tables for the report
# --------------------------------------------------------------------------
def _days_and_rows(panel: pd.DataFrame, mask: pd.Series, prefix: str) -> pd.DataFrame:
    grouped = panel.loc[mask].groupby("asset", observed=True)
    return pd.DataFrame({
        f"{prefix}_days": grouped["date"].nunique(),
        f"{prefix}_rows": grouped.size(),
    })


def fold_coverage(panel: pd.DataFrame, horizons=HORIZONS,
                  min_train_days: int = MIN_TRAIN_DAYS) -> pd.DataFrame:
    """Training and evaluation days and rows per fold, horizon and asset."""
    assets = sorted(panel["asset"].unique())
    tables = []
    for horizon in horizons:
        scored = iter_folds(panel, horizon, include_test=True, min_train_days=min_train_days)
        offered = iter_folds(panel, horizon, include_test=True, min_train_days=0)
        for (fold, train, evaluate), (_, _, available) in zip(scored, offered):
            table = pd.concat([
                _days_and_rows(panel, train, "train"),
                _days_and_rows(panel, evaluate, "eval"),
                # Rows the stock has in the period before the history rule.
                _days_and_rows(panel, available, "available")["available_rows"],
            ], axis=1).reindex(assets).fillna(0).astype(int)
            table.insert(0, "horizon_min", horizon)
            table.insert(0, "fold", fold)
            tables.append(table.rename_axis("asset").reset_index())
    return pd.concat(tables, ignore_index=True)


def fold_summary(panel: pd.DataFrame, horizons=HORIZONS,
                 min_train_days: int = MIN_TRAIN_DAYS) -> pd.DataFrame:
    """One row per fold and horizon: periods, sizes and the train-evaluation gap."""
    rows = []
    for horizon in horizons:
        folds = iter_folds(panel, horizon, include_test=True, min_train_days=min_train_days)
        for fold, train, evaluate in folds:
            first, last = panel.loc[train, "ts"], panel.loc[evaluate, "ts"]
            label_end = first.max() + pd.Timedelta(minutes=horizon + 1)
            rows.append({
                "fold": fold,
                "horizon_min": horizon,
                "train_first_day": first.min().date(),
                "train_last_day": first.max().date(),
                "eval_first_day": last.min().date(),
                "eval_last_day": last.max().date(),
                "train_rows": int(train.sum()),
                "eval_rows": int(evaluate.sum()),
                "train_assets": panel.loc[train, "asset"].nunique(),
                "eval_assets": panel.loc[evaluate, "asset"].nunique(),
                # Time between the end of the last training label and the
                # first evaluation bar.
                "gap_minutes": int((last.min() - label_end) / pd.Timedelta(minutes=1)),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, default=ROOT / "data/features/trade_features.parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/tables")
    args = parser.parse_args()

    data = pd.read_parquet(args.input, columns=INPUT_COLUMNS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = fold_summary(data)
    summary.to_csv(args.output_dir / "fold_summary.csv", index=False)
    fold_coverage(data).to_csv(args.output_dir / "fold_coverage.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Wrote fold_summary.csv and fold_coverage.csv to {args.output_dir}")

"""Ordering, gap and locking checks for the Role C validation folds."""
import unittest

import numpy as np
import pandas as pd

from src.splits import (
    FOLDS, VALIDATION_FOLDS, fold_coverage, fold_masks, fold_summary, iter_folds, loao_masks,
)

HORIZONS = (5, 15, 30)


def panel(assets=("A", "B"), start="2021-01-04", end="2021-08-13", minutes=40):
    """A few bars per business day; the last H bars of a day have no H-minute label."""
    days = pd.bdate_range(start, end)
    minute = np.arange(minutes)
    frames = []
    for asset in assets:
        frame = pd.DataFrame({
            "asset": asset,
            "date": np.repeat(days, minutes),
            "minute_idx": np.tile(minute, len(days)),
        })
        frame["ts"] = frame["date"] + pd.to_timedelta(570 + frame["minute_idx"], unit="min")
        for h in HORIZONS:
            frame[f"rv_fwd_{h}m"] = np.where(frame["minute_idx"] <= minutes - 1 - h, 0.001, np.nan)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class FoldTests(unittest.TestCase):
    def test_training_precedes_evaluation_and_expands(self):
        data = panel()
        previous = None
        for fold, train, evaluate in iter_folds(data, 15):
            with self.subTest(fold=fold):
                start, end = (pd.Timestamp(day) for day in FOLDS[fold])
                self.assertFalse((train & evaluate).any())
                self.assertLess(data.loc[train, "ts"].max(), data.loc[evaluate, "ts"].min())
                self.assertTrue(data.loc[evaluate, "date"].between(start, end, inclusive="left").all())
                self.assertEqual(data.loc[train, "date"].max(), data.loc[data["date"] < start, "date"].max())
                if previous is not None:
                    self.assertTrue(train[previous].all())   # earlier training rows stay
                    self.assertGreater(train.sum(), previous.sum())
                previous = train

    def test_rows_without_a_label_are_in_neither_set(self):
        data = panel()
        for h in HORIZONS:
            with self.subTest(horizon=h):
                train, evaluate = fold_masks(data, h, "2")
                unlabelled = data[f"rv_fwd_{h}m"].isna()
                self.assertFalse((train | evaluate)[unlabelled].any())
                # A longer horizon loses more rows at the end of each day.
                self.assertEqual(int(train.sum()), 2 * (40 - h) * data.loc[
                    data["date"] < "2021-04-01", "date"].nunique())

    def test_training_label_must_end_before_evaluation_starts(self):
        # Two artificial late-night bars on the last training day of fold 1.
        data = panel(assets=("A",))
        boundary = pd.Timestamp(FOLDS["1"][0])
        late = pd.DataFrame({
            "asset": "A", "date": pd.Timestamp("2021-02-28"),
            "ts": [boundary - pd.Timedelta(minutes=6), boundary - pd.Timedelta(minutes=5)],
            "minute_idx": 0, "rv_fwd_5m": 0.001, "rv_fwd_15m": 0.001, "rv_fwd_30m": 0.001,
        })
        data = pd.concat([data, late], ignore_index=True)
        train, _ = fold_masks(data, 5, "1")

        # Origin t needs the bar that closes at t + 6 minutes.
        self.assertTrue(train.iloc[-2])    # ends exactly at the boundary
        self.assertFalse(train.iloc[-1])   # would end one minute into evaluation
        self.assertFalse(fold_masks(data, 15, "1")[0].iloc[-2:].any())

    def test_summary_reports_a_gap_longer_than_every_horizon(self):
        summary = fold_summary(panel())
        self.assertEqual(len(summary), len(FOLDS) * len(HORIZONS))
        self.assertTrue((summary["gap_minutes"] >= summary["horizon_min"]).all())

    def test_stock_without_training_history_is_not_scored(self):
        # C lists on 14 April, like COIN: no training days in folds 1 and 2.
        data = pd.concat([panel(), panel(assets=("C",), start="2021-04-14")], ignore_index=True)
        new = data["asset"].eq("C")

        self.assertFalse(fold_masks(data, 15, "2")[1][new].any())
        self.assertTrue(fold_masks(data, 15, "2", min_train_days=0)[1][new].any())
        train, evaluate = fold_masks(data, 15, "3")   # 13 April training days
        self.assertTrue(train[new].any() and evaluate[new].any())
        self.assertFalse(fold_masks(data, 15, "3", min_train_days=20)[1][new].any())

        coverage = fold_coverage(data, horizons=(15,)).set_index(["fold", "asset"])
        self.assertEqual(coverage.at[("2", "C"), "eval_rows"], 0)
        self.assertGreater(coverage.at[("2", "C"), "available_rows"], 0)
        self.assertEqual(coverage.at[("3", "C"), "train_days"], 13)

    def test_test_fold_is_locked_and_august_is_unused(self):
        data = panel()
        self.assertEqual([fold for fold, _, _ in iter_folds(data, 15)], list(VALIDATION_FOLDS))
        with self.assertRaises(PermissionError):
            fold_masks(data, 15, "test")
        with self.assertRaises(PermissionError):
            loao_masks(data, 15, "A", fold="test")

        train, evaluate = fold_masks(data, 15, "test", unlock_test=True)
        self.assertEqual(data.loc[evaluate, "date"].dt.month.unique().tolist(), [7])
        self.assertEqual(data.loc[train, "date"].dt.month.max(), 6)
        used = pd.Series(False, index=data.index)
        for _, train, evaluate in iter_folds(data, 15, include_test=True):
            used |= train | evaluate
        self.assertFalse(used[data["date"] >= "2021-08-01"].any())

    def test_bad_arguments_are_rejected(self):
        data = panel()
        with self.assertRaises(ValueError):
            fold_masks(data, 15, "5")
        with self.assertRaises(ValueError):
            fold_masks(data, 10, "1")
        with self.assertRaises(ValueError):
            loao_masks(data, 15, "ZZZ")
        self.assertTrue(fold_masks(data, 15, 1)[0].equals(fold_masks(data, 15, "1")[0]))


class LeaveOneAssetOutTests(unittest.TestCase):
    def test_held_out_stock_is_only_evaluated_and_only_later(self):
        data = panel(assets=("A", "B", "C"))
        train, evaluate = loao_masks(data, 15, "B", fold="3")

        self.assertEqual(sorted(data.loc[train, "asset"].unique()), ["A", "C"])
        self.assertEqual(data.loc[evaluate, "asset"].unique().tolist(), ["B"])
        self.assertLess(data.loc[train, "ts"].max(), data.loc[evaluate, "ts"].min())
        self.assertEqual(data.loc[evaluate, "date"].dt.month.unique().tolist(), [5])

    def test_newly_listed_stock_can_be_held_out(self):
        data = pd.concat([panel(), panel(assets=("C",), start="2021-04-14")], ignore_index=True)
        _, evaluate = loao_masks(data, 15, "C", fold="2")
        self.assertTrue(evaluate.any())   # unseen on purpose, so no history is required


if __name__ == "__main__":
    unittest.main()

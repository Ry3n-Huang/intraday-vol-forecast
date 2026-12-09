import unittest

import numpy as np
import pandas as pd

from src.high_volatility import high_vol_labels


class HighVolatilityTests(unittest.TestCase):
    def test_fold_cutoffs_missing_targets_and_unseen_assets(self):
        train = pd.DataFrame({
            "asset": ["A"] * 11 + ["B"] * 11,
            "rv_fwd_5m": list(range(11)) + list(range(100, 111)),
        })
        rows = pd.DataFrame({
            "asset": ["A", "B", "A", "C", "A"],
            "rv_fwd_5m": [10, 10, 9, 1000, np.nan],
        }, index=[2, 3, 7, 20, 40])
        expected = pd.Series([1, 0, 0, pd.NA, pd.NA], index=rows.index,
                             dtype="Int8", name="hv_true")
        pd.testing.assert_series_equal(high_vol_labels(train, rows, 5), expected)
        pooled = high_vol_labels(train, rows, 5, pooled=True)
        self.assertEqual(pooled.loc[20], 1)
        self.assertEqual(pooled.loc[2], 0)
        pd.testing.assert_series_equal(
            high_vol_labels(train, rows.iloc[:1], 5), expected.iloc[:1])

    def test_no_training_labels_yields_unknown(self):
        frame = pd.DataFrame({"asset": ["A"], "rv_fwd_5m": [1.0]})
        self.assertTrue(high_vol_labels(frame.iloc[:0], frame, 5).isna().all())
        self.assertTrue(high_vol_labels(frame.iloc[:0], frame, 5, pooled=True).isna().all())

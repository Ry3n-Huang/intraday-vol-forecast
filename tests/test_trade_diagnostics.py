import unittest

import numpy as np
import pandas as pd

from src.config import EPSILON_BY_HORIZON, HORIZONS
from src.trade_diagnostics import baseline_epsilon_comparison, validate_log_targets


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.actual = np.array([0.0, 0.0, 0.005, 0.02, np.nan, 0.03])
        self.past = np.array([0.0, 0.01, 0.0, 0.016, 0.01, np.nan])
        self.panel = pd.DataFrame()
        for horizon in HORIZONS:
            self.panel[f"rv_fwd_{horizon}m"] = self.actual
            self.panel[f"y_log_rv_{horizon}m"] = np.log(self.actual + EPSILON_BY_HORIZON[horizon])
            self.panel[f"x_rv_{horizon}m"] = self.past

    def test_rejects_legacy_or_mismatched_missing_label(self):
        validate_log_targets(self.panel)
        for replacement in [np.log(self.actual[0] + 1e-8), np.nan]:
            changed = self.panel.copy()
            changed.loc[0, "y_log_rv_5m"] = replacement
            with self.assertRaisesRegex(ValueError, "Rebuild the feature panel"):
                validate_log_targets(changed)
        changed = self.panel.copy()
        changed.loc[4, "y_log_rv_5m"] = 0.0
        with self.assertRaisesRegex(ValueError, "Rebuild the feature panel"):
            validate_log_targets(changed)

    def test_matching_horizon_rows_and_zero_sse_shares(self):
        # A missing 15-minute lookback must leave the 5-minute comparison intact.
        self.panel.loc[3, "x_rv_15m"] = np.nan
        results = baseline_epsilon_comparison(self.panel).set_index("horizon_min")
        self.assertEqual(results.loc[15, "matched_origins"], 3)
        row = results.loc[5]
        self.assertEqual(row["matched_origins"], 4)
        self.assertEqual(row["zero_actual"], 2)
        self.assertEqual(row["zero_prediction"], 2)
        self.assertEqual(row["either_zero"], 3)
        self.assertEqual(row["both_zero"], 1)
        raw_error = self.actual[:4] - self.past[:4]
        self.assertAlmostEqual(row["raw_rv_rmse"], np.linalg.norm(raw_error) / 2)
        for version, epsilon in [("old", 1e-8), ("new", EPSILON_BY_HORIZON[5])]:
            differences = np.log(self.actual[:4] + epsilon) - np.log(self.past[:4] + epsilon)
            sse = differences ** 2
            self.assertAlmostEqual(row[f"{version}_log_rmse"], np.linalg.norm(differences) / 2)
            self.assertAlmostEqual(row[f"{version}_zero_actual_sse_share"], sse[:2].sum() / sse.sum())
            self.assertAlmostEqual(row[f"{version}_either_zero_sse_share"], sse[:3].sum() / sse.sum())

import unittest

import numpy as np
import pandas as pd

from src.config import EPSILON_BY_HORIZON, fit_rv_epsilons, log_rv, rv_from_log


class RVScaleTests(unittest.TestCase):
    def test_calibration_excludes_zeros_missing_and_dates_outside_initial_training(self):
        dates = pd.to_datetime(["2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06",
                                "2021-02-26", "2021-02-26", "2021-03-01", "2021-07-01"])
        panel = pd.DataFrame({"date": dates})
        for h in EPSILON_BY_HORIZON:
            panel[f"rv_fwd_{h}m"] = np.array([100, 0, np.nan, np.inf, 1, 3, 100, 100]) * h
        fitted = fit_rv_epsilons(panel)
        for h, eps in fitted.items():
            self.assertAlmostEqual(eps, 1.02 * h)
        with self.assertRaisesRegex(ValueError, "No positive"):
            fit_rv_epsilons(panel.iloc[:3])

    def test_additive_transform_and_inverse_on_each_scale(self):
        observations = np.array([0, 1e-6, .002, .1, np.nan])
        for offsets in (EPSILON_BY_HORIZON, {5: .002, 15: .003, 30: .004}):
            for h, eps in offsets.items():
                encoded = log_rv(observations, h, epsilons=offsets)
                np.testing.assert_allclose(encoded, np.log(observations + eps))
                np.testing.assert_allclose(rv_from_log(encoded, h, epsilons=offsets),
                                           observations, atol=1e-14)
                self.assertEqual(rv_from_log(np.log(eps) - .1, h, epsilons=offsets), 0.0)

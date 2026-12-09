"""Leakage, normalisation and output-format checks for the Role E XGBoost script."""
import unittest

import numpy as np
import pandas as pd

from src.xgb_models import (
    asset_normalize, add_asset_category, empty_predictions, inner_split, select_features,
    summarize,
)


def panel(assets=("A", "B"), days=20, minutes=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=days)
    frames = []
    for i, asset in enumerate(assets):
        frame = pd.DataFrame({
            "asset": asset,
            "date": np.repeat(dates, minutes),
            "minute_idx": np.tile(np.arange(minutes), days),
        })
        frame["ts"] = frame["date"] + pd.to_timedelta(570 + frame["minute_idx"], unit="min")
        frame["x_rv_5m"] = rng.lognormal(-6 + i, 0.3, len(frame)).astype("float32")
        frame["x_cal_minute"] = frame["minute_idx"].astype("float32")
        frame["x_q_spread"] = rng.uniform(0, 1e-3, len(frame)).astype("float32")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class InnerSplitTests(unittest.TestCase):
    def test_fit_rows_end_before_validation_with_gap(self):
        data = panel()
        for H in (5, 15, 30):
            fit, valid = inner_split(data, H)
            self.assertFalse((fit & valid).any())
            self.assertTrue(valid.any() and fit.any())
            last_label_end = data.loc[fit, "ts"].max() + pd.Timedelta(minutes=H + 1)
            self.assertLessEqual(last_label_end, data.loc[valid, "ts"].min())

    def test_validation_is_last_days(self):
        data = panel(days=20)
        fit, valid = inner_split(data, 5, frac=0.15)
        self.assertEqual(data.loc[valid, "date"].nunique(), 3)
        self.assertLess(data.loc[fit, "date"].max(), data.loc[valid, "date"].min())


class NormalizeTests(unittest.TestCase):
    def test_training_stats_per_asset_and_calendar_untouched(self):
        data = panel()
        feats = ["x_rv_5m", "x_cal_minute", "x_q_spread"]
        cut = data["date"] < data["date"].median()
        train, test = data[cut], data[~cut]
        tr_n, te_n = asset_normalize(train, test, feats)
        for asset in ("A", "B"):
            rows = tr_n[tr_n["asset"] == asset]
            self.assertAlmostEqual(rows["x_rv_5m"].mean(), 0.0, places=5)
            self.assertAlmostEqual(rows["x_rv_5m"].std(), 1.0, places=3)
        pd.testing.assert_series_equal(tr_n["x_cal_minute"], train["x_cal_minute"])
        # Test rows are standardised with the training statistics of their own asset.
        a_train = train.loc[train["asset"] == "A", "x_rv_5m"]
        expected = (test.loc[test["asset"] == "A", "x_rv_5m"] - a_train.mean()) / a_train.std()
        np.testing.assert_allclose(te_n.loc[te_n["asset"] == "A", "x_rv_5m"], expected, rtol=1e-4)
        self.assertEqual(len(te_n), len(test))

    def test_asset_category_has_fixed_levels(self):
        data = panel()
        tr, te, feats = add_asset_category(data, data, ["x_rv_5m"], ["A", "B", "C"])
        self.assertEqual(feats, ["x_rv_5m", "asset_id"])
        self.assertEqual(list(tr["asset_id"].cat.categories), ["A", "B", "C"])
        self.assertTrue(tr["asset_id"].notna().all())


class FeatureSetTests(unittest.TestCase):
    def test_no_quote_drops_only_quote_columns(self):
        feats = ["x_rv_5m", "x_q_spread", "x_cal_minute", "x_xs_rv_5m", "x_q_imb_ticks"]
        self.assertEqual(select_features(feats, "no_quote"), ["x_rv_5m", "x_cal_minute", "x_xs_rv_5m"])
        self.assertEqual(select_features(feats, "all"), feats)


class OutputTests(unittest.TestCase):
    def test_prediction_frame_matches_handoff_format(self):
        data = panel(days=2)
        hv = pd.array([1, 0, pd.NA] + [0] * (len(data) - 3), dtype="Int8")
        out = empty_predictions(data, 15, "1", "pooled", "all", data["x_rv_5m"], hv)
        self.assertEqual(list(out.columns), ["asset", "ts", "H", "model", "pipeline", "fold",
                                             "feature_set", "y_true", "y_pred", "hv_true", "hv_prob"])
        self.assertEqual(out["model"].iloc[0], "xgb")
        self.assertEqual(str(out["hv_true"].dtype), "Int8")
        self.assertTrue(out["y_pred"].isna().all())

    def test_summary_r2_relative_to_baseline(self):
        preds = pd.DataFrame({
            "H": 5, "pipeline": "pooled", "feature_set": "all",
            "y_true": [0.0, 1.0, 2.0, 3.0], "y_pred": [0.0, 1.0, 2.0, 3.0],
            "y_base": [1.0, 2.0, 3.0, 4.0], "hv_true": pd.array([0, 0, 1, 1], dtype="Int8"),
            "hv_prob": [0.1, 0.2, 0.8, 0.9],
        })
        row = summarize(preds, None).iloc[0]
        self.assertAlmostEqual(row["R2_vs_baseline"], 1.0)
        self.assertAlmostEqual(row["RMSE"], 0.0)
        self.assertAlmostEqual(row["PR_AUC"], 1.0)
        self.assertAlmostEqual(row["rank_corr"], 1.0)


if __name__ == "__main__":
    unittest.main()

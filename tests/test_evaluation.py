import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EPSILON_BY_HORIZON
from src.evaluation import (add_labels, attach_baseline, classifier_rows, classification_table,
                            evaluate, load_predictions, qlike, regime_labels,
                            regression_table, reliability_table, time_of_day)


def fake_predictions(seed=0, n_days=3, assets=("AAA", "BBB")):
    """D- and E-style files on a small grid: baseline, lasso, xgb (with hv_prob)."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.date_range("2021-07-01", periods=n_days, freq="B"):
        ts = day + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(np.arange(390), "min")
        for a in assets:
            y = rng.normal(-7, 0.5, len(ts))
            rows.append(pd.DataFrame({"asset": a, "ts": ts, "y_true": y}))
    truth = pd.concat(rows, ignore_index=True)
    lin, xgb = [], []
    for H in (5, 15, 30):
        t = truth.assign(H=H, fold="test")
        base = t["y_true"] + rng.normal(0, 0.6, len(t))
        first = (t["ts"] - t["ts"].dt.normalize()) < pd.Timedelta(hours=9, minutes=30 + H)
        base[first] = np.nan                      # no trailing window in the first H minutes
        lin.append(t.assign(model="baseline", pipeline="-", y_pred=base))
        lin.append(t.assign(model="lasso", pipeline="pooled_norm",
                            y_pred=t["y_true"] + rng.normal(0, 0.4, len(t))))
        hv = (t["y_true"] > np.quantile(t["y_true"], 0.9)).astype(int)
        prob = np.clip(0.1 + 0.6 * hv + rng.normal(0, 0.15, len(t)), 0, 1)
        xgb.append(t.assign(model="xgb", pipeline="pooled_norm", feature_set="all",
                            y_pred=t["y_true"] + rng.normal(0, 0.3, len(t)),
                            hv_true=hv, hv_prob=prob))
    return pd.concat(lin, ignore_index=True), pd.concat(xgb, ignore_index=True)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.lin, self.xgb = fake_predictions()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.lin.to_parquet(self.root / "preds_linear_final.parquet")
        for H, g in self.xgb.groupby("H"):
            g.to_parquet(self.root / f"xgb_pooled_norm_H{H}_final.parquet")
        # files that must NOT be picked up for the final run
        g.to_parquet(self.root / f"xgb_pooled_norm_H{H}.parquet")
        g.to_parquet(self.root / f"xgb_pooled_norm_H{H}_noquote_final.parquet")
        self.preds = load_predictions(True, self.root / "preds_linear_final.parquet", self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_loads_only_matching_files(self):
        self.assertEqual(len(self.preds), len(self.lin) + len(self.xgb))
        self.assertEqual(set(self.preds["pipeline"]), {"none", "pooled_norm"})

    def test_first_h_minutes_dropped_and_baseline_r2_zero(self):
        scored = attach_baseline(self.preds)
        minute = (scored["ts"].dt.hour * 60 + scored["ts"].dt.minute) - 570
        self.assertTrue((minute >= scored["H"]).all())
        t = regression_table(scored)
        base = t[t["model"] == "baseline"]
        np.testing.assert_allclose(base["R2_vs_baseline"], 0.0, atol=1e-12)
        n_days, n_assets = 3, 2
        for H in (5, 15, 30):
            self.assertTrue((t.loc[t["H"] == H, "n"] == n_days * n_assets * (390 - H)).all())
        # better forecasts have positive R^2 and are ordered by noise level
        r2 = t.set_index(["H", "model"])["R2_vs_baseline"]
        self.assertTrue((r2.xs("xgb", level="model") > r2.xs("lasso", level="model")).all())
        self.assertTrue((r2.xs("lasso", level="model") > 0).all())

    def test_qlike_zero_for_perfect_forecast_and_finite_at_zero_rv(self):
        H = np.array([5, 5])
        y = np.log(np.array([0.002, 0.0]) + EPSILON_BY_HORIZON[5])   # second row: zero RV
        np.testing.assert_allclose(qlike(y, y, H), 0.0, atol=1e-12)
        self.assertTrue(np.isfinite(qlike(y, y[::-1], H)).all())
        # under-prediction costs more than over-prediction of the same factor
        y0 = np.log(0.002 + EPSILON_BY_HORIZON[5])
        under = qlike(np.array([y0]), np.array([np.log(0.001 + EPSILON_BY_HORIZON[5])]), H[:1])
        over = qlike(np.array([y0]), np.array([np.log(0.004 + EPSILON_BY_HORIZON[5])]), H[:1])
        self.assertGreater(under[0], over[0])

    def test_time_of_day_bins(self):
        ts = pd.Series(pd.to_datetime(["2021-07-01 09:30", "2021-07-01 10:29",
                                       "2021-07-01 10:30", "2021-07-01 14:59",
                                       "2021-07-01 15:00", "2021-07-01 15:59"]))
        self.assertEqual(list(time_of_day(ts)),
                         ["open", "open", "midday", "midday", "close", "close"])

    def test_regime_terciles(self):
        scored = attach_baseline(self.preds)
        reg = regime_labels(scored)
        share = reg.groupby("H")["regime"].value_counts(normalize=True)
        np.testing.assert_allclose(share.to_numpy(), 1 / 3, atol=0.01)

    def test_classification_top10_and_brier(self):
        c = classifier_rows(add_labels(attach_baseline(self.preds)))
        t = classification_table(c)
        self.assertEqual(len(t), 3)
        flagged = c.groupby("H")["flag"].mean()
        np.testing.assert_allclose(flagged, 0.10, atol=1e-3)
        for _, r in t.iterrows():
            g = c[c["H"] == r["H"]]
            top = g.nlargest(int(round(0.1 * len(g))), "hv_prob")
            self.assertAlmostEqual(r["precision_top10"], top["hv_true"].mean())
            self.assertAlmostEqual(r["recall_top10"], top["hv_true"].sum() / g["hv_true"].sum())
            self.assertLess(r["brier"], r["brier_constant"])
            self.assertGreater(r["PR_AUC"], r["positive_share"])
        # breakdowns keep the overall threshold: flagged counts add up
        by_tod = classification_table(c, ["tod"])
        self.assertEqual(by_tod["n"].sum(), len(c))
        rel = reliability_table(c)
        self.assertEqual(rel.groupby("H")["n"].sum().tolist(), c.groupby("H").size().tolist())

    def test_evaluate_writes_tables_and_figures(self):
        out = self.root / "out"
        evaluate(self.preds, final=True, out_tables=out, out_figs=out)
        names = {p.name for p in out.iterdir()}
        for n in ("eval_test_overall.csv", "eval_test_by_asset.csv", "eval_test_by_tod.csv",
                  "eval_test_by_regime.csv", "eval_test_hv_overall.csv",
                  "eval_test_hv_reliability.csv", "fig_eval_test_reliability.png",
                  "fig_eval_test_r2_by_asset.png"):
            self.assertIn(n, names)


if __name__ == "__main__":
    unittest.main()

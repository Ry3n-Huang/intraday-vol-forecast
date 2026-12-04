"""Boundary and causality checks for the Role B panel on small, explicit sessions."""
import unittest

import numpy as np
import pandas as pd

from src.config import EPSILON_BY_HORIZON
from src.trade_features import build_trade_features


def session(asset, date, closes, *, volume=10, start_minute=0):
    """Build the trade columns as delivered on A's clipped one-minute grid."""
    raw = pd.Series(closes, dtype=float)
    minute = np.arange(start_minute, start_minute + len(raw))
    day = pd.Timestamp(date).normalize()
    # Missing trades have zero activity and raw OHLC missing. The carried
    # price starts over at the beginning of each session.
    volume = np.where(raw.notna(), volume, 0)
    return pd.DataFrame({
        "asset": asset, "date": day,
        "ts": day + pd.to_timedelta(570 + minute, unit="min"),
        "minute_idx": minute, "minutes_to_close": minute[-1] - minute,
        "has_trade": raw.notna().astype("int8"),
        "trade_close_ffill": raw.ffill(),
        "trade_open": raw, "trade_close": raw, "trade_high": raw, "trade_low": raw,
        "trade_volume": volume, "trade_ticks": raw.notna().astype(int),
        "trade_value": raw.fillna(0) * volume,
    })


class TradeFeatureTests(unittest.TestCase):
    def test_backward_and_forward_windows_use_disjoint_returns(self):
        # Different-sized alternating returns expose even a one-bar shift.
        steps = np.arange(1, 43) * (-1.0) ** np.arange(42) / 1000
        prices = 100 * np.exp(np.r_[0.0, np.cumsum(steps)])
        panel = build_trade_features(session("A", "2021-03-02", prices)).set_index("minute_idx")

        for width in (1, 5, 15, 30):
            with self.subTest(width=width):
                self.assertTrue(panel[f"x_rv_{width}m"].iloc[:width].isna().all())
                for t in (width, 36):
                    past = steps[t - width:t]
                    self.assertAlmostEqual(panel.at[t, f"x_log_return_{width}m"], past.sum())
                    self.assertAlmostEqual(panel.at[t, f"x_rv_{width}m"], np.linalg.norm(past))
        for h in (5, 15, 30):
            with self.subTest(h=h):
                for t in (0, 2, len(prices) - h - 1):
                    rv = np.linalg.norm(steps[t:t + h])
                    self.assertAlmostEqual(panel.at[t, f"rv_fwd_{h}m"], rv)
                    self.assertAlmostEqual(panel.at[t, f"y_log_rv_{h}m"],
                                           np.log(rv + EPSILON_BY_HORIZON[h]))
                self.assertTrue(panel[f"rv_fwd_{h}m"].iloc[-h:].isna().all())
                self.assertTrue(panel[f"y_log_rv_{h}m"].iloc[-h:].isna().all())

    def test_carried_zero_returns_and_missing_open_on_clipped_session(self):
        data = session("A", "2021-04-14", [np.nan, 100, np.nan, np.nan, 100, np.nan, 100, 110],
                       start_minute=235)
        out = build_trade_features(data).set_index("minute_idx")
        self.assertTrue(pd.isna(out.at[235, "rv_fwd_5m"]))
        self.assertTrue(pd.isna(out.at[236, "x_log_return_1m"]))
        self.assertEqual(out.at[237, "x_log_return_1m"], 0)
        self.assertEqual(out.at[237, "x_volume"], 0)
        self.assertEqual(out.at[237, "x_has_trade"], 0)
        self.assertEqual(out.at[236, "rv_fwd_5m"], 0)
        self.assertAlmostEqual(out.at[236, "y_log_rv_5m"], np.log(EPSILON_BY_HORIZON[5]))
        self.assertAlmostEqual(out.at[237, "rv_fwd_5m"], np.log(1.1))
        self.assertTrue(out.loc[238:, "rv_fwd_5m"].isna().all())

    def test_new_assets_and_days_reset_price_history(self):
        first = session("A", "2021-03-01", range(10, 21))
        second = session("A", "2021-03-02", range(100, 111))
        another = session("B", "2021-03-02", range(300, 311))
        combined = build_trade_features(pd.concat([first, second, another], ignore_index=True))
        self.assertEqual(len(combined), len(first) + len(second) + len(another))
        for (asset, day), group in combined.groupby(["asset", "date"]):
            with self.subTest(asset=asset, day=day):
                group = group.sort_values("minute_idx")
                self.assertTrue(pd.isna(group.iloc[0]["x_log_return_1m"]))
                self.assertTrue(group["x_rv_5m"].iloc[:5].isna().all())
                self.assertTrue(group["rv_fwd_5m"].iloc[-5:].isna().all())

    def test_activity_windows_and_price_range_use_only_the_last_five_bars(self):
        data = session("A", "2021-03-02", [100, 100, 102, np.nan, 99, 104],
                       volume=[80, 10, 20, 0, 30, 60])
        data.loc[0, "trade_high"] = 150  # Leaves the 5-bar window at minute 5.
        data.loc[1, "trade_low"] = 98
        data.loc[4, "trade_high"] = 105
        row = build_trade_features(data).set_index("minute_idx").loc[5]
        self.assertEqual(row["x_volume_sum_5m"], 120)
        self.assertEqual(row["x_volume_mean_5m"], 24)
        self.assertAlmostEqual(row["x_volume_accel_5m"], 60 / 28 - 1)
        self.assertAlmostEqual(row["x_trade_share_5m"], 4 / 5)
        self.assertAlmostEqual(row["x_range_5m"], (105 - 98) / 104)
        self.assertAlmostEqual(row["x_below_high_5m"], (105 - 104) / 104)
        self.assertAlmostEqual(row["x_above_low_5m"], (104 - 98) / 104)

    def test_missing_grid_row_breaks_both_directions(self):
        data = session("A", "2021-03-02", range(100, 120)).drop(index=8)
        panel = build_trade_features(data).set_index("minute_idx")
        self.assertTrue(panel.loc[3:7, "rv_fwd_5m"].isna().all())
        self.assertTrue(panel.loc[9:13, "x_rv_5m"].isna().all())
        self.assertTrue(np.isfinite(panel.at[2, "rv_fwd_5m"]))
        self.assertTrue(np.isfinite(panel.at[14, "x_rv_5m"]))

    def test_same_clock_volume_uses_prior_twenty_days_of_same_asset_only(self):
        days = pd.bdate_range("2021-02-01", periods=24)
        sessions = []
        for i, day in enumerate(days):
            # Constant volume at 09:31 has zero standard deviation, regardless
            # of how many observations were available at 09:30 or for ticker B.
            sessions.append(session("A", day, [100, 101], volume=[(i + 1) ** 2, 200]))
            sessions.append(session("B", day, [101, 100], volume=[500 + i, 900 - i]))
        panel = build_trade_features(pd.concat(sessions, ignore_index=True))
        selected = panel[panel["asset"].eq("A")].set_index(["date", "minute_idx"])
        for i, day in enumerate(days):
            with self.subTest(day=day):
                actual = selected.at[(day, 0), "x_volume_tod_z"]
                if i < 5:
                    self.assertTrue(pd.isna(actual))
                else:
                    previous = np.arange(max(1, i - 19), i + 1, dtype=float) ** 2
                    expected = ((i + 1) ** 2 - previous.mean()) / previous.std(ddof=1)
                    self.assertAlmostEqual(actual, expected)
                self.assertTrue(pd.isna(selected.at[(day, 1), "x_volume_tod_z"]))

    def test_all_features_are_unchanged_by_future_prices_and_activity(self):
        rng = np.random.default_rng(5087)
        sessions = []
        for i, day in enumerate(pd.bdate_range("2021-02-01", periods=8)):
            prices = 110 * np.exp(np.cumsum(rng.normal(0, 0.002, 90)))
            volume = np.arange(90) + (i + 1) ** 2
            sessions.append(session("A", day, prices, volume=volume))
        data = pd.concat(sessions, ignore_index=True)
        cutoff = sessions[-2].ts.iloc[65]
        changed = data.copy()
        future = changed.ts.gt(cutoff)
        price_cols = ["trade_open", "trade_close", "trade_high", "trade_low", "trade_close_ffill"]
        changed.loc[future, price_cols] *= 3
        changed.loc[future, "trade_volume"] *= 5
        changed.loc[future, "trade_ticks"] *= 7
        changed.loc[future, "trade_value"] *= 15
        original = build_trade_features(data).set_index("ts").sort_index()
        altered = build_trade_features(changed).set_index("ts").sort_index()
        features = original.filter(regex="^x_").columns
        self.assertGreater(len(features), 0)
        pd.testing.assert_frame_equal(original.loc[:cutoff, features], altered.loc[:cutoff, features])
        self.assertGreater(altered.at[cutoff, "rv_fwd_5m"], original.at[cutoff, "rv_fwd_5m"])


if __name__ == "__main__":
    unittest.main()

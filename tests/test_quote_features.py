"""Value, boundary and causality checks for the Role C features on small sessions."""
import unittest

import numpy as np
import pandas as pd

from src.quote_features import (
    FAMILIES, build_calendar_features, build_cross_asset_features,
    build_features, build_quote_features, family_columns,
)


def session(asset, date, bids, asks, *, trades=None, bid_volume=10, ask_volume=10,
            bid_ticks=1, ask_ticks=1, start_minute=0):
    """Build the columns Role C reads, as delivered on A's one-minute grid."""
    bids, asks = pd.Series(bids, dtype=float), pd.Series(asks, dtype=float)
    trades = (bids + asks) / 2 if trades is None else pd.Series(trades, dtype=float)
    minute = np.arange(start_minute, start_minute + len(bids))
    day = pd.Timestamp(date).normalize()
    return pd.DataFrame({
        "asset": asset, "date": day,
        "ts": day + pd.to_timedelta(570 + minute, unit="min"),
        "minute_idx": minute,
        "has_bid": bids.notna().astype("int8"), "has_ask": asks.notna().astype("int8"),
        "bid_close_ffill": bids.ffill(), "ask_close_ffill": asks.ffill(),
        "trade_close_ffill": trades.ffill(),
        "bid_volume": bid_volume, "ask_volume": ask_volume,
        "bid_ticks": bid_ticks, "ask_ticks": ask_ticks,
    })


def wavy(n, level=100.0, seed=0):
    """A bid/ask path whose spread and midpoint both change every minute."""
    rng = np.random.default_rng(seed)
    mid = level * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    half = level * (2e-4 + 1e-4 * rng.random(n))
    return mid - half, mid + half


class QuoteFeatureTests(unittest.TestCase):
    def test_spread_and_midpoint_match_hand_calculation(self):
        bids, asks = wavy(40)
        mid = (bids + asks) / 2
        spread = (asks - bids) / mid
        mid_returns = np.diff(np.log(mid))
        out = build_quote_features(session("A", "2021-03-02", bids, asks)).set_index(
            pd.RangeIndex(40))

        np.testing.assert_allclose(out["x_q_spread"], spread)
        for w in (5, 15, 30):
            with self.subTest(window=w):
                # W bars are available from row W-1; W changes from row W.
                self.assertTrue(out[f"x_q_spread_mean_{w}m"].iloc[:w - 1].isna().all())
                self.assertTrue(out[f"x_q_mid_rv_{w}m"].iloc[:w].isna().all())
                for t in (w, 36):
                    recent = spread[t - w + 1:t + 1]
                    self.assertAlmostEqual(out.at[t, f"x_q_spread_mean_{w}m"], recent.mean())
                    self.assertAlmostEqual(out.at[t, f"x_q_spread_std_{w}m"], recent.std(ddof=1))
                    self.assertAlmostEqual(
                        out.at[t, f"x_q_spread_rel_{w}m"], spread[t] / recent.mean() - 1)
                    self.assertAlmostEqual(
                        out.at[t, f"x_q_spread_chg_{w}m"], spread[t] - spread[t - w])
                    self.assertAlmostEqual(
                        out.at[t, f"x_q_mid_return_{w}m"], np.log(mid[t] / mid[t - w]))
                    self.assertAlmostEqual(
                        out.at[t, f"x_q_mid_rv_{w}m"], np.linalg.norm(mid_returns[t - w:t]))

    def test_imbalance_is_bid_minus_ask_over_total(self):
        bids, asks = wavy(12)
        bid_volume = np.r_[30.0, 0.0, np.arange(1, 11)]
        ask_volume = np.r_[10.0, 0.0, np.arange(10, 0, -1)]
        out = build_quote_features(session(
            "A", "2021-03-02", bids, asks, bid_volume=bid_volume, ask_volume=ask_volume))

        self.assertAlmostEqual(out.at[0, "x_q_imb_volume"], 0.5)
        self.assertTrue(np.isnan(out.at[1, "x_q_imb_volume"]))  # no activity at all
        b, a = bid_volume[5:10].sum(), ask_volume[5:10].sum()
        self.assertAlmostEqual(out.at[9, "x_q_imb_volume_5m"], (b - a) / (b + a))
        self.assertTrue(out["x_q_imb_volume"].dropna().between(-1, 1).all())

    def test_crossed_or_missing_quote_has_no_spread(self):
        bids = [np.nan, 99.9, 100.2, 99.9]
        asks = [100.1, 100.1, 100.1, 100.1]
        out = build_quote_features(session("A", "2021-03-02", bids, asks))

        self.assertTrue(np.isnan(out.at[0, "x_q_spread"]))   # no bid yet today
        self.assertAlmostEqual(out.at[1, "x_q_spread"], 0.2 / 100.0)
        self.assertTrue(np.isnan(out.at[2, "x_q_spread"]))   # bid above ask
        self.assertEqual(out["x_q_has_quote"].tolist(), [0, 1, 1, 1])

    def test_windows_restart_at_a_new_session_or_grid_gap(self):
        day_one = session("A", "2021-03-02", *wavy(40, seed=1))
        day_two = session("A", "2021-03-03", *wavy(40, seed=2))
        out = build_quote_features(pd.concat([day_one, day_two])).iloc[40:].reset_index(drop=True)

        self.assertTrue(np.isnan(out.at[0, "x_q_spread_chg_1m"]))   # no overnight change
        self.assertTrue(np.isnan(out.at[0, "x_q_mid_return_1m"]))
        for w in (5, 15, 30):
            with self.subTest(window=w):
                self.assertTrue(out[f"x_q_spread_mean_{w}m"].iloc[:w - 1].isna().all())
                self.assertTrue(out[f"x_q_imb_ticks_{w}m"].iloc[:w - 1].isna().all())
                self.assertTrue(out[f"x_q_mid_rv_{w}m"].iloc[:w].isna().all())
                self.assertTrue(np.isfinite(out.at[w, f"x_q_mid_rv_{w}m"]))

        # Dropping one grid minute inside a session also restarts the windows.
        gap = build_quote_features(day_one.drop(index=20)).reset_index(drop=True)
        self.assertTrue(np.isnan(gap.at[20, "x_q_mid_return_1m"]))
        self.assertTrue(np.isnan(gap.at[23, "x_q_spread_mean_5m"]))
        self.assertTrue(np.isfinite(gap.at[24, "x_q_spread_mean_5m"]))

    def test_later_data_never_changes_earlier_features(self):
        def panel(shock):
            frames = []
            for i, asset in enumerate("ABCDE"):
                bids, asks = wavy(60, level=50.0 * (i + 1), seed=i)
                bid_volume = np.arange(1.0, 61.0) + i
                if shock:
                    # Change everything from minute 35 onward, for every asset.
                    bids[35:] *= 1.03
                    asks[35:] *= 1.05
                    bid_volume[35:] += 500
                frames.append(session(asset, "2021-03-02", bids, asks, bid_volume=bid_volume))
            return pd.concat(frames, ignore_index=True)

        base, shocked = build_features(panel(False)), build_features(panel(True))
        cutoff = pd.Timestamp("2021-03-02 09:30") + pd.Timedelta(minutes=35)
        pd.testing.assert_frame_equal(base[base["ts"] < cutoff], shocked[shocked["ts"] < cutoff])
        later = base["ts"] >= cutoff
        self.assertFalse(base.loc[later, "x_q_spread"].equals(shocked.loc[later, "x_q_spread"]))


class CrossAssetFeatureTests(unittest.TestCase):
    RATES = {"A": 1e-4, "B": 2e-4, "C": 4e-4, "D": -3e-4}

    def panel(self, **override):
        frames = []
        for asset, rate in {**self.RATES, **override}.items():
            price = 100 * np.exp(rate * np.arange(40))
            frames.append(session(asset, "2021-03-02", price - 0.01, price + 0.01, trades=price))
        return pd.concat(frames, ignore_index=True)

    def test_average_uses_only_the_other_assets(self):
        out = build_cross_asset_features(self.panel())
        row = out[out["asset"] == "A"].reset_index(drop=True)
        others = [self.RATES[a] for a in "BCD"]

        self.assertTrue(np.isnan(row.at[0, "x_xs_return_1m"]))  # no return at the open
        self.assertAlmostEqual(row.at[10, "x_xs_return_1m"], np.mean(others))
        self.assertAlmostEqual(row.at[10, "x_xs_return_5m"], 5 * np.mean(others))
        self.assertAlmostEqual(row.at[10, "x_xs_rv_5m"], np.sqrt(5) * np.mean(np.abs(others)))
        self.assertEqual(row.at[10, "x_xs_n_assets"], 3)

        # Changing A's own prices moves everyone's average except A's.
        changed = build_cross_asset_features(self.panel(A=9e-4))
        own = changed["asset"] == "A"
        pd.testing.assert_frame_equal(out[own], changed[own])
        self.assertFalse(np.allclose(out.loc[~own, "x_xs_return_1m"].dropna(),
                                     changed.loc[~own, "x_xs_return_1m"].dropna()))

    def test_absent_assets_are_skipped_and_too_few_gives_missing(self):
        panel = self.panel()
        # D stops trading after minute 19, like a stock whose sample ends early.
        panel = panel[~((panel["asset"] == "D") & (panel["minute_idx"] > 19))]
        strict = build_cross_asset_features(panel)
        loose = build_cross_asset_features(panel, min_assets=1)
        a_strict = strict[strict["asset"] == "A"].reset_index(drop=True)
        a_loose = loose[loose["asset"] == "A"].reset_index(drop=True)

        self.assertTrue(np.isfinite(a_strict.at[19, "x_xs_return_1m"]))
        self.assertTrue(np.isnan(a_strict.at[25, "x_xs_return_1m"]))   # only two others left
        self.assertEqual(a_strict.at[25, "x_xs_n_assets"], 2)
        self.assertAlmostEqual(a_loose.at[25, "x_xs_return_1m"],
                               np.mean([self.RATES["B"], self.RATES["C"]]))

    def test_excluded_asset_gives_nothing_but_still_receives(self):
        out = build_cross_asset_features(self.panel(), exclude=("D",), min_assets=2)
        a = out[out["asset"] == "A"].reset_index(drop=True)
        d = out[out["asset"] == "D"].reset_index(drop=True)

        self.assertAlmostEqual(a.at[10, "x_xs_return_1m"],
                               np.mean([self.RATES["B"], self.RATES["C"]]))
        self.assertAlmostEqual(d.at[10, "x_xs_return_1m"],
                               np.mean([self.RATES[x] for x in "ABC"]))


class CalendarFeatureTests(unittest.TestCase):
    def test_time_of_day_and_weekday(self):
        flat = np.full(390, 100.0)
        monday = session("A", "2021-03-01", flat - 0.01, flat + 0.01)
        tuesday = session("A", "2021-03-02", flat - 0.01, flat + 0.01)
        out = build_calendar_features(pd.concat([monday, tuesday])).reset_index(drop=True)

        self.assertEqual(out["x_cal_minute"].iloc[[0, 389, 390]].tolist(), [0, 389, 0])
        self.assertAlmostEqual(out.at[0, "x_cal_tod_sin1"], 0.0)
        self.assertAlmostEqual(out.at[0, "x_cal_tod_cos1"], 1.0)
        self.assertAlmostEqual(out.at[195, "x_cal_tod_cos1"], -1.0)   # mid-session
        self.assertEqual(int(out["x_cal_open_30m"].iloc[:390].sum()), 30)
        self.assertEqual(int(out["x_cal_close_30m"].iloc[:390].sum()), 30)
        self.assertEqual(out.at[360, "x_cal_close_30m"], 1)
        weekdays = [c for c in out.columns if c.startswith("x_cal_dow_")]
        self.assertEqual(int(out.loc[:389, weekdays].to_numpy().sum()), 0)   # Monday = reference
        self.assertTrue(out.loc[390:, "x_cal_dow_tue"].eq(1).all())
        self.assertEqual(int(out.loc[390:, weekdays].to_numpy().sum()), 390)

    def test_european_close_follows_daylight_saving(self):
        flat = np.full(390, 100.0)
        frames = [
            session(asset, date, flat - 0.01, flat + 0.01)
            for asset in ("ASML", "TSLA")
            for date in ("2021-03-10", "2021-03-16", "2021-03-29")
        ]
        out = build_calendar_features(pd.concat(frames))
        first_closed = out[out["x_cal_home_closed"] == 1].groupby(
            ["asset", out["ts"].dt.strftime("%m-%d")])["ts"].min().dt.strftime("%H:%M")

        # 17:30 in Amsterdam is 11:30 in New York, except while only the U.S.
        # is on daylight saving time (14-27 March 2021), when it is 12:30.
        self.assertEqual(first_closed.to_dict(), {
            ("ASML", "03-10"): "11:30", ("ASML", "03-16"): "12:30", ("ASML", "03-29"): "11:30",
        })


class OutputShapeTests(unittest.TestCase):
    def test_one_sorted_row_per_input_row_with_named_families(self):
        frames = [session(a, "2021-03-02", *wavy(35, seed=i)) for i, a in enumerate("DCBA")]
        panel = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=0)
        out = build_features(panel)

        expected = panel[["asset", "ts"]].sort_values(["asset", "ts"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(out[["asset", "ts"]], expected)
        self.assertTrue(out.columns.is_unique)
        features = [c for c in out.columns if c not in ("asset", "ts")]
        grouped = sum((family_columns(out.columns, f) for f in FAMILIES), [])
        self.assertEqual(sorted(features), sorted(grouped))

        with self.assertRaises(ValueError):
            build_features(pd.concat([panel, panel.iloc[:1]]))   # duplicate key


if __name__ == "__main__":
    unittest.main()

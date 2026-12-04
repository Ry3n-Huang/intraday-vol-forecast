"""Shared conventions for one-minute volatility targets and trade features."""

HORIZONS = (5, 15, 30)
WINDOWS = (1, 5, 15, 30)
EPSILON = 1e-8  # In decimal-return units. The log target is log(RV + EPSILON).
TOD_LOOKBACK = 20
TOD_MIN_HISTORY = 5

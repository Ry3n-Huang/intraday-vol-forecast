"""Shared conventions for one-minute volatility targets and trade features."""

import numpy as np

HORIZONS = (5, 15, 30)
WINDOWS = (1, 5, 15, 30)
TOD_LOOKBACK = 20
TOD_MIN_HISTORY = 5

# Frozen positive-RV 1st percentiles for the standard chronological folds.
# Reproduce with fit_rv_epsilons on the raw forward columns of the full panel.
EPSILON_BY_HORIZON = {
    5: 0.0003497848177599727,
    15: 0.0009530549367049124,
    30: 0.001552803657475588,
}


def fit_rv_epsilons(panel):
    """Calibrate on Jan–Feb 2021 only. For LOAO, pass only training assets."""
    training = panel.loc[panel["date"].between("2021-01-01", "2021-03-01", inclusive="left")]
    fitted = {}
    for horizon in HORIZONS:
        rv = training[f"rv_fwd_{horizon}m"]
        positive = rv.loc[rv.gt(0) & np.isfinite(rv)]
        if positive.empty:
            raise ValueError(f"No positive {horizon}-minute RV in the calibration sample")
        fitted[horizon] = float(positive.quantile(0.01, interpolation="linear"))
    return fitted


def log_rv(rv, horizon, *, epsilons=None):
    """Map decimal RV to the team's log scale, using the forecast horizon."""
    offsets = EPSILON_BY_HORIZON if epsilons is None else epsilons
    return np.log(rv + offsets[horizon])


def rv_from_log(y, horizon, *, epsilons=None):
    """Invert log_rv before raw-scale scoring; clip predictions below zero RV."""
    offsets = EPSILON_BY_HORIZON if epsilons is None else epsilons
    epsilon = offsets[horizon]
    return np.maximum(0.0, epsilon * np.expm1(y - np.log(epsilon)))

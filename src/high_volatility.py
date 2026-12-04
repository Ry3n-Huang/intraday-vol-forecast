"""Construct nullable high-volatility labels for a single time-validation fold."""

import pandas as pd

if __package__:
    from .config import HORIZONS
else:
    from config import HORIZONS


def high_vol_labels(train: pd.DataFrame, rows: pd.DataFrame, horizon: int, *,
                    pooled: bool = False) -> pd.Series:
    """Label RV above the training 90th percentile for the requested horizon.

    Supply only training origins whose forward returns lie entirely inside the
    fold's training period. Apply the same training frame to all splits in a fold.
    By default each asset has its own cutoff. Missing targets or unseen assets
    have unknown labels. For an explicit pooled-threshold experiment, e.g. for
    a held-out asset, set pooled=True on all splits in that experiment.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"Expected a horizon in {HORIZONS}, got {horizon}")
    target = f"rv_fwd_{horizon}m"
    if pooled:
        cutoff = train[target].quantile(0.90)
    else:
        by_asset = train.groupby("asset", observed=True)[target].quantile(0.90)
        cutoff = rows["asset"].map(by_asset)
    rv = rows[target]
    labels = rv.gt(cutoff).astype("Int8")
    return labels.where(rv.notna() & pd.notna(cutoff)).rename("hv_true")

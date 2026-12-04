"""Describe Role B labels and compare past-RV windows on validation data."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .config import EPSILON_BY_HORIZON, HORIZONS, WINDOWS, log_rv
else:
    from config import EPSILON_BY_HORIZON, HORIZONS, WINDOWS, log_rv


ROOT = Path(__file__).resolve().parents[1]
PAST_WINDOWS = tuple(window for window in WINDOWS if window > 1)
# Historical scalar used only to reproduce the old baseline loss in the comparison.
LEGACY_OFFSETS = {horizon: 1e-8 for horizon in HORIZONS}


def validate_log_targets(panel):
    """Refuse mixed-version data before writing any summaries."""
    for horizon in HORIZONS:
        raw = panel[f"rv_fwd_{horizon}m"].to_numpy(dtype=float)
        stored = panel[f"y_log_rv_{horizon}m"].to_numpy(dtype=float)
        if np.isinf(raw).any() or (raw < 0).any():
            raise ValueError(f"Invalid raw RV at the {horizon}-minute horizon")
        expected = log_rv(raw, horizon)
        if not np.allclose(stored, expected, rtol=0.0, atol=1e-12, equal_nan=True):
            raise ValueError(
                f"Stale or inconsistent y_log_rv_{horizon}m. Rebuild the feature panel "
                "with python src/trade_features.py before running diagnostics."
            )


def label_coverage(panel):
    """Count structurally usable origin minutes across the full supplied panel."""
    rows = []
    for asset, group in panel.groupby("asset", sort=True, observed=True):
        for horizon in HORIZONS:
            valid = np.isfinite(group[f"rv_fwd_{horizon}m"]) & np.isfinite(
                group[f"y_log_rv_{horizon}m"]
            )
            past_available = np.isfinite(group[f"x_rv_{horizon}m"])
            rows.append({
                "asset": asset,
                "horizon_min": horizon,
                "panel_minutes": len(group),
                "valid_label_minutes": int(valid.sum()),
                "missing_label_minutes": int((~valid).sum()),
                "valid_label_pct": 100 * valid.mean(),
                "label_and_same_window_baseline_minutes": int((valid & past_available).sum()),
            })
    return pd.DataFrame(rows)


def training_figure(train):
    """Make shared-bin histograms with the calibrated zero-RV point for each H."""
    samples = []
    for horizon in HORIZONS:
        rv = train[f"rv_fwd_{horizon}m"]
        log_label = train[f"y_log_rv_{horizon}m"]
        valid = np.isfinite(rv) & np.isfinite(log_label)
        if not valid.any():
            raise ValueError(f"No valid {horizon}-minute training labels in January–February 2021")
        samples.append((horizon, log_label[valid].to_numpy(), int(rv[valid].eq(0).sum())))

    lower = int(np.floor(min(np.log(EPSILON_BY_HORIZON[h]) for h in HORIZONS)))
    upper = max(lower + 1, int(np.ceil(max(np.max(values) for _, values, _ in samples))))
    edges = np.linspace(lower, upper, 85)

    fig, axes = plt.subplots(len(samples), 1, figsize=(9, 7.3), sharex=True,
                             sharey=True, squeeze=False)
    for ax, (horizon, values, zeros) in zip(axes[:, 0], samples):
        counts, _ = np.histogram(values, bins=edges)
        ax.bar(edges[:-1], 100 * counts / len(values), width=np.diff(edges),
               align="edge", color="#27647e", linewidth=0, zorder=2)
        epsilon = EPSILON_BY_HORIZON[horizon]
        ax.axvline(np.log(epsilon), ymax=0.73, linestyle="--", linewidth=1, color="#76471f")
        ax.text(0.016, 0.89, f"{horizon}-minute horizon   ·   ε = {epsilon:.3g}", transform=ax.transAxes,
                va="top", weight="bold")
        ax.text(0.985, 0.89, f"{len(values):,} valid origins  |  "
                f"zero RV: {zeros:,} ({100 * zeros / len(values):.3f}%)", transform=ax.transAxes,
                ha="right", va="top", fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(lower, upper)
        ax.margins(y=0.28)
    axes[-1, 0].set_xlabel("ln(realized volatility + ε for this horizon), using decimal log returns")
    fig.supylabel("Valid asset-minute origins per bin (%)", x=0.03, fontsize=11)
    fig.suptitle("Distribution of forward log realized volatility", fontsize=15,
                 weight="bold", x=0.10, y=0.97, ha="left")
    fig.text(0.10, 0.918, "January–February 2021 training data  ·  "
             "Dashed line marks the log target for zero RV.", fontsize=10)
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.10, right=0.97, hspace=0.15)
    return fig


def window_sensitivity(validation):
    """Score untrained variance-rate persistence forecasts on matched origins."""
    rows = []
    past = validation[[f"x_rv_{window}m" for window in PAST_WINDOWS]].to_numpy(dtype=float)
    common = (np.isfinite(past) & (past >= 0)).all(axis=1)
    months = validation["date"].dt.strftime("%Y-%m").to_numpy()
    for horizon in HORIZONS:
        y = validation[f"y_log_rv_{horizon}m"].to_numpy(dtype=float)
        matched = common & np.isfinite(y)
        if not matched.any():
            raise ValueError(f"No matched {horizon}-minute validation origins in March–June 2021")
        for i, window in enumerate(PAST_WINDOWS):
            prediction = log_rv(past[matched, i] * np.sqrt(horizon / window), horizon)
            error = prediction - y[matched]
            matched_months = months[matched]
            for period in ["2021-03", "2021-04", "2021-05", "2021-06", "pooled_mar_jun"]:
                errors = error if period == "pooled_mar_jun" else error[matched_months == period]
                rows.append({
                    "validation_period": period,
                    "horizon_min": horizon,
                    "past_window_min": window,
                    "matched_origins": len(errors),
                    "log_mae": np.abs(errors).mean() if len(errors) else np.nan,
                    "log_rmse": np.sqrt(np.square(errors).mean()) if len(errors) else np.nan,
                })
    return pd.DataFrame(rows).sort_values(["validation_period", "horizon_min", "past_window_min"])


def baseline_epsilon_comparison(validation):
    """Compare offsets on every eligible W=H historical-baseline origin."""
    rows = []
    for horizon in HORIZONS:
        actual = validation[f"rv_fwd_{horizon}m"].to_numpy(dtype=float)
        past = validation[f"x_rv_{horizon}m"].to_numpy(dtype=float)
        valid = np.isfinite(actual) & np.isfinite(past) & (actual >= 0) & (past >= 0)
        if not valid.any():
            raise ValueError(f"No eligible {horizon}-minute historical-baseline observations")
        actual, past = actual[valid], past[valid]
        zero_actual, zero_past = actual == 0, past == 0
        either = zero_actual | zero_past
        row = {
            "validation_period": "pooled_mar_jun",
            "horizon_min": horizon,
            "matched_origins": len(actual),
            "zero_actual": int(zero_actual.sum()),
            "zero_prediction": int(zero_past.sum()),
            "either_zero": int(either.sum()),
            "both_zero": int((zero_actual & zero_past).sum()),
            "raw_rv_rmse": np.sqrt(np.mean(np.square(past - actual))),
        }
        for version, offsets in [("old", LEGACY_OFFSETS), ("new", EPSILON_BY_HORIZON)]:
            errors = log_rv(past, horizon, epsilons=offsets) - log_rv(actual, horizon, epsilons=offsets)
            squared = np.square(errors)
            total = squared.sum()
            row[f"{version}_epsilon"] = offsets[horizon]
            row[f"{version}_log_rmse"] = np.sqrt(squared.mean())
            row[f"{version}_zero_actual_sse_share"] = squared[zero_actual].sum() / total if total else np.nan
            row[f"{version}_either_zero_sse_share"] = squared[either].sum() / total if total else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/features/trade_features.parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs",
                        help="Parent directory of tables/ and figures/")
    args = parser.parse_args()
    columns = ["asset", "ts", "date"] + [f"x_rv_{w}m" for w in PAST_WINDOWS]
    for h in HORIZONS:
        columns.extend([f"rv_fwd_{h}m", f"y_log_rv_{h}m"])
    panel = pd.read_parquet(args.input, columns=columns)
    if panel[["asset", "ts", "date"]].isna().any().any() or panel.duplicated(["asset", "ts"]).any():
        raise ValueError("Expected unique (asset, ts) keys with populated asset, ts and date")
    panel["date"] = pd.to_datetime(panel["date"])
    session = panel["date"]
    validate_log_targets(panel)
    coverage = label_coverage(panel)
    fig = training_figure(panel.loc[(session >= "2021-01-01") & (session < "2021-03-01")])
    validation = panel.loc[(session >= "2021-03-01") & (session < "2021-07-01")]
    sensitivity = window_sensitivity(validation)
    comparison = baseline_epsilon_comparison(validation)

    for frame, name in [(coverage, "trade_label_coverage.csv"),
                        (sensitivity, "trade_window_sensitivity.csv"),
                        (comparison, "trade_baseline_epsilon_comparison.csv")]:
        dest = args.output_dir / "tables" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as temp:
            frame.to_csv(temp, index=False)
        Path(temp.name).replace(dest)
        print(dest)
    dest = args.output_dir / "figures/fig_trade_target_distribution.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        fig.savefig(temp, format="png", dpi=160)
    plt.close(fig)
    Path(temp.name).replace(dest)
    print(dest)


if __name__ == "__main__":
    main()

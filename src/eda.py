"""Exploratory analysis of the cleaned data (role A) -> report section 2.

Produces
    outputs/tables/coverage_by_month.csv     trading days per asset per month
    outputs/figures/fig_missing_by_minute.png
    outputs/figures/fig_intraday_pattern.png
    outputs/figures/fig_vol_persistence.png

One-minute returns here are a quick EDA calculation from trade_close_ffill
(within-day only). The official target/features are built by B.

Usage (from repo root, after src/data_cleaning.py):
    python src/eda.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean" / "all_assets.parquet"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"

# Reference palette (light mode), categorical slots in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BAND = "#b6d5f8"          # blue 150, IQR bands behind the blue series
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

MAX_LAG = 120  # minutes, for the autocorrelation figure
YCAP = 4.5     # y-axis cap for the intraday-pattern panels (ratio to daily mean)


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "font.size": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8,
        "text.color": INK,
    })


def time_axis(ax) -> None:
    ticks = np.arange(0, 391, 60)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{(570 + t) // 60}:{(570 + t) % 60:02d}" for t in ticks])
    ax.set_xlim(0, 389)


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["asset", "ts"]).copy()
    logp = np.log(df["trade_close_ffill"])
    df["ret"] = logp.groupby([df["asset"], df["date"]]).diff()  # NaN at each open
    df["rel_spread_bps"] = 1e4 * (df["ask_close_ffill"] - df["bid_close_ffill"]) / (
        (df["ask_close_ffill"] + df["bid_close_ffill"]) / 2)
    return df


# --------------------------------------------------------------------------
# Table: coverage by month
# --------------------------------------------------------------------------
def coverage_by_month(df: pd.DataFrame) -> pd.DataFrame:
    days = df[["asset", "date"]].drop_duplicates()
    tab = (days.assign(month=days["date"].dt.strftime("%b"))
               .groupby(["asset", "month"]).size().unstack(fill_value=0))
    order = [m for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
             if m in tab.columns]
    tab = tab[order]
    tab["Total"] = tab.sum(axis=1)
    return tab


# --------------------------------------------------------------------------
# Figure 1: missing trade minutes by time of day
# --------------------------------------------------------------------------
def fig_missing_by_minute(df: pd.DataFrame, path: Path) -> None:
    miss = 1 - df.pivot_table(index="minute_idx", columns="asset",
                              values="has_trade", aggfunc="mean")
    miss = miss.groupby(miss.index // 5 * 5).mean() * 100   # 5-minute bins
    x = miss.index + 2  # bin centre
    focus = miss.mean().sort_values(ascending=False).index[:5].tolist()
    others = [a for a in miss.columns if a not in focus]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    # The other assets hug zero, so a line would just sit on the axis; say it instead.
    worst = float(miss[others].max().max())
    ax.text(388, 97, f"Other {len(others)} assets: below {np.ceil(worst):.0f}% "
            "at every time of day", ha="right", va="top", fontsize=7.5, color=INK2)
    for a, c in zip(focus, SERIES):
        ax.plot(x, miss[a], color=c, label=a)
    # direct labels just above each line at midday, nudged apart
    xi = 180  # 12:30, where the lines are most separated
    pos = sorted([(miss[a].loc[xi], a) for a in focus])
    last_y = -np.inf
    for y, a in pos:
        y = max(y + 4, last_y + 5)
        ax.text(xi + 2, y, a, fontsize=8, color=INK, va="bottom",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
        last_y = y
    ax.axvline(120, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(122, 86, "European close (11:30 ET on most days)", fontsize=7.5, color=INK2)
    time_axis(ax)
    ax.set_ylim(-1, 100)
    ax.set_ylabel("Minutes with no trade (%)")
    ax.set_title("Share of minutes with no trade, by time of day")
    ax.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.12),
              handlelength=1.5, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def eu_close_dst_check(df: pd.DataFrame, assets=("ASML", "UBS", "ABR")) -> pd.DataFrame:
    """Natural experiment: 2021-03-15..26 the U.S. is on DST but Europe is not,
    so the 17:30 CET European close falls at 12:30 ET instead of 11:30 ET.
    If the midday trade gap is caused by the European close, it should shift
    by one hour in that window. ABR (U.S.-only) is the control."""
    bins = [0, 90, 120, 180, 210, 390]
    labels = ["09:30-11:00", "11:00-11:30", "11:30-12:30", "12:30-13:00", "13:00-16:00"]
    out = []
    for a in assets:
        g = df[df["asset"] == a]
        window = (g["date"] >= "2021-03-15") & (g["date"] <= "2021-03-26")
        b = pd.cut(g["minute_idx"], bins, right=False, labels=labels)
        for name, m in [("EU close 11:30 ET (normal)", ~window),
                        ("EU close 12:30 ET (Mar 15-26)", window)]:
            row = 100 * (1 - g[m].groupby(b[m], observed=True)["has_trade"].mean())
            out.append(pd.Series(row.round(1), name=(a, name)))
    tab = pd.DataFrame(out)
    tab.index = pd.MultiIndex.from_tuples(tab.index, names=["asset", "period"])
    return tab


# --------------------------------------------------------------------------
# Figure 2: intraday U-shape (small multiples, one measure per panel)
# --------------------------------------------------------------------------
def fig_intraday_pattern(df: pd.DataFrame, path: Path) -> None:
    d = df.assign(abs_ret=df["ret"].abs())
    measures = [
        ("abs_ret", "Absolute 1-min return"),
        ("trade_volume", "Trade volume"),
        ("rel_spread_bps", "Relative bid-ask spread"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (col, title) in zip(axes, measures):
        prof = d.pivot_table(index="minute_idx", columns="asset", values=col,
                             aggfunc="mean")
        prof = prof / prof.mean()            # each asset relative to its own day mean
        q1, med, q3 = (prof.quantile(q, axis=1) for q in (0.25, 0.5, 0.75))
        ax.fill_between(prof.index, q1, q3, color=BAND, lw=0, label="IQR across assets")
        ax.plot(prof.index, med, color=SERIES[0], lw=1.5, label="Median across assets")
        ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 3)))
        time_axis(ax)
        ax.set_xticks([0, 120, 240, 389])
        ax.set_xticklabels(["9:30", "11:30", "13:30", "15:59"])
        ax.set_title(title)
        # Shared cap so panels compare; label any median value cut off by it.
        ax.set_ylim(0, YCAP)
        for i in (0, len(med) - 1):
            if med.iloc[i] > YCAP:
                ax.annotate(f"{med.iloc[i]:.0f}×", (med.index[i], YCAP),
                            xytext=(6 if i == 0 else -6, -10), textcoords="offset points",
                            ha="left" if i == 0 else "right", fontsize=7.5, color=INK2)
    axes[0].set_ylabel("Ratio to the asset's daily average")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Intraday pattern: volatility and spreads peak at the open; "
                 "volume is U-shaped", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 3: volatility persistence (autocorrelation, within-day pairs only)
# --------------------------------------------------------------------------
def within_day_acf(x: np.ndarray, day: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - np.nanmean(x)
    var = np.nanmean(x ** 2)
    out = np.empty(max_lag)
    for k in range(1, max_lag + 1):
        a, b = x[k:], x[:-k]
        ok = (day[k:] == day[:-k]) & ~np.isnan(a) & ~np.isnan(b)
        out[k - 1] = np.mean(a[ok] * b[ok]) / var
    return out


def fig_vol_persistence(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    lags = np.arange(1, MAX_LAG + 1)
    rows = []
    for asset, g in df.groupby("asset", sort=True):
        r = g["ret"].to_numpy()
        day = g["date"].to_numpy().astype("int64")
        rows.append(pd.DataFrame({
            "asset": asset, "lag": lags,
            "acf_ret": within_day_acf(r, day, MAX_LAG),
            "acf_abs_ret": within_day_acf(np.abs(r), day, MAX_LAG),
        }))
    acf = pd.concat(rows)

    abs_w = acf.pivot(index="lag", columns="asset", values="acf_abs_ret")
    ret_w = acf.pivot(index="lag", columns="asset", values="acf_ret")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.fill_between(lags, abs_w.quantile(0.25, axis=1), abs_w.quantile(0.75, axis=1),
                    color=BAND, lw=0, label="|return|, IQR across assets")
    ax.plot(lags, abs_w.median(axis=1), color=SERIES[0],
            label="|return| (volatility proxy), median")
    ax.plot(lags, ret_w.median(axis=1), color=SERIES[1], label="Return, median")
    ax.axhline(0, color=INK2, lw=0.8)
    for h in (5, 15, 30):
        ax.axvline(h, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0)
        ax.text(h + 0.8, 0.335, f"H={h}", fontsize=7.5, color=INK2)
    ax.set_ylim(-0.05, 0.35)
    ax.annotate("|return|", (lags[-1], abs_w.median(axis=1).iloc[-1]), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8)
    ax.annotate("return", (lags[-1], ret_w.median(axis=1).iloc[-1]), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8)
    ax.set_xlim(0, MAX_LAG)
    ax.set_xlabel("Lag (minutes, same trading day)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Volatility is persistent, returns are not")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return acf


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = add_returns(pd.read_parquet(CLEAN))

    cov = coverage_by_month(df)
    cov.to_csv(TABLE_DIR / "coverage_by_month.csv")
    print(cov.to_string())

    fig_missing_by_minute(df, FIG_DIR / "fig_missing_by_minute.png")
    dst = eu_close_dst_check(df)
    dst.to_csv(TABLE_DIR / "eu_close_dst_check.csv")
    print("\nno-trade % by time bin (EU close DST check)\n", dst.to_string())
    fig_intraday_pattern(df, FIG_DIR / "fig_intraday_pattern.png")
    acf = fig_vol_persistence(df, FIG_DIR / "fig_vol_persistence.png")
    acf.to_csv(TABLE_DIR / "acf_by_asset.csv", index=False)

    summ = acf[acf.lag.isin([1, 5, 15, 30, 60, 120])].groupby("lag")[
        ["acf_ret", "acf_abs_ret"]].median().round(3)
    print("\nmedian ACF across assets\n", summ.to_string())


if __name__ == "__main__":
    main()

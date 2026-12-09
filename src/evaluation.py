"""
Part A: evaluation of the baseline, Ridge, Lasso and XGBoost forecasts (report §6-7).

Reads the prediction files written by D and E, puts every model on the same
historical-volatility baseline, and writes the tables and figures for §7.1,
§7.4 and §7.5. It fits nothing, so it never touches model settings.

Inputs (not in git; get them from D and E):
  results/preds_linear[_final].parquet               D: baseline, ridge, lasso
  outputs/predictions/xgb_{pipeline}_H{H}[_final].parquet   E: xgb (+ hv_prob)

Scored rows. A row is scored only where the baseline exists, i.e. the first H
minutes of each session are dropped (no trailing H-minute RV there). This
matches D's and E's summary tables, so R^2 here must reproduce them; run with
--check to confirm before using any other number.

Metrics (§6):
  log scale    MAE, RMSE, R^2 vs baseline, Spearman rank correlation
  QLIKE        sigma^2/h - log(sigma^2/h) - 1 on variance, with
               sigma^2 = RV^2, h = RV_hat^2, RV recovered as exp(y) - eps_H.
               Both are floored at eps_H^2: eps_H is the 1st percentile of
               positive training RV (src/config.py), so zero-RV minutes of
               thinly traded stocks score as "below the smallest typical RV"
               instead of making QLIKE infinite.
  classifier   PR-AUC, positive share, recall and precision when the 10% of
               origins with the highest probability are flagged, Brier score
               against a constant forecast at the observed positive share,
               reliability by probability decile.

Breakdowns (§6.3): asset; time of day of the forecast origin (open 09:30-10:30,
midday, close 15:00-16:00); market-volatility regime, terciles of the
cross-asset average trailing volatility at the origin (each stock's log
trailing RV is centred on its own median first, so the regime does not depend
on which stocks trade that day; trailing RV is known at the origin, so the
regime is not defined with hindsight); and fold (CV only).

Usage:
  python src/evaluation.py --check            # CV: reproduce D/E summary R^2 only
  python src/evaluation.py                    # CV (folds 1-4): all tables + figures
  python src/evaluation.py --final --check    # July test
  python src/evaluation.py --final            # July test: all tables + figures
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import EPSILON_BY_HORIZON, HORIZONS  # noqa: E402
from src.eda import FIG_DIR, GRID, INK, INK2, SERIES, TABLE_DIR, setup_style  # noqa: E402

RESULTS_DIR = ROOT / "results"
PRED_DIR = ROOT / "outputs" / "predictions"

KEYS = ["H", "model", "pipeline", "feature_set"]
MODEL_ORDER = ["baseline", "ridge", "lasso", "xgb"]
PIPELINE_ORDER = ["none", "per_asset", "pooled", "pooled_norm"]
TOD_ORDER = ["open", "midday", "close"]
REGIME_ORDER = ["low", "mid", "high"]
TOP_SHARE = 0.10           # "flag the top 10% of origins" for recall / precision
N_BINS = 10                # probability deciles for the reliability table


# --------------------------------------------------------------------------- loading

def _normalize(df):
    df = df.copy()
    df["pipeline"] = df["pipeline"].replace({"-": "none"})
    if "feature_set" not in df:
        df["feature_set"] = "all"
    for col in ("hv_true", "hv_prob"):
        df[col] = df[col].astype("float64") if col in df else np.nan
    df["fold"] = df["fold"].astype(str)
    df["H"] = df["H"].astype(int)
    df["ts"] = pd.to_datetime(df["ts"])
    return df[["asset", "ts", "H", "fold", "model", "pipeline", "feature_set",
               "y_true", "y_pred", "hv_true", "hv_prob"]]


def load_predictions(final, linear_path=None, xgb_dir=None):
    """All prediction rows in one frame, A's column format (docs/data_handoff.md §5)."""
    tag = "_final" if final else ""
    linear_path = Path(linear_path) if linear_path else RESULTS_DIR / f"preds_linear{tag}.parquet"
    xgb_dir = Path(xgb_dir) if xgb_dir else PRED_DIR
    frames = []
    if linear_path.exists():
        frames.append(_normalize(pd.read_parquet(linear_path)))
    else:
        print(f"[warn] missing {linear_path}")

    pattern = re.compile(
        r"xgb_(per_asset|pooled|pooled_norm)_H(\d+)" + tag + r"\.parquet")
    xgb_files = sorted(p for p in xgb_dir.glob("xgb_*.parquet") if pattern.fullmatch(p.name))
    if not xgb_files:
        print(f"[warn] no XGBoost files matching {pattern.pattern} in {xgb_dir}")
    frames += [_normalize(pd.read_parquet(p)) for p in xgb_files]
    if not frames:
        raise FileNotFoundError("no prediction files found; see the module docstring")
    return pd.concat(frames, ignore_index=True)


def attach_baseline(preds):
    """Add y_base (the historical-volatility forecast) to every row; keep scored rows.

    The baseline rows come from D's file (model == 'baseline'). The baseline has no
    fitted parameters, so the same (asset, ts, H) forecast applies to every model.
    """
    base = preds.loc[preds["model"] == "baseline", ["asset", "ts", "H", "y_pred"]]
    if base.empty:
        raise ValueError("no baseline rows: D's preds_linear file is required")
    base = base.drop_duplicates(["asset", "ts", "H"]).rename(columns={"y_pred": "y_base"})
    out = preds.merge(base, on=["asset", "ts", "H"], how="left")
    ok = out["y_base"].notna() & out["y_true"].notna()
    return out[ok].reset_index(drop=True)


# --------------------------------------------------------------------------- labels

def time_of_day(ts):
    minute = (ts.dt.hour * 60 + ts.dt.minute) - (9 * 60 + 30)
    return pd.Series(np.select([minute < 60, minute >= 330], ["open", "close"], "midday"),
                     index=ts.index)


def regime_labels(scored):
    """Market-volatility tercile of each (H, ts), from the trailing (baseline) RV."""
    base = scored.loc[scored["model"] == "baseline", ["asset", "ts", "H", "y_base"]]
    base = base.drop_duplicates(["asset", "ts", "H"])
    centred = base["y_base"] - base.groupby(["H", "asset"])["y_base"].transform("median")
    level = centred.groupby([base["H"], base["ts"]]).mean().rename("level").reset_index()
    level["regime"] = level.groupby("H")["level"].transform(
        lambda s: pd.qcut(s, 3, labels=REGIME_ORDER).astype(str))
    return level[["H", "ts", "regime"]]


def add_labels(scored):
    out = scored.copy()
    out["tod"] = time_of_day(out["ts"])
    return out.merge(regime_labels(scored), on=["H", "ts"], how="left")


# --------------------------------------------------------------------------- regression

def to_variance(y, H):
    """Variance on the raw scale, floored at eps_H^2 (see module docstring)."""
    eps = np.array([EPSILON_BY_HORIZON[h] for h in H])
    rv = np.exp(np.asarray(y, dtype="float64")) - eps
    return np.maximum(rv, eps) ** 2


def qlike(y_true, y_pred, H):
    ratio = to_variance(y_true, H) / to_variance(y_pred, H)
    return ratio - np.log(ratio) - 1


def regression_metrics(g):
    g = g[g["y_pred"].notna()]
    if g.empty:
        return pd.Series(dtype="float64")
    err = g["y_pred"] - g["y_true"]
    base_sse = ((g["y_base"] - g["y_true"]) ** 2).sum()
    rho = spearmanr(g["y_pred"], g["y_true"]).correlation if len(g) > 2 else np.nan
    return pd.Series({
        "n": len(g),
        "MAE": err.abs().mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "QLIKE": qlike(g["y_true"], g["y_pred"], g["H"]).mean(),
        "R2_vs_baseline": 1 - (err ** 2).sum() / base_sse if base_sse > 0 else np.nan,
        "spearman": rho,
        "share_true_floored": (np.exp(g["y_true"]) - g["H"].map(EPSILON_BY_HORIZON)
                               < g["H"].map(EPSILON_BY_HORIZON)).mean(),
    })


def _grouped(df, cols, metrics):
    """metrics(group) for each group; the group keeps its key columns (unlike apply)."""
    rows = []
    for key, g in df.groupby(cols, sort=False, observed=True):
        m = metrics(g)
        if len(m):
            rows.append({**dict(zip(cols, key)), **m.to_dict()})
    return pd.DataFrame(rows).pipe(_order) if rows else pd.DataFrame()


def regression_table(scored, by=()):
    return _grouped(scored, KEYS + list(by), regression_metrics)


# --------------------------------------------------------------------------- classification

def flag_top(c, share=TOP_SHARE):
    """1 for the `share` of rows with the highest probability within each model group."""
    k = c.groupby(KEYS)["hv_prob"].transform("size").mul(share).round().astype(int)
    rank = c.groupby(KEYS)["hv_prob"].rank(method="first", ascending=False)
    return (rank <= k).astype(int)


def classification_metrics(g):
    y, p, f = g["hv_true"].astype(int), g["hv_prob"], g["flag"]
    share = y.mean()
    tp = int((f & y).sum())
    return pd.Series({
        "n": len(g),
        "positive_share": share,
        "PR_AUC": average_precision_score(y, p) if y.nunique() == 2 else np.nan,
        "recall_top10": tp / y.sum() if y.sum() else np.nan,
        "precision_top10": tp / f.sum() if f.sum() else np.nan,
        "brier": ((p - y) ** 2).mean(),
        "brier_constant": share * (1 - share),
    })


def classifier_rows(scored):
    c = scored[scored["hv_prob"].notna() & scored["hv_true"].notna()].copy()
    if c.empty:
        return c
    c["hv_true"] = c["hv_true"].astype(int)
    c["flag"] = flag_top(c)   # threshold set on the whole group, before any breakdown
    return c


def classification_table(c, by=()):
    if c.empty:
        return pd.DataFrame()
    return _grouped(c, KEYS + list(by), classification_metrics)


def reliability_table(c, n_bins=N_BINS):
    if c.empty:
        return pd.DataFrame()
    c = c.copy()
    c["bin"] = c.groupby(KEYS)["hv_prob"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_bins, labels=False) + 1)
    return (c.groupby(KEYS + ["bin"]).agg(n=("hv_true", "size"),
                                          mean_prob=("hv_prob", "mean"),
                                          observed=("hv_true", "mean"))
            .reset_index().pipe(_order))


# --------------------------------------------------------------------------- checks

def check_against_summaries(table, final):
    """Compare R^2 and n with D's and E's own summary tables; return max |diff|."""
    tag = "_final" if final else "_cv"
    rows = []
    lin_path = TABLE_DIR / f"linear_summary{tag}.csv"
    if lin_path.exists():
        lin = pd.read_csv(lin_path)
        lin["pipeline"] = lin["pipeline"].replace({"-": "none"})
        rows.append(lin.assign(feature_set="all")[KEYS + ["n", "R2_vs_baseline"]])
    xgb_path = TABLE_DIR / f"xgb_summary{'_final' if final else ''}.csv"
    if xgb_path.exists():
        xgb = pd.read_csv(xgb_path)
        rows.append(xgb.assign(model="xgb")[KEYS + ["n", "R2_vs_baseline"]])
    if not rows:
        print("[check] no summary tables found")
        return np.nan
    ref = pd.concat(rows, ignore_index=True)
    m = table.merge(ref, on=KEYS, suffixes=("", "_ref"), how="inner")
    m["dR2"] = (m["R2_vs_baseline"] - m["R2_vs_baseline_ref"]).abs()
    m["dn"] = m["n"] - m["n_ref"]
    print(m[KEYS + ["n", "n_ref", "R2_vs_baseline", "R2_vs_baseline_ref", "dR2"]]
          .round(4).to_string(index=False))
    missing = ref.merge(table[KEYS], on=KEYS, how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"]
    if len(missing):
        print(f"[check] {len(missing)} summary rows have no predictions here:")
        print(missing[KEYS].to_string(index=False))
    worst = m["dR2"].max()
    ok = worst < 1e-6 and (m["dn"] == 0).all()
    print(f"[check] matched {len(m)} rows, max |dR2| = {worst:.2e}, "
          f"n mismatches = {(m['dn'] != 0).sum()}  ->  {'OK' if ok else 'MISMATCH'}")
    return worst


# --------------------------------------------------------------------------- figures

def _order(df):
    if df.empty:
        return df
    df = df.copy()
    sort_cols = []
    for col, order in (("H", None), ("model", MODEL_ORDER), ("pipeline", PIPELINE_ORDER),
                       ("tod", TOD_ORDER), ("regime", REGIME_ORDER)):
        if col in df:
            if order is not None:
                df[col] = pd.Categorical(df[col], [o for o in order if o in set(df[col])]
                                         + sorted(set(df[col]) - set(order)), ordered=True)
            sort_cols.append(col)
    for col in ("asset", "fold", "feature_set"):
        if col in df:
            sort_cols.append(col)
    df = df.sort_values(sort_cols).reset_index(drop=True)
    for col in ("model", "pipeline", "tod", "regime"):
        if col in df:
            df[col] = df[col].astype(str)
    return df


TICK_LABELS = {"open": "Open (9:30-10:30)", "midday": "Midday", "close": "Close (15:00-16:00)",
               "low": "Low volatility", "mid": "Middle", "high": "High volatility"}
COMPARE = [("baseline", "none", "Baseline"), ("lasso", "pooled_norm", "Lasso, pooled + norm."),
           ("xgb", "pooled_norm", "XGBoost, pooled + norm.")]


def _compare_rows(table):
    parts = []
    for i, (model, pipe, label) in enumerate(COMPARE):
        part = table[(table["model"] == model) & (table["pipeline"] == pipe)
                     & (table["feature_set"] == "all")].copy()
        part["label"], part["slot"] = label, i
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fig_by_group(table, group, order, metric, ylabel, title, path, skip_baseline=False):
    """Small multiples by horizon, grouped bars for the three headline models."""
    rows = _compare_rows(table)
    if skip_baseline:
        rows = rows[rows["model"] != "baseline"]
    if rows.empty:
        return
    labels = [c for c in COMPARE if not (skip_baseline and c[0] == "baseline")]
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(7.5, 2.1 * len(HORIZONS)), sharex=True)
    width = 0.8 / len(labels)
    x = np.arange(len(order))
    for ax, H in zip(np.atleast_1d(axes), HORIZONS):
        for j, (_, _, label) in enumerate(labels):
            part = rows[(rows["H"] == H) & (rows["label"] == label)].set_index(group)
            vals = part.reindex(order)[metric].to_numpy(dtype=float)
            slot = COMPARE.index(next(c for c in COMPARE if c[2] == label))
            ax.bar(x + (j - (len(labels) - 1) / 2) * width, vals, width * 0.92,
                   color=SERIES[slot], label=label, edgecolor="white", linewidth=0.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"H = {H} min", fontsize=9)
        ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([TICK_LABELS.get(o, o) for o in order],
                       rotation=45 if len(order) > 6 else 0, ha="right" if len(order) > 6 else "center")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    handles, names = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(labels))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_reliability(rel, path):
    if rel.empty:
        return
    pipes = [p for p in ("per_asset", "pooled", "pooled_norm") if p in set(rel["pipeline"])]
    names = {"per_asset": "Per-asset", "pooled": "Pooled", "pooled_norm": "Pooled + asset norm."}
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(9, 3.2), sharex=True, sharey=True)
    for ax, H in zip(axes, HORIZONS):
        hi = rel.loc[rel["H"] == H, ["mean_prob", "observed"]].max().max()
        lim = min(1.0, max(0.1, hi * 1.08)) if np.isfinite(hi) else 1.0
        ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=(0, (3, 3)), label="Perfect calibration")
        for i, p in enumerate(pipes):
            part = rel[(rel["H"] == H) & (rel["pipeline"] == p) & (rel["feature_set"] == "all")]
            ax.plot(part["mean_prob"], part["observed"], color=SERIES[i], marker="o",
                    markersize=4, lw=1.5, label=names[p])
        ax.set_title(f"H = {H} min", fontsize=9)
        ax.set_xlabel("Mean predicted probability")
    axes[0].set_ylabel("Observed positive share")
    axes[0].legend(loc="upper left")
    fig.suptitle("Reliability of the XGBoost top-decile classifier (probability deciles)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main

def evaluate(preds, final, out_tables=TABLE_DIR, out_figs=FIG_DIR, figures=True):
    split = "test" if final else "cv"
    scored = add_labels(attach_baseline(preds))
    baseline = scored["model"] == "baseline"
    print(f"scored rows per H (baseline): "
          f"{scored[baseline].groupby('H').size().to_dict()}")

    tables = {
        "overall": regression_table(scored),
        "by_asset": regression_table(scored, ["asset"]),
        "by_tod": regression_table(scored, ["tod"]),
        "by_regime": regression_table(scored, ["regime"]),
    }
    if not final:
        tables["by_fold"] = regression_table(scored, ["fold"])
    c = classifier_rows(scored)
    tables["hv_overall"] = classification_table(c)
    tables["hv_by_asset"] = classification_table(c, ["asset"])
    tables["hv_by_tod"] = classification_table(c, ["tod"])
    tables["hv_by_regime"] = classification_table(c, ["regime"])
    if not final:
        tables["hv_by_fold"] = classification_table(c, ["fold"])
    tables["hv_reliability"] = reliability_table(c)

    out_tables.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        if not t.empty:
            t.to_csv(out_tables / f"eval_{split}_{name}.csv", index=False)
    print(f"wrote {sum(not t.empty for t in tables.values())} tables to "
          f"{out_tables}/eval_{split}_*.csv")

    if figures:
        setup_style()
        out_figs.mkdir(parents=True, exist_ok=True)
        when = "July test" if final else "CV, folds 1-4"
        assets = sorted(scored["asset"].unique())
        fig_by_group(tables["by_asset"], "asset", assets, "R2_vs_baseline", "R² vs baseline",
                     f"R² vs the baseline by asset ({when})",
                     out_figs / f"fig_eval_{split}_r2_by_asset.png", skip_baseline=True)
        fig_by_group(tables["by_tod"], "tod", TOD_ORDER, "RMSE", "RMSE (log RV)",
                     f"Forecast error by time of day ({when})",
                     out_figs / f"fig_eval_{split}_rmse_by_tod.png")
        fig_by_group(tables["by_regime"], "regime", REGIME_ORDER, "RMSE", "RMSE (log RV)",
                     f"Forecast error by market-volatility regime ({when})",
                     out_figs / f"fig_eval_{split}_rmse_by_regime.png")
        fig_reliability(tables["hv_reliability"], out_figs / f"fig_eval_{split}_reliability.png")
    return scored, tables


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="July test files (*_final)")
    ap.add_argument("--check", action="store_true",
                    help="only reproduce D's and E's summary R^2 and n, write nothing")
    ap.add_argument("--linear", help="path to D's predictions (default results/preds_linear*.parquet)")
    ap.add_argument("--xgb-dir", help="folder with E's xgb_*.parquet (default outputs/predictions)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    preds = load_predictions(args.final, args.linear, args.xgb_dir)
    if args.check:
        scored = attach_baseline(preds)
        check_against_summaries(regression_table(scored), args.final)
        return
    evaluate(preds, args.final, figures=not args.no_figures)


if __name__ == "__main__":
    main()

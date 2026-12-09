"""
Part D: Historical-volatility baseline + Ridge / Lasso across 3 training pipelines.

Reads every parquet in data/features/ (trade_features.parquet from B, plus any
quote/calendar feature files from C), merges them on (asset, ts), and fits:

  models    : baseline, ridge, lasso
  pipelines : per_asset, pooled, pooled_norm (asset one-hot + per-asset z-scored features)
  horizons  : 5, 15, 30 minutes

Validation: C's iter_folds (src/splits.py). Folds 1-4 train on Jan..k and evaluate
on the next month (Mar-Jun); the gap, label filtering and COIN exclusion are built in.
All imputation, winsorizing, scaling, normalization and alpha tuning are fit on
training rows only. July is the locked test fold, evaluated only with --final.

Outputs (results/):
  preds_linear[_final].parquet : asset, ts, H, fold, model, pipeline, y_true, y_pred
  alphas_linear[_final].csv    : chosen alpha per fit
  lasso_coefs[_final].csv      : pooled Lasso coefficients (for interpretation)
  summary_linear[_final].csv   : RMSE, MAE, OOS R2 vs baseline per H/model/pipeline

Usage:
  python src/linear_models.py --quick          # one fold, sanity check
  python src/linear_models.py                  # all CV folds
  python src/linear_models.py --no-quote       # trade features only (quote ablation)
  python src/linear_models.py --final          # final test (run once, at the end)
"""

import argparse
import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.linalg import LinAlgWarning
from sklearn.exceptions import ConvergenceWarning

# Ridge warns on collinear features (expected here: rv/range windows overlap); harmless with shrinkage
warnings.filterwarnings("ignore", category=LinAlgWarning)
# Lasso uses a loose tol below; remaining non-convergence at the smallest alphas is not informative
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.splits import iter_folds  # C's folds: 1-4 (Jan-Jun), locked test fold (Jul)
FEAT_DIR = ROOT / "data" / "features"
OUT_DIR = ROOT / "results"

HORIZONS = [5, 15, 30]
ALPHAS = np.logspace(-4, 2, 13)          # Ridge
LASSO_ALPHAS = np.logspace(-4, 0, 9)     # Lasso: larger alphas zero out everything on this target scale
MAX_ROWS_LASSO = 200_000      # subsample (most recent rows) for Lasso tuning speed
MIN_TRAIN_ROWS = 2_000
CLIP_Q = 0.001                # winsorize features at the 0.1% / 99.9% training quantiles        # skip per-asset fits with too little history (e.g. COIN early folds)

# Heavy-tailed, non-negative activity features get log1p before scaling
LOG1P_KEYS = ("volume", "value", "ticks")
LOG1P_SKIP = ("accel", "share", "tod_z", "imb")  # imbalances lie in [-1, 1]


# --------------------------------------------------------------------------- data

def load_features():
    files = sorted(glob.glob(str(FEAT_DIR / "*.parquet")))
    base_file = FEAT_DIR / "trade_features.parquet"
    df = pd.read_parquet(base_file)
    for f in files:
        if Path(f) == base_file:
            continue
        extra = pd.read_parquet(f)
        new_cols = [c for c in extra.columns if c.startswith("x_") and c not in df.columns]
        if new_cols:
            df = df.merge(extra[["asset", "ts"] + new_cols], on=["asset", "ts"], how="left")
            print(f"merged {len(new_cols)} features from {Path(f).name}")
    df = df.sort_values(["ts", "asset"]).reset_index(drop=True)
    feats = [c for c in df.columns if c.startswith("x_")]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).astype("float32")
    for c in feats:
        if any(k in c for k in LOG1P_KEYS) and not any(s in c for s in LOG1P_SKIP):
            df[c] = np.log1p(df[c].clip(lower=0))
    return df, feats


def infer_eps(df, H):
    # Recover the epsilon B used in y = log(rv + eps), so the baseline is on the same scale
    m = df[f"rv_fwd_{H}m"].notna() & df[f"y_log_rv_{H}m"].notna()
    eps = (np.exp(df.loc[m, f"y_log_rv_{H}m"]) - df.loc[m, f"rv_fwd_{H}m"]).median()
    return float(max(eps, 0.0))


# --------------------------------------------------------------------------- models

def make_model(kind, H, rows_per_minute):
    cv = TimeSeriesSplit(n_splits=3, gap=H * rows_per_minute)
    if kind == "ridge":
        est = RidgeCV(alphas=ALPHAS, cv=cv)
    else:
        est = LassoCV(alphas=LASSO_ALPHAS, cv=cv, max_iter=10000, tol=1e-3,
                      selection="random", random_state=0, n_jobs=-1)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def asset_normalize(train, test, feats):
    # Per-asset z-score with training-period stats, plus asset one-hot columns
    mu = train.groupby("asset")[feats].mean()
    sd = train.groupby("asset")[feats].std().replace(0, 1).fillna(1)
    tr, te = train.copy(), test.copy()
    for df in (tr, te):
        df[feats] = (df[feats].values - mu.reindex(df["asset"]).values) / sd.reindex(df["asset"]).values
    assets = sorted(train["asset"].unique())
    onehot = []
    for a in assets:
        col = f"asset_{a}"
        tr[col] = (tr["asset"] == a).astype("float32")
        te[col] = (te["asset"] == a).astype("float32")
        onehot.append(col)
    return tr, te, feats + onehot


def fit_predict(tr, te, feats, H, kind, rows_per_minute):
    ycol = f"y_log_rv_{H}m"
    tr = tr[tr[ycol].notna()].sort_values(["ts", "asset"])
    if kind == "lasso" and len(tr) > MAX_ROWS_LASSO:
        tr = tr.iloc[-MAX_ROWS_LASSO:]
    # float64 avoids precision mismatches in Lasso's precomputed Gram matrix
    X_tr = tr[feats].to_numpy(dtype="float64")
    X_te = te[feats].to_numpy(dtype="float64")
    y_tr = tr[ycol].to_numpy()
    # Winsorize features at training-set quantiles (e.g. rv ratios with near-zero denominators)
    lo = np.nanquantile(X_tr, CLIP_Q, axis=0)
    hi = np.nanquantile(X_tr, 1 - CLIP_Q, axis=0)
    X_tr, X_te = np.clip(X_tr, lo, hi), np.clip(X_te, lo, hi)
    m = make_model(kind, H, rows_per_minute).fit(X_tr, y_tr)
    est = m[-1]
    # Keep predictions within the range of training targets
    y_pred = np.clip(m.predict(X_te), y_tr.min(), y_tr.max())
    return y_pred, est.alpha_, pd.Series(est.coef_, index=feats)


def pred_frame(te, H, fold, model, pipeline, y_pred):
    return pd.DataFrame({
        "asset": te["asset"].values, "ts": te["ts"].values, "H": H, "fold": fold,
        "model": model, "pipeline": pipeline,
        "y_true": te[f"y_log_rv_{H}m"].values, "y_pred": y_pred,
    })


# --------------------------------------------------------------------------- main loop

def run(df, feats, horizons, models, pipelines, final, quick):
    n_assets = df["asset"].nunique()
    preds, alphas, coefs = [], [], []

    for H in horizons:
        ycol = f"y_log_rv_{H}m"
        eps = infer_eps(df, H)
        print(f"\n=== H={H}  (eps={eps:.2e}) ===")

        for i, (fold, tr_mask, te_mask) in enumerate(iter_folds(df, H, include_test=final)):
            fold = str(fold)
            if final and fold != "test":
                continue  # --final scores only the held-out July fold
            if quick and i > 0:
                break
            train, test = df[np.asarray(tr_mask)], df[np.asarray(te_mask)]
            print(f"[{fold}] train={len(train):,} test={len(test):,}")

            # Historical-volatility baseline: past H-minute RV predicts next H-minute RV
            base = np.log(test[f"x_rv_{H}m"].astype("float64") + eps)
            preds.append(pred_frame(test, H, fold, "baseline", "-", base.values))

            for kind in models:
                if "per_asset" in pipelines:
                    for a in sorted(test["asset"].unique()):
                        tr_a, te_a = train[train["asset"] == a], test[test["asset"] == a]
                        if tr_a[ycol].notna().sum() < MIN_TRAIN_ROWS:
                            print(f"  skip {a}: not enough training rows")
                            continue
                        p, alpha, _ = fit_predict(tr_a, te_a, feats, H, kind, 1)
                        preds.append(pred_frame(te_a, H, fold, kind, "per_asset", p))
                        alphas.append((H, fold, kind, "per_asset", a, alpha))

                if "pooled" in pipelines:
                    p, alpha, c = fit_predict(train, test, feats, H, kind, n_assets)
                    preds.append(pred_frame(test, H, fold, kind, "pooled", p))
                    alphas.append((H, fold, kind, "pooled", "all", alpha))
                    if kind == "lasso":
                        coefs.append(c.rename(f"H{H}_{fold}"))

                if "pooled_norm" in pipelines:
                    # Assets with no training history cannot be normalized (e.g. COIN in early folds)
                    seen = train.loc[train[ycol].notna(), "asset"].value_counts()
                    seen = seen[seen >= MIN_TRAIN_ROWS].index
                    tr_n, te_n, f3 = asset_normalize(train[train["asset"].isin(seen)],
                                                     test[test["asset"].isin(seen)], feats)
                    p, alpha, _ = fit_predict(tr_n, te_n, f3, H, kind, n_assets)
                    preds.append(pred_frame(te_n, H, fold, kind, "pooled_norm", p))
                    alphas.append((H, fold, kind, "pooled_norm", "all", alpha))

                print(f"  done {kind}")

    return (pd.concat(preds, ignore_index=True),
            pd.DataFrame(alphas, columns=["H", "fold", "model", "pipeline", "asset", "alpha"]),
            pd.concat(coefs, axis=1) if coefs else pd.DataFrame())


def summarize(preds):
    # Quick sanity metrics; A's evaluation module produces the full set
    base = preds[preds["model"] == "baseline"][["asset", "ts", "H", "fold", "y_pred"]]
    base = base.rename(columns={"y_pred": "y_base"})
    m = preds.merge(base, on=["asset", "ts", "H", "fold"])
    # Score only rows where the baseline exists (the first H minutes of each session have no
    # trailing H-minute RV), so model and baseline errors cover the same rows as part E
    m = m[m["y_base"].notna()]
    rows = []
    for (H, model, pipe), g in m.groupby(["H", "model", "pipeline"]):
        err = g["y_pred"] - g["y_true"]
        sse_base = ((g["y_base"] - g["y_true"]) ** 2).sum()
        rows.append({
            "H": H, "model": model, "pipeline": pipe, "n": len(g),
            "RMSE": np.sqrt((err ** 2).mean()), "MAE": err.abs().mean(),
            "R2_vs_baseline": 1 - (err ** 2).sum() / sse_base,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    ap.add_argument("--models", nargs="+", default=["ridge", "lasso"], choices=["ridge", "lasso"])
    ap.add_argument("--pipelines", nargs="+", default=["per_asset", "pooled", "pooled_norm"],
                    choices=["per_asset", "pooled", "pooled_norm"])
    ap.add_argument("--quick", action="store_true", help="first fold only")
    ap.add_argument("--final", action="store_true", help="evaluate on the locked July test fold")
    ap.add_argument("--no-quote", action="store_true", help="drop quote features (x_q_*)")
    args = ap.parse_args()

    df, feats = load_features()
    if args.no_quote:
        feats = [c for c in feats if not c.startswith("x_q_")]
    print(f"loaded {len(df):,} rows, {df['asset'].nunique()} assets, {len(feats)} features")

    preds, alphas, coefs = run(df, feats, args.horizons, args.models, args.pipelines,
                               args.final, args.quick)

    OUT_DIR.mkdir(exist_ok=True)
    tag = ("_final" if args.final else "_quick" if args.quick else "") + ("_noquote" if args.no_quote else "")
    preds.to_parquet(OUT_DIR / f"preds_linear{tag}.parquet", index=False)
    alphas.to_csv(OUT_DIR / f"alphas_linear{tag}.csv", index=False)
    if not coefs.empty:
        coefs.to_csv(OUT_DIR / f"lasso_coefs{tag}.csv")
    summary = summarize(preds)
    summary.to_csv(OUT_DIR / f"summary_linear{tag}.csv", index=False)
    print("\n" + summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
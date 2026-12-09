"""
Part E: XGBoost across the three training pipelines, plus the extra experiments.

Reads B's trade features and C's quote/calendar/cross-asset features from
data/features/, merges them on (asset, ts), and fits gradient-boosted trees:

  tasks       : reg (log RV regression), cls (top-decile high-volatility classifier)
  pipelines   : per_asset, pooled, pooled_norm (asset id as a categorical feature
                + per-asset z-scored features), loao (leave-one-asset-out)
  horizons    : 5, 15, 30 minutes
  feature sets: all (112 features), no_quote (75 features; drops x_q_*)

Validation: C's iter_folds (src/splits.py). Hyperparameters are chosen inside
each training fold on an inner chronological split (last 15% of training days,
with the H-minute gap), then the model is refit on the full training rows with
the selected number of boosting rounds. Trees handle missing values natively,
so nothing is imputed. July is the locked test fold, evaluated only with --final.

Leave-one-asset-out (--loao) follows docs/quote_features.md and
docs/trade_features.md: the cross-asset features are rebuilt without the held-out
stock, the log-RV offsets are refit on the other 16 stocks, and the high-volatility
cutoff is pooled across the training stocks.

Outputs:
  outputs/predictions/xgb_{pipeline}_H{H}[_noquote][_final].parquet
      columns per docs/data_handoff.md §5:
      asset, ts, H, model, pipeline, fold, feature_set, y_true, y_pred, hv_true, hv_prob
  outputs/tables/xgb_summary[_...].csv       RMSE, MAE, R2 vs baseline, rank corr, PR-AUC
  outputs/tables/xgb_importance[_...].csv    gain importance of the pooled models
  outputs/tables/xgb_params[_...].csv        selected hyperparameters per fit

Usage:
  python src/xgb_models.py --quick                 # fold 1, one parameter set: sanity check
  python src/xgb_models.py                         # folds 1-4, all pipelines, both tasks
  python src/xgb_models.py --no-quote              # trade-only features (quote ablation)
  python src/xgb_models.py --loao                  # leave-one-asset-out on fold 4
  python src/xgb_models.py --final                 # July test, run once at the end
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import EPSILON_BY_HORIZON, HORIZONS, fit_rv_epsilons, log_rv  # noqa: E402
from src.high_volatility import high_vol_labels  # noqa: E402
from src.quote_features import build_cross_asset_features  # noqa: E402
from src.splits import VALIDATION_FOLDS, iter_folds, loao_masks  # noqa: E402

FEAT_DIR = ROOT / "data" / "features"
CLEAN_FILE = ROOT / "data" / "clean" / "all_assets.parquet"
PRED_DIR = ROOT / "outputs" / "predictions"
TABLE_DIR = ROOT / "outputs" / "tables"

MODEL = "xgb"
PIPELINES = ("per_asset", "pooled", "pooled_norm")
TASKS = ("reg", "cls")
MIN_TRAIN_ROWS = 2_000        # skip per-asset fits with too little history (COIN early folds)
MIN_POSITIVES = 50            # skip a classifier fit without enough top-decile rows
INNER_VALID_FRAC = 0.15       # share of training days used for early stopping / tuning
MAX_ROUNDS = 3_000
EARLY_STOP = 50
SEED = 0

# Shared settings; the grid below varies tree depth and leaf regularisation.
BASE_PARAMS = dict(
    learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=SEED,
)
GRID = (
    dict(max_depth=4, min_child_weight=50),
    dict(max_depth=6, min_child_weight=50),
    dict(max_depth=8, min_child_weight=200),
)
QUICK_GRID = (dict(max_depth=6, min_child_weight=50),)


# --------------------------------------------------------------------------- data

def load_features(assets=None):
    """Merge B's and C's feature files on (asset, ts); return (frame, feature names)."""
    b = pd.read_parquet(FEAT_DIR / "trade_features.parquet")
    c = pd.read_parquet(FEAT_DIR / "quote_features.parquet")
    df = b.merge(c, on=["asset", "ts"], validate="one_to_one")
    if assets:
        df = df[df["asset"].isin(assets)]
    df = df.sort_values(["ts", "asset"]).reset_index(drop=True)
    feats = [col for col in df.columns if col.startswith("x_")]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).astype("float32")
    return df, feats


def select_features(feats, feature_set):
    if feature_set == "no_quote":
        return [f for f in feats if not f.startswith("x_q_")]
    return list(feats)


def baseline_log_rv(frame, H, epsilons=None):
    """Historical-volatility baseline on the same log scale as the target."""
    return log_rv(frame[f"x_rv_{H}m"].astype("float64"), H, epsilons=epsilons)


# --------------------------------------------------------------------------- pipelines

def asset_normalize(train, test, feats):
    """Per-asset z-scores with training statistics, plus the asset as a categorical.

    Calendar features are identical across assets, so they are left as they are.
    An asset absent from `train` gets NaN features; the pipelines only score
    assets with training history (C's MIN_TRAIN_DAYS rule), so this does not
    arise in practice.
    """
    to_norm = [f for f in feats if not f.startswith("x_cal_")]
    mu = train.groupby("asset", observed=True)[to_norm].mean()
    sd = train.groupby("asset", observed=True)[to_norm].std().replace(0, 1).fillna(1)
    out = []
    for frame in (train, test):
        frame = frame.copy()
        m = mu.reindex(frame["asset"]).to_numpy()
        s = sd.reindex(frame["asset"]).to_numpy()
        frame[to_norm] = ((frame[to_norm].to_numpy() - m) / s).astype("float32")
        out.append(frame)
    return out[0], out[1]


def add_asset_category(train, test, feats, categories):
    train, test = train.copy(), test.copy()
    dtype = pd.CategoricalDtype(categories=categories)
    train["asset_id"] = train["asset"].astype(dtype)
    test["asset_id"] = test["asset"].astype(dtype)
    return train, test, feats + ["asset_id"]


# --------------------------------------------------------------------------- fitting

def inner_split(train, H, frac=INNER_VALID_FRAC):
    """Chronological split of the training rows for tuning: (fit mask, valid mask)."""
    dates = np.sort(train["date"].unique())
    n_valid = max(1, int(round(len(dates) * frac)))
    valid_start = pd.Timestamp(dates[-n_valid])
    label_end = train["ts"] + pd.Timedelta(minutes=H + 1)
    fit = (train["date"] < valid_start) & (label_end <= valid_start)
    valid = train["date"] >= valid_start
    return fit.to_numpy(), valid.to_numpy()


def make_estimator(task, params, n_estimators, early_stopping=None):
    kw = dict(BASE_PARAMS, **params, n_estimators=n_estimators, enable_categorical=True)
    if early_stopping:
        kw["early_stopping_rounds"] = early_stopping
    if task == "reg":
        return XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **kw)
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", **kw)


def fit_predict(train, test, feats, y_train, task, H, grid):
    """Tune on the inner split, refit on all training rows, predict the test rows.

    Returns (predictions, chosen params dict, feature importance Series).
    """
    fit_mask, valid_mask = inner_split(train, H)
    X, X_test = train[feats], test[feats]
    y = np.asarray(y_train, dtype="float64")
    best = None
    for params in grid:
        est = make_estimator(task, params, MAX_ROUNDS, EARLY_STOP)
        est.fit(X[fit_mask], y[fit_mask], eval_set=[(X[valid_mask], y[valid_mask])], verbose=False)
        score = est.best_score
        if best is None or score < best[0]:
            best = (score, params, int(est.best_iteration) + 1)
    score, params, rounds = best
    final = make_estimator(task, params, rounds).fit(X, y)
    pred = final.predict(X_test) if task == "reg" else final.predict_proba(X_test)[:, 1]
    importance = pd.Series(final.get_booster().get_score(importance_type="gain"))
    chosen = dict(params, n_rounds=rounds, inner_score=float(score))
    return pred, chosen, importance


# --------------------------------------------------------------------------- bookkeeping

def empty_predictions(test, H, fold, pipeline, feature_set, y_true, hv_true):
    return pd.DataFrame({
        "asset": test["asset"].to_numpy(), "ts": test["ts"].to_numpy(), "H": H,
        "model": MODEL, "pipeline": pipeline, "fold": str(fold), "feature_set": feature_set,
        "y_true": np.asarray(y_true, dtype="float64"), "y_pred": np.nan,
        "hv_true": pd.array(hv_true, dtype="Int8"), "hv_prob": np.nan,
    })


class Run:
    """Collects predictions, chosen parameters and importances across fits."""

    def __init__(self, feature_set, grid, tasks):
        self.feature_set = feature_set
        self.grid = grid
        self.tasks = tasks
        self.preds, self.params, self.importance = [], [], []

    def fit_block(self, train, test, feats, H, fold, pipeline, *, y_train, y_test,
                  hv_train, hv_test, label=""):
        """Fit the regression and classification models on one (train, test) block."""
        out = empty_predictions(test, H, fold, pipeline, self.feature_set, y_test, hv_test)
        for task in self.tasks:
            if task == "reg":
                y = y_train
                keep = np.isfinite(y)
            else:
                y = hv_train.astype("float64")
                keep = np.isfinite(y)
                if np.nansum(y) < MIN_POSITIVES:
                    print(f"    skip cls {label}: only {int(np.nansum(y))} positives")
                    continue
            if keep.sum() < MIN_TRAIN_ROWS:
                print(f"    skip {task} {label}: {int(keep.sum())} training rows")
                continue
            t0 = time.time()
            pred, chosen, imp = fit_predict(train[keep], test, feats, y[keep], task, H, self.grid)
            out["y_pred" if task == "reg" else "hv_prob"] = pred
            self.params.append(dict(H=H, fold=str(fold), pipeline=pipeline, task=task,
                                    feature_set=self.feature_set, unit=label or "all", **chosen))
            if pipeline != "per_asset":
                self.importance.append(imp.rename(f"{task}_H{H}_{fold}_{pipeline}_{label or 'all'}"))
            print(f"    {task:3s} {label:6s} rounds={chosen['n_rounds']:4d} depth={chosen['max_depth']} "
                  f"{time.time() - t0:5.0f}s")
        self.preds.append(out)

    def frames(self):
        preds = pd.concat(self.preds, ignore_index=True)
        params = pd.DataFrame(self.params)
        imp = pd.concat(self.importance, axis=1).fillna(0.0) if self.importance else pd.DataFrame()
        return preds, params, imp


# --------------------------------------------------------------------------- experiments

def run_folds(df, feats, horizons, pipelines, run, *, final, quick):
    """Standard experiment: per_asset / pooled / pooled_norm on C's chronological folds."""
    assets_all = sorted(df["asset"].unique())
    for H in horizons:
        ycol = f"y_log_rv_{H}m"
        print(f"\n=== H={H}  features={len(feats)} ({run.feature_set}) ===")
        for i, (fold, tr_mask, te_mask) in enumerate(iter_folds(df, H, include_test=final)):
            if final and fold != "test":
                continue
            if quick and i > 0:
                break
            train, test = df[tr_mask.to_numpy()], df[te_mask.to_numpy()]
            hv_train = high_vol_labels(train, train, H).astype("float64").to_numpy()
            hv_test = high_vol_labels(train, test, H).to_numpy()
            print(f"[fold {fold}] train={len(train):,} test={len(test):,} "
                  f"hv share train={np.nanmean(hv_train):.3f} test={np.nanmean(hv_test.astype(float)):.3f}")

            if "per_asset" in pipelines:
                print("  per_asset")
                for a in sorted(test["asset"].unique()):
                    ia, ja = (train["asset"] == a).to_numpy(), (test["asset"] == a).to_numpy()
                    run.fit_block(train[ia], test[ja], feats, H, fold, "per_asset",
                                  y_train=train.loc[ia, ycol].to_numpy(), y_test=test.loc[ja, ycol],
                                  hv_train=hv_train[ia], hv_test=hv_test[ja], label=a)

            if "pooled" in pipelines:
                print("  pooled")
                run.fit_block(train, test, feats, H, fold, "pooled",
                              y_train=train[ycol].to_numpy(), y_test=test[ycol],
                              hv_train=hv_train, hv_test=hv_test)

            if "pooled_norm" in pipelines:
                print("  pooled_norm")
                tr_n, te_n = asset_normalize(train, test, feats)
                tr_n, te_n, f_n = add_asset_category(tr_n, te_n, feats, assets_all)
                run.fit_block(tr_n, te_n, f_n, H, fold, "pooled_norm",
                              y_train=train[ycol].to_numpy(), y_test=test[ycol],
                              hv_train=hv_train, hv_test=hv_test)


def run_loao(df, feats, horizons, run, *, folds, held_out_assets, strict=True):
    """Leave-one-asset-out: pooled model on 16 stocks, scored on the held-out one.

    Strict mode rebuilds the cross-asset features without the held-out stock and
    refits the log-RV offsets on the other stocks, so the held-out stock never
    influences a training input or the target scale.
    """
    xs_cols = [f for f in feats if f.startswith("x_xs_")]
    clean = pd.read_parquet(CLEAN_FILE) if strict else None
    for held in held_out_assets:
        print(f"\n=== LOAO held out: {held} ===")
        panel = df
        eps = None
        if strict:
            others = df[df["asset"] != held]
            eps = fit_rv_epsilons(others)
            xs = build_cross_asset_features(clean, exclude=(held,))
            panel = df.drop(columns=xs_cols).merge(xs, on=["asset", "ts"], how="left")
            panel = panel.sort_values(["ts", "asset"]).reset_index(drop=True)
            panel[xs_cols] = panel[xs_cols].astype("float32")
        for H in horizons:
            y_all = (log_rv(panel[f"rv_fwd_{H}m"], H, epsilons=eps) if strict
                     else panel[f"y_log_rv_{H}m"])
            for fold in folds:
                tr_mask, te_mask = loao_masks(panel, H, held_out=held, fold=fold,
                                              unlock_test=(fold == "test"))
                train, test = panel[tr_mask.to_numpy()], panel[te_mask.to_numpy()]
                hv_train = high_vol_labels(train, train, H, pooled=True).astype("float64").to_numpy()
                hv_test = high_vol_labels(train, test, H, pooled=True).to_numpy()
                print(f"[H={H} fold {fold}] train={len(train):,} test={len(test):,}")
                # Pooled model without asset identity: the held-out stock is unseen.
                run.fit_block(train, test, feats, H, fold, "loao",
                              y_train=y_all[tr_mask.to_numpy()].to_numpy(), y_test=y_all[te_mask.to_numpy()],
                              hv_train=hv_train, hv_test=hv_test, label=held)
                # Baseline on the same scale, stored for the summary.
                run.preds[-1]["y_base"] = baseline_log_rv(test, H, eps).to_numpy()


# --------------------------------------------------------------------------- summary

def summarize(preds, df):
    """Per H / pipeline / feature_set metrics, with the historical-volatility baseline."""
    if "y_base" not in preds:
        base = pd.concat(
            [pd.DataFrame({"asset": df["asset"], "ts": df["ts"], "H": H,
                           "y_base": baseline_log_rv(df, H)}) for H in HORIZONS],
            ignore_index=True)
        preds = preds.merge(base, on=["asset", "ts", "H"], how="left")
    rows = []
    for (H, pipe, fs), g in preds.groupby(["H", "pipeline", "feature_set"]):
        ok = g["y_pred"].notna() & g["y_true"].notna() & g["y_base"].notna()
        g = g[ok]
        err, base_err = g["y_pred"] - g["y_true"], g["y_base"] - g["y_true"]
        row = dict(H=H, pipeline=pipe, feature_set=fs, n=len(g),
                   RMSE=np.sqrt((err ** 2).mean()), MAE=err.abs().mean(),
                   RMSE_baseline=np.sqrt((base_err ** 2).mean()),
                   R2_vs_baseline=1 - (err ** 2).sum() / (base_err ** 2).sum(),
                   rank_corr=spearmanr(g["y_pred"], g["y_true"]).correlation,
                   rank_corr_baseline=spearmanr(g["y_base"], g["y_true"]).correlation)
        c = g[g["hv_prob"].notna() & g["hv_true"].notna()]
        if len(c) and c["hv_true"].astype(int).nunique() == 2:
            row["PR_AUC"] = average_precision_score(c["hv_true"].astype(int), c["hv_prob"])
            row["hv_share"] = c["hv_true"].astype(float).mean()
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    ap.add_argument("--pipelines", nargs="+", default=list(PIPELINES), choices=PIPELINES)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--assets", nargs="+",
                    help="restrict to these tickers (development only); with --loao, "
                         "the stocks to hold out while training on all the others")
    ap.add_argument("--quick", action="store_true", help="first fold and one parameter set")
    ap.add_argument("--final", action="store_true", help="evaluate on the locked July test fold")
    ap.add_argument("--no-quote", action="store_true", help="drop quote features (x_q_*)")
    ap.add_argument("--loao", action="store_true", help="leave-one-asset-out instead of the folds")
    ap.add_argument("--loao-folds", nargs="+", default=["4"], help="folds for --loao (default 4)")
    ap.add_argument("--loao-lenient", action="store_true",
                    help="LOAO without rebuilding cross-asset features / offsets")
    args = ap.parse_args()

    df, feats = load_features(None if args.loao else args.assets)
    feature_set = "no_quote" if args.no_quote else "all"
    feats = select_features(feats, feature_set)
    print(f"loaded {len(df):,} rows, {df['asset'].nunique()} assets, {len(feats)} features")

    run = Run(feature_set, QUICK_GRID if args.quick else GRID, args.tasks)
    t0 = time.time()
    if args.loao:
        held = args.assets or sorted(df["asset"].unique())
        if args.quick:
            held = held[:1]
        run_loao(df, feats, args.horizons, run, folds=args.loao_folds, held_out_assets=held,
                 strict=not args.loao_lenient)
    else:
        run_folds(df, feats, args.horizons, args.pipelines, run, final=args.final, quick=args.quick)
    print(f"\ntotal fit time {(time.time() - t0) / 60:.1f} min")

    preds, params, imp = run.frames()
    tag = (("_loao" if args.loao else "") + ("_noquote" if args.no_quote else "")
           + ("_final" if args.final else "") + ("_quick" if args.quick else ""))
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out_cols = ["asset", "ts", "H", "model", "pipeline", "fold", "feature_set",
                "y_true", "y_pred", "hv_true", "hv_prob"]
    for (pipe, H), g in preds.groupby(["pipeline", "H"]):
        name = f"{MODEL}_{pipe}_H{H}{tag.replace('_loao', '')}.parquet"
        g[out_cols].reset_index(drop=True).to_parquet(PRED_DIR / name, index=False)
    params.to_csv(TABLE_DIR / f"xgb_params{tag}.csv", index=False)
    if not imp.empty:
        imp.rename_axis("feature").to_csv(TABLE_DIR / f"xgb_importance{tag}.csv")
    summary = summarize(preds, df)
    summary.to_csv(TABLE_DIR / f"xgb_summary{tag}.csv", index=False)
    print("\n" + summary.round(4).to_string(index=False))
    print(f"\nwrote predictions to {PRED_DIR} and tables to {TABLE_DIR} (tag '{tag}')")


if __name__ == "__main__":
    main()

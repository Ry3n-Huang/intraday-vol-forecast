"""Figures for the XGBoost sections of the report (role E).

Reads the summary tables written by ``src/xgb_models.py`` and the leave-one-
asset-out prediction files, and writes two figures to ``outputs/figures``:

* ``fig_xgb_r2_by_pipeline.png`` -- R^2 vs the historical baseline by horizon
  for the three pipelines, XGBoost next to Lasso (Lasso numbers from D's
  Table 7.3; they are typed in below because the linear run writes no table).
* ``fig_loao_by_asset.png`` -- leave-one-asset-out at H = 30 by held-out stock:
  R^2 of the unseen-stock model against the seen-stock pooled model, and the
  mean forecast bias that explains the failures.

Run from the repository root: ``python src/xgb_figures.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eda import FIG_DIR, GRID, INK, INK2, SERIES, TABLE_DIR, setup_style  # noqa: E402

PRED_DIR = ROOT / "outputs" / "predictions"
PIPELINES = [("per_asset", "Per-asset"), ("pooled", "Pooled"), ("pooled_norm", "Pooled + asset norm.")]
HORIZONS = (5, 15, 30)

# Lasso R^2 vs baseline, CV folds 1-4, from docs/final_report.md Table 7.3 (D).
LASSO_R2 = {
    "per_asset": {5: 0.416, 15: 0.281, 30: 0.206},
    "pooled": {5: 0.370, 15: 0.137, 30: -0.013},
    "pooled_norm": {5: 0.415, 15: 0.282, 30: 0.218},
}


def fig_r2_by_pipeline(path: Path) -> None:
    xgb = pd.read_csv(TABLE_DIR / "xgb_summary.csv").set_index(["H", "pipeline"])["R2_vs_baseline"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    x = np.arange(len(PIPELINES))
    w = 0.38
    for ax, H in zip(axes, HORIZONS):
        lasso = [LASSO_R2[p][H] for p, _ in PIPELINES]
        trees = [xgb.loc[(H, p)] for p, _ in PIPELINES]
        ax.bar(x - w / 2, lasso, w, color=SERIES[0], label="Lasso")
        ax.bar(x + w / 2, trees, w, color=SERIES[1], label="XGBoost")
        for xi, (a, b) in enumerate(zip(lasso, trees)):
            ax.text(xi - w / 2, max(a, 0) + 0.008, f"{a:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
            ax.text(xi + w / 2, b + 0.008, f"{b:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"H = {H} min")
        ax.set_xticks(x)
        ax.set_xticklabels([lab.replace(" + ", "\n+ ") for _, lab in PIPELINES], fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("$R^2_{OOS}$ vs. historical-vol baseline")
    axes[0].set_ylim(-0.05, 0.52)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_loao_by_asset(path: Path, H: int = 30) -> None:
    tab = pd.read_csv(TABLE_DIR / "xgb_loao_by_asset.csv")
    tab = tab[tab["H"] == H].set_index("asset")
    pred = pd.read_parquet(PRED_DIR / f"xgb_loao_H{H}.parquet")
    pred = pred.dropna(subset=["y_pred"])
    bias = (pred["y_pred"] - pred["y_true"]).groupby(pred["asset"]).mean()
    level = pred.groupby("asset")["y_true"].mean()
    order = level.sort_values().index  # quietest stock first (drawn at the top)
    tab, bias, level = tab.loc[order], bias.loc[order], level.loc[order]
    y = np.arange(len(order))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True,
                             gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    ax.axvline(0, color=INK2, lw=0.8)
    ax.scatter(tab["R2_pooled_fold4"], y, marker="o", s=28, color=SERIES[0], label="Seen (pooled model, §7.3)", zorder=3)
    ax.scatter(tab["R2_loao"].clip(lower=-0.6), y, marker="D", s=24, color=SERIES[1], label="Unseen (leave-one-asset-out)", zorder=3)
    for yi, a, b in zip(y, tab["R2_pooled_fold4"], tab["R2_loao"]):
        ax.plot([max(b, -0.6), a], [yi, yi], color=GRID, lw=1.2, zorder=2)
        if b < -0.6:
            ax.annotate(f"{b:.1f}", (-0.6, yi), xytext=(7, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=8)
    ax.set_xlim(-0.65, 0.55)
    ax.set_xlabel("$R^2_{OOS}$ vs. baseline, June")
    ax.set_title(f"Unseen vs. seen stock, H = {H} min")
    ax.set_ylim(-0.8, len(order) + 0.4)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    ax.axvline(0, color=INK2, lw=0.8)
    colors = [SERIES[1] if abs(b) > 0.15 else "#bbbbbb" for b in bias]
    ax.barh(y, bias, color=colors, height=0.6)
    for yi, b, lv in zip(y, bias, level):
        ax.text(0.33, yi, f"{lv:.2f}", va="center", ha="left", fontsize=7, color=INK2)
    ax.text(0.33, len(order) - 0.45, "mean log RV", fontsize=7, color=INK2, ha="left", va="bottom")
    ax.set_xlim(-0.3, 0.45)
    ax.set_xlabel("Mean forecast error (log units), unseen model")
    ax.set_title("Mean forecast error, unseen model")
    ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.06, "Stocks ordered by mean June log RV, quietest at the top. Diamonds at the left edge are off-scale; "
             "their value is printed. Orange bars: |error| > 0.15.",
             fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_r2_by_pipeline(FIG_DIR / "fig_xgb_r2_by_pipeline.png")
    fig_loao_by_asset(FIG_DIR / "fig_loao_by_asset.png")
    print("wrote figures to", FIG_DIR)


if __name__ == "__main__":
    main()

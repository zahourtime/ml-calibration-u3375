"""Генерация графиков в строгой монохромно-синей палитре (UnioMind).

Палитра: прозрачный фон (под #000000 / #050608), белый #FFFFFF,
нейтральные серые (#8A9099, #5A606B) и один ледяной синий (#4A90D9 → #BFE3FF).
Различие серий задается насыщенностью и типом линии (сплошная / пунктир / точки).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics_calibration import (
    PlattScaler,
    auc_trapezoid,
    average_precision_scratch,
    classification_metrics,
    expected_calibration_error,
    pr_curve_scratch,
    reliability_bins,
    roc_curve_scratch,
)
from src.run_experiments import (
    RANDOM_STATE,
    load_german_credit,
    make_preprocessor,
)

OUT_DIR = ROOT / "report" / "fig_dark"

# Строгая монохромная палитра + один ледяной синий
WHITE = "#FFFFFF"
SOFT = "#C6CCD4"
GRAY = "#8A9099"
DIM = "#5A606B"
GRID = "#2A2F36"
ICE = "#BFE3FF"
BLUE = "#7AB8EC"
BLUE_MID = "#4A90D9"
BLUE_DARK = "#2B5B8C"


def setup_mono() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "regular",
            "axes.titlepad": 12,
            "axes.labelsize": 9.5,
            "text.color": WHITE,
            "axes.labelcolor": GRAY,
            "axes.edgecolor": "#2C323B",
            "axes.linewidth": 0.85,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.facecolor": (0, 0, 0, 0),
            "figure.facecolor": (0, 0, 0, 0),
            "savefig.facecolor": (0, 0, 0, 0),
            "axes.grid": True,
            "grid.color": GRID,
            "grid.alpha": 0.55,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.facecolor": "#050608",
            "legend.edgecolor": "#262B33",
            "legend.labelcolor": SOFT,
            "legend.framealpha": 0.9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.transparent": True,
        }
    )


def main() -> None:
    setup_mono()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))

    # 1. Manual example 1: ROC & PR
    m1 = res["manual_examples"]["manual_1_roc_pr"]
    y1 = np.array(m1["y"])
    s1 = np.array(m1["scores"])
    fpr, tpr, _ = roc_curve_scratch(y1, s1)
    prec, rec, _ = pr_curve_scratch(y1, s1)
    y1_i = np.concatenate([y1[y1 == 1], np.repeat(y1[y1 == 0], 4)])
    s1_i = np.concatenate([s1[y1 == 1], np.repeat(s1[y1 == 0], 4)])
    fpr_i, tpr_i, _ = roc_curve_scratch(y1_i, s1_i)
    prec_i, rec_i, _ = pr_curve_scratch(y1_i, s1_i)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"wspace": 0.26})
    axes[0].plot(fpr, tpr, "o-", lw=2.2, color=ICE, ms=4.5, label=f"50/50 (AUC = {auc_trapezoid(fpr, tpr):.2f})")
    axes[0].plot(fpr_i, tpr_i, "s--", lw=1.6, color=GRAY, ms=4, label=f"20/80 (AUC = {auc_trapezoid(fpr_i, tpr_i):.2f})")
    axes[0].plot([0, 1], [0, 1], ":", color=DIM, lw=0.9)
    axes[0].set_title("ROC-кривая")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=8.5, loc="lower right", frameon=True)

    axes[1].step(rec, prec, where="post", lw=2.2, color=ICE, label=f"50/50 (AP = {average_precision_scratch(y1, s1):.3f})")
    axes[1].step(rec_i, prec_i, where="post", lw=1.8, color=GRAY, linestyle="--", label=f"20/80 (AP = {average_precision_scratch(y1_i, s1_i):.3f})")
    axes[1].axhline(0.5, color=BLUE_MID, lw=0.8, ls=":", alpha=0.65)
    axes[1].axhline(0.2, color=DIM, lw=0.8, ls=":")
    axes[1].set_title("PR-кривая")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.0, 1.06)
    axes[1].legend(fontsize=8.5, loc="upper right", frameon=True)
    fig.savefig(OUT_DIR / "manual1_roc_pr.png")
    plt.close(fig)

    # 2. German Credit reliability & cost threshold
    Xg, yg, g_num, g_cat = load_german_credit()
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(Xg, yg, test_size=0.50, stratify=yg, random_state=RANDOM_STATE)
    X_cal, X_te, y_cal, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE)
    prep = make_preprocessor(g_num, g_cat, dense=True)
    X_tr_m, X_cal_m, X_te_m = prep.fit_transform(X_tr), prep.transform(X_cal), prep.transform(X_te)

    clfs = {
        "LogReg": LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_m, y_tr),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, random_state=RANDOM_STATE).fit(X_tr_m, y_tr),
        "GaussianNB": GaussianNB().fit(X_tr_m, y_tr),
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=True, gridspec_kw={"wspace": 0.16})
    cost_curves = {}
    for ax, (name, clf) in zip(axes, clfs.items()):
        s_cal = clf.predict_proba(X_cal_m)[:, 1]
        s_te = clf.predict_proba(X_te_m)[:, 1]
        l_cal = np.log(np.clip(s_cal, 1e-6, 1 - 1e-6) / (1 - np.clip(s_cal, 1e-6, 1 - 1e-6)))
        l_te = np.log(np.clip(s_te, 1e-6, 1 - 1e-6) / (1 - np.clip(s_te, 1e-6, 1 - 1e-6)))
        pl = PlattScaler(method="newton", l2_reg=1e-6, target_smoothing=True).fit(l_cal, y_cal)
        p_pl = pl.predict_proba(l_te)[:, 1]

        ax.plot([0, 1], [0, 1], ":", color=DIM, lw=0.9, label="Идеал")
        for lbl, arr, col, ls, mk in [
            ("До калибр.", s_te, GRAY, "--", "o"),
            ("Platt", p_pl, BLUE, "-", "s"),
        ]:
            bins = reliability_bins(y_te, arr, n_bins=8, strategy="quantile")
            ece_v, _ = expected_calibration_error(y_te, arr, n_bins=10, strategy="uniform")
            ax.plot([b["mean_pred"] for b in bins], [b["emp_freq"] for b in bins], linestyle=ls, marker=mk, lw=1.9, ms=4.5, color=col, label=f"{lbl} ({ece_v:.3f})")
        ax.set_title(name)
        ax.set_xlabel("Предсказанная вероятность")
        if name == "LogReg":
            ax.set_ylabel("Фактическая доля")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)

        if name in ("LogReg", "GaussianNB"):
            thrs = np.linspace(0.02, 0.90, 89)
            cost_curves[name] = (
                thrs,
                [classification_metrics(y_te, (s_te >= t).astype(int), 1.0, 5.0)["mean_cost"] for t in thrs],
                [classification_metrics(y_te, (p_pl >= t).astype(int), 1.0, 5.0)["mean_cost"] for t in thrs],
            )
    fig.savefig(OUT_DIR / "german_reliability.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True, gridspec_kw={"wspace": 0.18})
    for ax, name in zip(axes, ("LogReg", "GaussianNB")):
        thrs, c_raw, c_pl = cost_curves[name]
        ax.plot(thrs, c_raw, lw=1.7, ls="--", color=GRAY, label="До калибровки")
        ax.plot(thrs, c_pl, lw=2.2, color=ICE, label="После Platt")
        ax.axvline(1.0 / 6.0, color=BLUE_MID, ls="-", lw=1.3, alpha=0.9, label="t* = 1/6")
        ax.axvline(0.50, color=DIM, ls=":", lw=1.1, label="0.50")
        ax.set_title(name)
        ax.set_xlabel("Порог t")
        if name == "LogReg":
            ax.set_ylabel("Средние потери")
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    fig.savefig(OUT_DIR / "german_cost_threshold.png")
    plt.close(fig)

    # 3. Bank Marketing calibration size curve + Null selection bias
    bc = res["bank_marketing"]["cal_size_curve"]
    ll_raw_gnb = res["bank_marketing"]["gnb_raw"]["log_loss"]
    sb = res["german_credit"]["selection_bias"]["null_model_selection"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"wspace": 0.28})
    axes[0].plot(bc["sizes"], bc["platt_log_loss"], "o-", lw=2.2, ms=5, color=ICE, label="Platt")
    axes[0].plot(bc["sizes"], bc["iso_log_loss"], "s--", lw=1.8, ms=4.5, color=GRAY, label="Isotonic (PAV)")
    axes[0].set_xscale("log")
    axes[0].set_ylim(0.298, 0.376)
    axes[0].text(
        0.96, 0.56,
        f"GNB до: {ll_raw_gnb:.3f}\n(вне шкалы)",
        transform=axes[0].transAxes, ha="right", va="center", fontsize=8.3, color=SOFT,
        bbox=dict(boxstyle="round,pad=0.35", fc="#0A0C10", ec="#3A414C", lw=0.8),
    )
    axes[0].set_title("Bank Marketing: log-loss от n_cal")
    axes[0].set_xlabel("Размер выборки n_cal")
    axes[0].set_ylabel("Log-loss")
    axes[0].legend(fontsize=8.3, loc="upper right", frameon=True)

    axes[1].plot(sb["n_models"], sb["mean_max_auc"], "o-", lw=2.2, ms=5, color=BLUE, label="max AUC (шум, M моделей)")
    axes[1].axhline(0.50, color=DIM, ls="--", lw=1.3, label="Истинный AUC = 0.50")
    axes[1].set_xscale("log")
    axes[1].set_title("Смещение выбора модели (n = 100)")
    axes[1].set_xlabel("Число моделей M")
    axes[1].set_ylabel("Средний max AUC")
    axes[1].legend(fontsize=8.3, loc="upper left", frameon=True)
    fig.savefig(OUT_DIR / "bank_and_bias.png")
    plt.close(fig)

    # 4. Conformal APS vs HCC
    cs = res["conformal_romano2020"]["summary_alpha010"]
    sw = res["conformal_romano2020"]["alpha_sweep"]
    alphas = sw["alphas"]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), gridspec_kw={"wspace": 0.30})
    labels = ["HCC", "SC-APS", "SC-APS\n(u=0)", "CV+-APS"]
    keys = ["hcc", "aps", "aps_det", "cv_plus_aps"]
    xp = np.arange(len(keys))
    w = 0.24
    axes[0].bar(xp - w, [cs[k]["marginal_coverage"]["mean"] for k in keys], w, color=BLUE_DARK, edgecolor="#4676A6", lw=0.7, label="Маргинальное")
    axes[0].bar(xp, [cs[k]["cov_class_0"]["mean"] for k in keys], w, color=GRAY, alpha=0.65, label="Класс 0 (Good)")
    axes[0].bar(xp + w, [cs[k]["cov_class_1"]["mean"] for k in keys], w, color=ICE, label="Класс 1 (Bad)")
    axes[0].axhline(0.90, color=WHITE, ls="--", lw=1.0, alpha=0.7, label="Цель 0.90")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0.65, 1.04)
    axes[0].set_ylabel("Покрытие")
    axes[0].set_title("Покрытие (α = 0.10, 40 запусков)")
    axes[0].legend(fontsize=7.8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.20), frameon=True)

    axes[1].plot(alphas, sw["aps"]["mean_size"], "o-", lw=2.2, ms=5, color=ICE, label="SC-APS: |C(x)|")
    axes[1].plot(alphas, sw["hcc"]["mean_size"], "s--", lw=1.7, ms=4.5, color=GRAY, label="HCC: |C(x)|")
    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#2C323B")
    ax2.plot(alphas, sw["aps"]["ambiguous_rate"], "o:", lw=1.6, ms=4, color=BLUE_MID, label="Доля {|C|=2}")
    ax2.set_ylabel("Доля {|C|=2}", color=BLUE)
    ax2.tick_params(axis="y", colors=BLUE)
    axes[1].set_xlabel("Уровень ошибки α")
    axes[1].set_ylabel("Средний размер |C(x)|")
    axes[1].set_title("Размер множеств от α")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper right", frameon=True)
    fig.savefig(OUT_DIR / "conformal_aps_vs_hcc.png")
    plt.close(fig)

    print("Saved monochrome glacial-blue charts to", OUT_DIR)


if __name__ == "__main__":
    main()

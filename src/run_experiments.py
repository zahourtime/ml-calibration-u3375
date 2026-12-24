"""Полный воспроизводимый запуск экспериментов и генерация графиков для отчета.

Запуск из корня папки group_assignment:
    python3 src/run_experiments.py

Все случайные состояния фиксированы (RANDOM_STATE = 42).
Результаты пишутся в results/results.json, рисунки — в report/fig/*.png.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics_calibration import (
    AdaptiveConformalClassifier,
    IsotonicCalibrator,
    PlattScaler,
    aps_conformity_score,
    aps_prediction_set,
    auc_pairwise,
    auc_trapezoid,
    average_precision_scratch,
    brier_score_scratch,
    classification_metrics,
    cv_plus_aps_sets,
    evaluate_prediction_sets,
    expected_calibration_error,
    log_loss_scratch,
    optimal_cost_threshold,
    pr_curve_scratch,
    reliability_bins,
    roc_curve_scratch,
    stratified_kfold_indices,
    summary_stats,
    worst_slice_coverage,
)

RANDOM_STATE = 42
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "report" / "fig"


def setup_matplotlib() -> None:
    """Единый аккуратный стиль графиков для LaTeX-отчета."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------

def load_german_credit() -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """UCI Statlog (German Credit Data), n=1000, d=20. y=1 — плохой риск (Bad)."""
    col_names = [
        "checking", "duration", "credit_history", "purpose", "credit_amount",
        "savings", "employment", "installment_rate", "personal_status", "other_debtors",
        "residence_since", "property", "age", "other_installment", "housing",
        "existing_credits", "job", "num_dependents", "telephone", "foreign_worker",
        "target",
    ]
    df = pd.read_csv(DATA_DIR / "german.data", sep=r"\s+", header=None, names=col_names)
    # В исходном файле 1 = Good, 2 = Bad; переводим в 0 = Good, 1 = Bad (риск)
    y = (df["target"].to_numpy(dtype=int) == 2).astype(int)
    X = df.drop(columns=["target"])
    num_cols = [
        "duration", "credit_amount", "installment_rate",
        "residence_since", "age", "existing_credits", "num_dependents",
    ]
    cat_cols = [c for c in X.columns if c not in num_cols]
    return X, y, num_cols, cat_cols


def load_bank_marketing() -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """UCI Bank Marketing (bank-full.csv), без утечки признака duration."""
    df = pd.read_csv(DATA_DIR / "bank-full.csv", sep=";")
    y = (df["y"].to_numpy() == "yes").astype(int)
    # Удаляем duration: длительность звонка известна только после его завершения
    X = df.drop(columns=["y", "duration"])
    num_cols = ["age", "balance", "day", "campaign", "pdays", "previous"]
    cat_cols = [c for c in X.columns if c not in num_cols]
    return X, y, num_cols, cat_cols


def make_preprocessor(num_cols: list[str], cat_cols: list[str], dense: bool = False) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), cat_cols),
        ]
    )


# ---------------------------------------------------------------------------
# 1. Проверка трех ручных примеров и юнит-проверки эквивалентности
# ---------------------------------------------------------------------------

def verify_manual_examples() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # Проверка эквивалентности APS: y in S(x, u; p, tau) <=> E(x, y, u; p) <= tau
    rng = np.random.default_rng(123)
    eq_checks = 0
    eq_mismatches = 0
    for _ in range(200):
        raw = rng.dirichlet(np.array([2.0, 1.0, 0.5]))
        u = float(rng.uniform(0.0, 1.0))
        y = int(rng.integers(0, 3))
        tau = float(rng.uniform(0.0, 1.0))
        e = aps_conformity_score(raw, y, u=u, rng=None)
        s = aps_prediction_set(raw, tau, u=u, rng=None)
        if abs(e - tau) > 1e-12:
            eq_checks += 1
            if (y in s) != (e <= tau):
                eq_mismatches += 1
    assert eq_mismatches == 0, f"APS equivalence failed: {eq_mismatches}"
    out["aps_equivalence_checked"] = eq_checks

    # --- Ручной пример 1: ROC и PR на 8 синтетических объектах + сдвиг доли классов ---
    y1 = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    s1 = np.array([0.92, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.10])
    fpr, tpr, thr_roc = roc_curve_scratch(y1, s1)
    prec, rec, thr_pr = pr_curve_scratch(y1, s1)

    auc_trap = auc_trapezoid(fpr, tpr)
    auc_pair = auc_pairwise(y1, s1)
    auc_sk = float(roc_auc_score(y1, s1))
    pr_trap = auc_trapezoid(rec, prec)
    ap_sc = average_precision_scratch(y1, s1)
    ap_sk = float(average_precision_score(y1, s1))

    assert np.isclose(auc_trap, auc_pair, atol=1e-12)
    assert np.isclose(auc_trap, auc_sk, atol=1e-12)
    assert np.isclose(ap_sc, ap_sk, atol=1e-12)

    # Демонстрация дисбаланса: дублируем каждый отрицательный объект 4 раза (доля положительных: 4/20 = 0.20)
    y1_imb = np.concatenate([y1[y1 == 1], np.repeat(y1[y1 == 0], 4)])
    s1_imb = np.concatenate([s1[y1 == 1], np.repeat(s1[y1 == 0], 4)])
    fpr_i, tpr_i, _ = roc_curve_scratch(y1_imb, s1_imb)
    prec_i, rec_i, _ = pr_curve_scratch(y1_imb, s1_imb)

    # Метрики при пороге 0.50 vs оптимальном пороге 1/6 (c_FP=1, c_FN=5)
    m_05 = classification_metrics(y1, (s1 >= 0.50).astype(int), cost_fp=1.0, cost_fn=5.0)
    t_opt = optimal_cost_threshold(1.0, 5.0)
    m_opt = classification_metrics(y1, (s1 >= t_opt).astype(int), cost_fp=1.0, cost_fn=5.0)

    out["manual_1_roc_pr"] = {
        "y": y1.tolist(),
        "scores": s1.tolist(),
        "fpr": [round(float(x), 4) for x in fpr],
        "tpr": [round(float(x), 4) for x in tpr],
        "thr_roc": [None if np.isinf(x) else float(x) for x in thr_roc],
        "precision": [round(float(x), 4) for x in prec],
        "recall": [round(float(x), 4) for x in rec],
        "thr_pr": [float(x) for x in thr_pr],
        "auc_trapezoid": auc_trap,
        "auc_pairwise": auc_pair,
        "auc_sklearn": auc_sk,
        "pr_auc_trapezoid": pr_trap,
        "ap_scratch": ap_sc,
        "ap_sklearn": ap_sk,
        "imbalanced_prev": float(np.mean(y1_imb)),
        "imbalanced_roc_auc": auc_trapezoid(fpr_i, tpr_i),
        "imbalanced_ap": average_precision_scratch(y1_imb, s1_imb),
        "imbalanced_prec_at_055": float(
            np.sum((y1_imb == 1) & (s1_imb >= 0.55)) / np.sum(s1_imb >= 0.55)
        ),
        "balanced_prec_at_055": float(
            np.sum((y1 == 1) & (s1 >= 0.55)) / np.sum(s1 >= 0.55)
        ),
        "metrics_t050": m_05,
        "metrics_t_opt_1_6": m_opt,
    }

    # График ручного примера 1
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    axes[0].plot(fpr, tpr, "o-", lw=2, color="#1D4ED8", label=f"Баланс 50/50 (AUC={auc_trap:.2f})")
    axes[0].plot(fpr_i, tpr_i, "s--", lw=1.5, color="#DC2626", alpha=0.8, label=f"Дисбаланс 20/80 (AUC={auc_trapezoid(fpr_i, tpr_i):.2f})")
    axes[0].plot([0, 1], [0, 1], ":", color="gray", lw=1)
    axes[0].set_title("ROC-кривая (пример 1)")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR (Recall)")
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].step(rec, prec, where="post", lw=2, color="#1D4ED8", label=f"Баланс 50/50 (AP={ap_sc:.3f})")
    axes[1].step(rec_i, prec_i, where="post", lw=1.8, color="#DC2626", linestyle="--", label=f"Дисбаланс 20/80 (AP={average_precision_scratch(y1_imb, s1_imb):.3f})")
    axes[1].axhline(0.5, color="#1D4ED8", lw=0.8, ls=":")
    axes[1].axhline(0.2, color="#DC2626", lw=0.8, ls=":")
    axes[1].set_title("PR-кривая при сдвиге доли классов")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.savefig(FIG_DIR / "manual1_roc_pr.png")
    plt.close(fig)

    # --- Ручной пример 2: Калибровка Платта (1 итерация GD и Ньютона) на n=6 ---
    z2 = np.array([-2.0, -1.0, 0.0, 1.0, 1.0, 2.0])
    y2 = np.array([0, 0, 1, 0, 1, 1])

    platt_gd = PlattScaler(
        method="gd", lr=1.0, max_iter=5, l2_reg=0.0, target_smoothing=False, init_params=(0.0, 0.0)
    ).fit(z2, y2)
    platt_nt = PlattScaler(
        method="newton", max_iter=20, l2_reg=0.0, target_smoothing=False, init_params=(0.0, 0.0)
    ).fit(z2, y2)
    # Сверка оптимума с LogisticRegression без регуляризации (очень большое C)
    lr_ref = LogisticRegression(C=1e9, tol=1e-12, max_iter=1000).fit(z2.reshape(-1, 1), y2)
    a_sk = float(lr_ref.coef_[0, 0])
    b_sk = float(lr_ref.intercept_[0])
    assert abs(platt_nt.a_ - a_sk) < 1e-4 and abs(platt_nt.b_ - b_sk) < 1e-4

    # Также посчитаем со сглаживанием Платта (1999)
    platt_sm = PlattScaler(
        method="newton", max_iter=30, l2_reg=0.0, target_smoothing=True, init_params=(0.0, 0.0)
    ).fit(z2, y2)

    out["manual_2_platt"] = {
        "z": z2.tolist(),
        "y": y2.tolist(),
        "gd_lr1_iter0": platt_gd.history_[0],
        "gd_lr1_iter1": platt_gd.history_[1],
        "newton_history": platt_nt.history_[:6],
        "newton_final": {"a": platt_nt.a_, "b": platt_nt.b_},
        "sklearn_ref": {"a": a_sk, "b": b_sk},
        "platt_smoothed_final": {"a": platt_sm.a_, "b": platt_sm.b_},
        "probs_after_1_newton": [
            float(1.0 / (1.0 + np.exp(-(platt_nt.history_[1]["a"] * zi + platt_nt.history_[1]["b"]))))
            for zi in z2
        ],
    }

    # --- Ручной пример 3: Ручная 3-фолдовая стратифицированная CV на n=6 ---
    x3 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y3 = np.array([0, 0, 1, 0, 1, 1])
    folds3 = [
        (np.array([1, 2, 4, 5]), np.array([0, 3])),  # val: {1, 4} -> y={0,0} — нет, делаем стратиф.
    ]
    # Стратифицированные фолды: в каждом один 0 и одна 1
    folds3 = [
        (np.array([1, 2, 3, 5]), np.array([0, 4])),  # Fold 1 val: i=1 (x=1,y=0), i=5 (x=5,y=1)
        (np.array([0, 3, 4, 5]), np.array([1, 2])),  # Fold 2 val: i=2 (x=2,y=0), i=3 (x=3,y=1)
        (np.array([0, 1, 2, 4]), np.array([3, 5])),  # Fold 3 val: i=4 (x=4,y=0), i=6 (x=6,y=1)
    ]
    candidates = [1.5, 2.5, 3.5, 4.5]
    fold_details = []
    for f_idx, (tr, va) in enumerate(folds3, start=1):
        tr_accs = {}
        va_accs = {}
        for t in candidates:
            tr_accs[str(t)] = float(np.mean((x3[tr] > t).astype(int) == y3[tr]))
            va_accs[str(t)] = float(np.mean((x3[va] > t).astype(int) == y3[va]))
        # Выбор наименьшего порога среди лучших на train
        best_t = max(candidates, key=lambda t: (tr_accs[str(t)], -t))
        fold_details.append(
            {
                "fold": f_idx,
                "train_idx_1based": (tr + 1).tolist(),
                "val_idx_1based": (va + 1).tolist(),
                "train_acc": tr_accs,
                "val_acc": va_accs,
                "selected_t": best_t,
                "selected_train_acc": tr_accs[str(best_t)],
                "selected_val_acc": va_accs[str(best_t)],
            }
        )
    # Средняя CV-оценка по каждому фиксированному порогу
    fixed_cv = {
        str(t): float(np.mean([fd["val_acc"][str(t)] for fd in fold_details]))
        for t in candidates
    }
    best_fixed_t = max(candidates, key=lambda t: (fixed_cv[str(t)], -t))
    naive_best_score = fixed_cv[str(best_fixed_t)]
    nested_score = float(np.mean([fd["selected_val_acc"] for fd in fold_details]))
    out["manual_3_cv"] = {
        "x": x3.tolist(),
        "y": y3.tolist(),
        "candidates": candidates,
        "folds": fold_details,
        "fixed_cv_accuracy": fixed_cv,
        "best_fixed_t": best_fixed_t,
        "naive_best_cv": naive_best_score,
        "nested_cv_acc": nested_score,
        "optimism_gap": naive_best_score - nested_score,
    }

    return out


# ---------------------------------------------------------------------------
# 2. Сверка реализаций с scikit-learn
# ---------------------------------------------------------------------------

def verify_against_sklearn(X_df: pd.DataFrame, y: np.ndarray, num_cols: list[str], cat_cols: list[str]) -> dict[str, Any]:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_df, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    pipe = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols)),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_tr, y_tr)
    p_te = pipe.predict_proba(X_te)[:, 1]
    y_pred = (p_te >= 0.5).astype(int)

    fpr_s, tpr_s, _ = roc_curve_scratch(y_te, p_te)
    fpr_k, tpr_k, _ = roc_curve(y_te, p_te)
    ap_s = average_precision_scratch(y_te, p_te)
    ap_k = float(average_precision_score(y_te, p_te))
    ll_s = log_loss_scratch(y_te, p_te)
    ll_k = float(log_loss(y_te, p_te))
    br_s = brier_score_scratch(y_te, p_te)
    br_k = float(brier_score_loss(y_te, p_te))
    auc_s_trap = auc_trapezoid(fpr_s, tpr_s)
    auc_s_pair = auc_pairwise(y_te, p_te)
    auc_k = float(roc_auc_score(y_te, p_te))

    # Проверка изотонической регрессии (PAV) на реальных вероятностях
    iso_s = IsotonicCalibrator().fit(p_te[:150], y_te[:150])
    iso_k = IsotonicRegression(out_of_bounds="clip").fit(p_te[:150], y_te[:150])
    p_iso_s = iso_s.predict_proba(p_te[150:])[:, 1]
    p_iso_k = iso_k.predict(p_te[150:])
    iso_max_diff = float(np.max(np.abs(p_iso_s - p_iso_k)))

    # Проверка калибровки Платта (без сглаживания vs LogisticRegression(C=1e9))
    logits_cal = np.log(np.clip(p_te[:150], 1e-6, 1 - 1e-6) / (1 - np.clip(p_te[:150], 1e-6, 1 - 1e-6)))
    logits_eval = np.log(np.clip(p_te[150:], 1e-6, 1 - 1e-6) / (1 - np.clip(p_te[150:], 1e-6, 1 - 1e-6)))
    pl_s = PlattScaler(method="newton", l2_reg=0.0, target_smoothing=False).fit(logits_cal, y_te[:150])
    pl_k = LogisticRegression(C=1e9, tol=1e-12, max_iter=1000).fit(logits_cal.reshape(-1, 1), y_te[:150])
    p_pl_s = pl_s.predict_proba(logits_eval)[:, 1]
    p_pl_k = pl_k.predict_proba(logits_eval.reshape(-1, 1))[:, 1]
    platt_max_diff = float(np.max(np.abs(p_pl_s - p_pl_k)))

    # Сравнение времени выполнения калибраторов (100 повторов)
    scores_bench = logits_cal
    y_bench = y_te[:150]
    t0 = time.perf_counter()
    for _ in range(100):
        PlattScaler(method="newton", l2_reg=1e-6, target_smoothing=True).fit(scores_bench, y_bench)
    t_platt_s = (time.perf_counter() - t0) / 100.0

    t0 = time.perf_counter()
    for _ in range(100):
        LogisticRegression(C=1e6, max_iter=500).fit(scores_bench.reshape(-1, 1), y_bench)
    t_platt_k = (time.perf_counter() - t0) / 100.0

    t0 = time.perf_counter()
    for _ in range(100):
        IsotonicCalibrator().fit(p_te[:150], y_bench)
    t_iso_s = (time.perf_counter() - t0) / 100.0

    t0 = time.perf_counter()
    for _ in range(100):
        IsotonicRegression(out_of_bounds="clip").fit(p_te[:150], y_bench)
    t_iso_k = (time.perf_counter() - t0) / 100.0

    return {
        "roc_auc_scratch_trap": auc_s_trap,
        "roc_auc_scratch_pair": auc_s_pair,
        "roc_auc_sklearn": auc_k,
        "roc_auc_max_diff": max(abs(auc_s_trap - auc_k), abs(auc_s_pair - auc_k)),
        "ap_scratch": ap_s,
        "ap_sklearn": ap_k,
        "ap_diff": abs(ap_s - ap_k),
        "log_loss_scratch": ll_s,
        "log_loss_sklearn": ll_k,
        "log_loss_diff": abs(ll_s - ll_k),
        "brier_scratch": br_s,
        "brier_sklearn": br_k,
        "brier_diff": abs(br_s - br_k),
        "isotonic_max_diff": iso_max_diff,
        "platt_vs_logreg_max_diff": platt_max_diff,
        "time_platt_scratch_ms": t_platt_s * 1000.0,
        "time_platt_sklearn_ms": t_platt_k * 1000.0,
        "time_iso_scratch_ms": t_iso_s * 1000.0,
        "time_iso_sklearn_ms": t_iso_k * 1000.0,
        "sample_metrics_t05": classification_metrics(y_te, y_pred, cost_fp=1.0, cost_fn=5.0),
    }


# ---------------------------------------------------------------------------
# 3. Основной эксперимент на UCI German Credit
# ---------------------------------------------------------------------------

def run_german_credit_experiments(
    X_df: pd.DataFrame, y: np.ndarray, num_cols: list[str], cat_cols: list[str]
) -> dict[str, Any]:
    results: dict[str, Any] = {
        "n": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "pos_rate": float(np.mean(y)),
        "n_raw_features": int(X_df.shape[1]),
        "n_num": len(num_cols),
        "n_cat": len(cat_cols),
    }

    # Фиксированное разбиение: 50% train, 25% cal, 25% test (для честной калибровки и порогов)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_df, y, test_size=0.50, stratify=y, random_state=RANDOM_STATE
    )
    X_cal, X_te, y_cal, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE
    )
    prep = make_preprocessor(num_cols, cat_cols, dense=True)
    X_tr_m = prep.fit_transform(X_tr)
    X_cal_m = prep.transform(X_cal)
    X_te_m = prep.transform(X_te)
    results["split_sizes"] = {"train": int(len(y_tr)), "cal": int(len(y_cal)), "test": int(len(y_te))}
    results["n_encoded_features"] = int(X_tr_m.shape[1])

    models = {
        "LogReg": LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=4, random_state=RANDOM_STATE
        ),
        "GaussianNB": GaussianNB(),
        "RBF-SVC": SVC(C=1.0, random_state=RANDOM_STATE),
    }

    model_summary: dict[str, Any] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    pr_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    rel_data: dict[str, dict[str, np.ndarray]] = {}
    cost_curves: dict[str, Any] = {}

    # Для SVC raw decision_function переводим через Platt; для остальных — predict_proba
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_tr_m, y_tr)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        if hasattr(clf, "predict_proba"):
            s_cal = clf.predict_proba(X_cal_m)[:, 1]
            s_te = clf.predict_proba(X_te_m)[:, 1]
            # Для Платта используем логиты (кроме SVC, у которого уже margin)
            p_cal_clip = np.clip(s_cal, 1e-6, 1.0 - 1e-6)
            p_te_clip = np.clip(s_te, 1e-6, 1.0 - 1e-6)
            l_cal = np.log(p_cal_clip / (1.0 - p_cal_clip))
            l_te = np.log(p_te_clip / (1.0 - p_te_clip))
        else:
            l_cal = clf.decision_function(X_cal_m)
            l_te = clf.decision_function(X_te_m)
            # Для "сырой" вероятности SVC нормализуем некалиброванным сигмоидом (просто для сравнения)
            s_cal = 1.0 / (1.0 + np.exp(-l_cal))
            s_te = 1.0 / (1.0 + np.exp(-l_te))

        platt = PlattScaler(method="newton", l2_reg=1e-6, target_smoothing=True).fit(l_cal, y_cal)
        p_platt_te = platt.predict_proba(l_te)[:, 1]

        iso = IsotonicCalibrator().fit(s_cal, y_cal)
        p_iso_te = iso.predict_proba(s_te)[:, 1]

        # Сверка со sklearn CalibratedClassifierCV (cv="prefit" устарел в sklearn>=1.6, используем FrozenEstimator)
        from sklearn.frozen import FrozenEstimator

        t0 = time.perf_counter()
        sk_platt = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(X_cal_m, y_cal)
        p_sk_platt = sk_platt.predict_proba(X_te_m)[:, 1]
        sk_platt_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        sk_iso = CalibratedClassifierCV(FrozenEstimator(clf), method="isotonic").fit(X_cal_m, y_cal)
        p_sk_iso = sk_iso.predict_proba(X_te_m)[:, 1]
        sk_iso_ms = (time.perf_counter() - t0) * 1000.0

        fpr, tpr, _ = roc_curve_scratch(y_te, s_te)
        prec, rec, _ = pr_curve_scratch(y_te, s_te)
        auc_val = auc_trapezoid(fpr, tpr)
        ap_val = average_precision_scratch(y_te, s_te)
        roc_data[name] = (fpr, tpr, auc_val)
        pr_data[name] = (prec, rec, ap_val)

        # Метрики калибровки для raw / Platt / Isotonic
        def cal_pack(probs: np.ndarray) -> dict[str, float]:
            ece_u, mce_u = expected_calibration_error(y_te, probs, n_bins=10, strategy="uniform")
            ece_q, _ = expected_calibration_error(y_te, probs, n_bins=8, strategy="quantile")
            m_05 = classification_metrics(y_te, (probs >= 0.5).astype(int), cost_fp=1.0, cost_fn=5.0)
            m_opt = classification_metrics(y_te, (probs >= 1.0 / 6.0).astype(int), cost_fp=1.0, cost_fn=5.0)
            return {
                "log_loss": log_loss_scratch(y_te, probs),
                "brier": brier_score_scratch(y_te, probs),
                "ece_uniform10": ece_u,
                "mce_uniform10": mce_u,
                "ece_quantile8": ece_q,
                "roc_auc": auc_pairwise(y_te, probs),
                "ap": average_precision_scratch(y_te, probs),
                "cost_t05": m_05["mean_cost"],
                "cost_t_opt": m_opt["mean_cost"],
                "f1_t05": m_05["f1"],
                "f1_t_opt": m_opt["f1"],
                "recall_t_opt": m_opt["recall"],
                "fpr_t_opt": m_opt["fpr"],
            }

        model_summary[name] = {
            "fit_ms": fit_ms,
            "sk_platt_ms": sk_platt_ms,
            "sk_iso_ms": sk_iso_ms,
            "platt_params": {"a": platt.a_, "b": platt.b_},
            "raw": cal_pack(s_te),
            "platt_scratch": cal_pack(p_platt_te),
            "platt_sklearn": cal_pack(p_sk_platt),
            "isotonic_scratch": cal_pack(p_iso_te),
            "isotonic_sklearn": cal_pack(p_sk_iso),
        }

        if name in ("LogReg", "GaussianNB", "RandomForest"):
            rel_data[name] = {
                "raw": s_te,
                "platt": p_platt_te,
                "isotonic": p_iso_te,
            }

        if name in ("LogReg", "GaussianNB"):
            thrs = np.linspace(0.02, 0.90, 89)
            c_raw = [classification_metrics(y_te, (s_te >= t).astype(int), 1.0, 5.0)["mean_cost"] for t in thrs]
            c_pl = [classification_metrics(y_te, (p_platt_te >= t).astype(int), 1.0, 5.0)["mean_cost"] for t in thrs]
            best_idx_raw = int(np.argmin(c_raw))
            best_idx_pl = int(np.argmin(c_pl))
            cost_curves[name] = {
                "thrs": thrs,
                "raw": c_raw,
                "platt": c_pl,
                "best_t_raw": float(thrs[best_idx_raw]),
                "min_cost_raw": float(c_raw[best_idx_raw]),
                "best_t_platt": float(thrs[best_idx_pl]),
                "min_cost_platt": float(c_pl[best_idx_pl]),
            }

    results["models"] = model_summary
    results["cost_best_points"] = {
        k: {m: v[m] for m in ("best_t_raw", "min_cost_raw", "best_t_platt", "min_cost_platt")}
        for k, v in cost_curves.items()
    }

    # --- График 1: ROC и PR на German Credit ---
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    colors = {"LogReg": "#1D4ED8", "RandomForest": "#059669", "GaussianNB": "#DC2626", "RBF-SVC": "#7C3AED"}
    for name in ("LogReg", "RandomForest", "RBF-SVC", "GaussianNB"):
        fpr, tpr, a = roc_data[name]
        axes[0].plot(fpr, tpr, lw=1.9, color=colors[name], label=f"{name} (AUC={a:.3f})")
        prec, rec, ap = pr_data[name]
        axes[1].step(rec, prec, where="post", lw=1.8, color=colors[name], label=f"{name} (AP={ap:.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color="gray", lw=1)
    axes[0].set_title("ROC-кривые (German Credit, тест n=250)")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR (Recall)")
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].axhline(float(np.mean(y_te)), color="gray", ls=":", lw=1, label=f"База = {np.mean(y_te):.2f}")
    axes[1].set_title("PR-кривые (German Credit, тест n=250)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.2, 1.05)
    axes[1].legend(fontsize=8.3, loc="upper right")
    fig.savefig(FIG_DIR / "german_roc_pr.png")
    plt.close(fig)

    # --- График 2: Reliability diagrams (до и после калибровки) ---
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), sharey=True)
    for ax, name in zip(axes, ("LogReg", "RandomForest", "GaussianNB")):
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Идеал")
        for label, key, col, mk in [
            ("До калибр.", "raw", "#DC2626", "o"),
            ("Platt", "platt", "#1D4ED8", "s"),
            ("Isotonic", "isotonic", "#059669", "^"),
        ]:
            bins = reliability_bins(y_te, rel_data[name][key], n_bins=8, strategy="quantile")
            xs = [b["mean_pred"] for b in bins]
            ys = [b["emp_freq"] for b in bins]
            ece_v, _ = expected_calibration_error(y_te, rel_data[name][key], n_bins=10, strategy="uniform")
            ax.plot(xs, ys, f"{mk}-", lw=1.6, ms=4.5, color=col, label=f"{label} (ECE={ece_v:.3f})")
        ax.set_title(name)
        ax.set_xlabel("Средняя предсказанная вероятность")
        if name == "LogReg":
            ax.set_ylabel("Фактическая доля класса 1")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7.6, loc="upper left")
    fig.suptitle("Диаграммы надежности на German Credit (8 квантильных бинов; в легенде ECE при 10 равноширинных бинах)", y=1.03, fontsize=10.5)
    fig.savefig(FIG_DIR / "german_reliability.png")
    plt.close(fig)

    # --- График 3: Средняя цена ошибки от порога (c_FP=1, c_FN=5) ---
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, name in zip(axes, ("LogReg", "GaussianNB")):
        cc = cost_curves[name]
        ax.plot(cc["thrs"], cc["raw"], lw=1.9, color="#DC2626", label="До калибровки")
        ax.plot(cc["thrs"], cc["platt"], lw=1.9, color="#1D4ED8", label="После Platt")
        ax.axvline(1.0 / 6.0, color="#059669", ls="--", lw=1.5, label="Теор. порог t* = 1/6 ≈ 0.167")
        ax.axvline(0.5, color="gray", ls=":", lw=1.2, label="Стандартный порог 0.50")
        ax.set_title(f"{name}: потери при c_FN=5, c_FP=1")
        ax.set_xlabel("Порог классификации t")
        if name == "LogReg":
            ax.set_ylabel("Средняя стоимость на объект")
        ax.legend(fontsize=8.0, loc="upper left")
    fig.savefig(FIG_DIR / "german_cost_threshold.png")
    plt.close(fig)

    # --- Влияние гиперпараметра: число бинов для ECE (LogReg, GaussianNB, RF) ---
    bin_grid = [5, 8, 10, 15, 20, 30]
    ece_vs_bins: dict[str, list[float]] = {}
    for name in ("LogReg", "RandomForest", "GaussianNB"):
        ece_vs_bins[f"{name}_raw"] = [
            expected_calibration_error(y_te, rel_data[name]["raw"], n_bins=b, strategy="uniform")[0]
            for b in bin_grid
        ]
        ece_vs_bins[f"{name}_platt"] = [
            expected_calibration_error(y_te, rel_data[name]["platt"], n_bins=b, strategy="uniform")[0]
            for b in bin_grid
        ]
    results["ece_vs_bins"] = {"bins": bin_grid, "values": ece_vs_bins}

    # --- Nested CV vs не-вложенная CV (смещение выбора гиперпараметра, 20 повторов) ---
    # Ищем лучший C в LogReg на маленькой подвыборке (n=250 из German Credit) и на полном n=1000
    c_grid = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 20.0, 100.0]
    cv_bias_out: dict[str, Any] = {}
    for label, sub_n in [("n_250", 250), ("n_1000", 1000)]:
        naive_scores, nested_scores, best_cs = [], [], []
        n_reps = 15
        for rep in range(n_reps):
            if sub_n < len(y):
                X_sub, _, y_sub, _ = train_test_split(
                    X_df, y, train_size=sub_n, stratify=y, random_state=RANDOM_STATE + rep
                )
            else:
                X_sub, y_sub = X_df, y
            outer = stratified_kfold_indices(y_sub, n_splits=5, random_state=RANDOM_STATE + 100 + rep)

            # Не-вложенная 5-fold CV (выбираем максимум ROC-AUC по сетке c_grid)
            mean_by_c = []
            for c_val in c_grid:
                fold_aucs = []
                for tr, va in outer:
                    p = Pipeline([
                        ("prep", make_preprocessor(num_cols, cat_cols)),
                        ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=RANDOM_STATE)),
                    ])
                    p.fit(X_sub.iloc[tr], y_sub[tr])
                    fold_aucs.append(auc_pairwise(y_sub[va], p.predict_proba(X_sub.iloc[va])[:, 1]))
                mean_by_c.append(float(np.mean(fold_aucs)))
            best_idx = int(np.argmax(mean_by_c))
            naive_scores.append(mean_by_c[best_idx])
            best_cs.append(c_grid[best_idx])

            # Вложенная 5x3 CV
            outer_aucs = []
            for tr, va in outer:
                inner = stratified_kfold_indices(y_sub[tr], n_splits=3, random_state=RANDOM_STATE + 200 + rep)
                inner_best_c, inner_best_auc = c_grid[0], -1.0
                for c_val in c_grid:
                    i_aucs = []
                    for itr, iva in inner:
                        p = Pipeline([
                            ("prep", make_preprocessor(num_cols, cat_cols)),
                            ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=RANDOM_STATE)),
                        ])
                        p.fit(X_sub.iloc[tr[itr]], y_sub[tr[itr]])
                        i_aucs.append(auc_pairwise(y_sub[tr[iva]], p.predict_proba(X_sub.iloc[tr[iva]])[:, 1]))
                    m_i = float(np.mean(i_aucs))
                    if m_i > inner_best_auc:
                        inner_best_auc = m_i
                        inner_best_c = c_val
                p_out = Pipeline([
                    ("prep", make_preprocessor(num_cols, cat_cols)),
                    ("clf", LogisticRegression(C=inner_best_c, max_iter=1000, random_state=RANDOM_STATE)),
                ])
                p_out.fit(X_sub.iloc[tr], y_sub[tr])
                outer_aucs.append(auc_pairwise(y_sub[va], p_out.predict_proba(X_sub.iloc[va])[:, 1]))
            nested_scores.append(float(np.mean(outer_aucs)))

        cv_bias_out[label] = {
            "naive_cv": summary_stats(naive_scores),
            "nested_cv": summary_stats(nested_scores),
            "bias_mean": float(np.mean(np.array(naive_scores) - np.array(nested_scores))),
            "naive_values": naive_scores,
            "nested_values": nested_scores,
        }

    # --- Исследование гиперпараметра: перебор большого числа случайных моделей (Varma & Simon / Cawley & Talbot) ---
    # 500 случайных скоров на фиксированной малой выборке n=100 (истинный AUC=0.50), ищем max по CV!
    rng_b = np.random.default_rng(RANDOM_STATE)
    n_null = 100
    y_null = np.array([0] * 50 + [1] * 50)
    m_grid = [1, 5, 20, 50, 100, 250, 500]
    null_bias_means = []
    for m_models in m_grid:
        max_aucs = []
        for _ in range(100):
            s_rand = rng_b.normal(size=(m_models, n_null))
            aucs = [auc_pairwise(y_null, s_rand[k]) for k in range(m_models)]
            max_aucs.append(max(aucs))
        null_bias_means.append(float(np.mean(max_aucs)))
    cv_bias_out["null_model_selection"] = {"n_models": m_grid, "mean_max_auc": null_bias_means}
    results["selection_bias"] = cv_bias_out

    # График смещения отбора + ECE vs n_bins
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].plot(m_grid, null_bias_means, "o-", lw=2, color="#DC2626", label="Макс. AUC среди M шумовых моделей")
    axes[0].axhline(0.5, color="#059669", ls="--", lw=1.5, label="Истинный AUC = 0.50")
    axes[0].set_xscale("log")
    axes[0].set_title("Смещение выбора лучшей модели (n=100)")
    axes[0].set_xlabel("Число перебираемых моделей M (лог-шкала)")
    axes[0].set_ylabel("Средний наблюдаемый max AUC")
    axes[0].legend(fontsize=8.2, loc="upper left")

    for name, col, ls in [
        ("LogReg_raw", "#1D4ED8", "-"),
        ("RandomForest_raw", "#059669", "-"),
        ("GaussianNB_raw", "#DC2626", "-"),
        ("GaussianNB_platt", "#DC2626", "--"),
    ]:
        lbl = name.replace("_raw", " (до)").replace("_platt", " (Platt)")
        axes[1].plot(bin_grid, ece_vs_bins[name], marker="o", ms=4, ls=ls, color=col, lw=1.7, label=lbl)
    axes[1].set_title("Зависимость ECE от числа бинов (тест n=250)")
    axes[1].set_xlabel("Число бинов B")
    axes[1].set_ylabel("ECE")
    axes[1].legend(fontsize=8.0, loc="center right")
    fig.savefig(FIG_DIR / "selection_bias_and_ece_bins.png")
    plt.close(fig)

    return results


# ---------------------------------------------------------------------------
# 4. Второй датасет: UCI Bank Marketing (дисбаланс 11.7%, эффект размера cal)
# ---------------------------------------------------------------------------

def run_bank_marketing_experiments(
    X_df: pd.DataFrame, y: np.ndarray, num_cols: list[str], cat_cols: list[str]
) -> dict[str, Any]:
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_df, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_cal_full, X_te, y_cal_full, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE
    )
    prep = make_preprocessor(num_cols, cat_cols)
    X_tr_m = prep.fit_transform(X_tr)
    X_cal_m = prep.transform(X_cal_full)
    X_te_m = prep.transform(X_te)

    # GaussianNB — классический пример плохо калиброванных вероятностей!
    gnb = GaussianNB()
    # Переводим sparse в dense только для GaussianNB
    X_tr_d = X_tr_m.toarray() if hasattr(X_tr_m, "toarray") else X_tr_m
    X_cal_d = X_cal_m.toarray() if hasattr(X_cal_m, "toarray") else X_cal_m
    X_te_d = X_te_m.toarray() if hasattr(X_te_m, "toarray") else X_te_m
    gnb.fit(X_tr_d, y_tr)
    s_cal_gnb = gnb.predict_proba(X_cal_d)[:, 1]
    s_te_gnb = gnb.predict_proba(X_te_d)[:, 1]

    lr = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_m, y_tr)
    s_cal_lr = lr.predict_proba(X_cal_m)[:, 1]
    s_te_lr = lr.predict_proba(X_te_m)[:, 1]

    # Влияние размера калибровочной выборки: Platt vs Isotonic (на GaussianNB)
    cal_sizes = [100, 250, 500, 1000, 2500, 5000, len(y_cal_full)]
    ll_platt, ll_iso, br_platt, br_iso = [], [], [], []
    ll_raw = log_loss_scratch(y_te, s_te_gnb)
    br_raw = brier_score_scratch(y_te, s_te_gnb)

    l_cal_gnb = np.log(np.clip(s_cal_gnb, 1e-6, 1 - 1e-6) / (1 - np.clip(s_cal_gnb, 1e-6, 1 - 1e-6)))
    l_te_gnb = np.log(np.clip(s_te_gnb, 1e-6, 1 - 1e-6) / (1 - np.clip(s_te_gnb, 1e-6, 1 - 1e-6)))

    for n_c in cal_sizes:
        # 5 случайных подвыборок для устойчивости (кроме полного размера)
        n_rep = 1 if n_c == len(y_cal_full) else 5
        lp, li, bp, bi = [], [], [], []
        for r in range(n_rep):
            if n_c < len(y_cal_full):
                idx, _ = train_test_split(
                    np.arange(len(y_cal_full)), train_size=n_c, stratify=y_cal_full, random_state=RANDOM_STATE + r
                )
            else:
                idx = np.arange(len(y_cal_full))
            pl = PlattScaler(method="newton", l2_reg=1e-6, target_smoothing=True).fit(l_cal_gnb[idx], y_cal_full[idx])
            pp = pl.predict_proba(l_te_gnb)[:, 1]
            iso = IsotonicCalibrator().fit(s_cal_gnb[idx], y_cal_full[idx])
            pi = np.clip(iso.predict_proba(s_te_gnb)[:, 1], 1e-6, 1 - 1e-6)
            lp.append(log_loss_scratch(y_te, pp))
            li.append(log_loss_scratch(y_te, pi))
            bp.append(brier_score_scratch(y_te, pp))
            bi.append(brier_score_scratch(y_te, pi))
        ll_platt.append(float(np.mean(lp)))
        ll_iso.append(float(np.mean(li)))
        br_platt.append(float(np.mean(bp)))
        br_iso.append(float(np.mean(bi)))

    # Финальная PR vs ROC для LogReg и GaussianNB на сильно несбалансированных данных
    fpr_lr, tpr_lr, _ = roc_curve_scratch(y_te, s_te_lr)
    prec_lr, rec_lr, _ = pr_curve_scratch(y_te, s_te_lr)
    fpr_gn, tpr_gn, _ = roc_curve_scratch(y_te, s_te_gnb)
    prec_gn, rec_gn, _ = pr_curve_scratch(y_te, s_te_gnb)

    pl_lr = PlattScaler(method="newton", l2_reg=1e-6, target_smoothing=True).fit(
        np.log(np.clip(s_cal_lr, 1e-6, 1 - 1e-6) / (1 - np.clip(s_cal_lr, 1e-6, 1 - 1e-6))), y_cal_full
    )
    p_te_lr_pl = pl_lr.predict_proba(
        np.log(np.clip(s_te_lr, 1e-6, 1 - 1e-6) / (1 - np.clip(s_te_lr, 1e-6, 1 - 1e-6)))
    )[:, 1]
    iso_lr = IsotonicCalibrator().fit(s_cal_lr, y_cal_full)
    p_te_lr_iso = iso_lr.predict_proba(s_te_lr)[:, 1]

    # График: Platt vs Isotonic от размера калибровки + PR-кривая при 11.7%
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].plot(cal_sizes, ll_platt, "o-", lw=2, color="#1D4ED8", label="Platt scaling")
    axes[0].plot(cal_sizes, ll_iso, "s-", lw=2, color="#059669", label="Isotonic (PAV)")
    axes[0].set_xscale("log")
    axes[0].set_ylim(0.298, 0.376)
    axes[0].text(
        0.97, 0.56,
        f"До калибровки (GNB):\nlog-loss = {ll_raw:.3f}\n(вне масштаба оси)",
        transform=axes[0].transAxes,
        ha="right", va="center", fontsize=8.0, color="#DC2626",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.8),
    )
    axes[0].set_title("Log-loss калибровки от n_cal (Bank Marketing)")
    axes[0].set_xlabel("Размер калибровочной выборки n_cal")
    axes[0].set_ylabel("Log-loss на тесте (n=9043)")
    axes[0].legend(fontsize=8.2, loc="upper right")

    axes[1].step(rec_lr, prec_lr, where="post", lw=2, color="#1D4ED8", label=f"LogReg (AP={average_precision_scratch(y_te, s_te_lr):.3f}, AUC={auc_trapezoid(fpr_lr, tpr_lr):.3f})")
    axes[1].step(rec_gn, prec_gn, where="post", lw=1.8, color="#DC2626", label=f"GaussianNB (AP={average_precision_scratch(y_te, s_te_gnb):.3f}, AUC={auc_trapezoid(fpr_gn, tpr_gn):.3f})")
    axes[1].axhline(float(np.mean(y_te)), color="gray", ls=":", lw=1.2, label=f"База = {np.mean(y_te):.3f}")
    axes[1].set_title("PR-кривые при дисбалансе 11.7% (без duration)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend(fontsize=7.8, loc="upper right")
    fig.savefig(FIG_DIR / "bank_cal_size_and_pr.png")
    plt.close(fig)

    return {
        "n": int(len(y)),
        "pos_rate": float(np.mean(y)),
        "split_sizes": {"train": int(len(y_tr)), "cal": int(len(y_cal_full)), "test": int(len(y_te))},
        "gnb_raw": {
            "log_loss": ll_raw,
            "brier": br_raw,
            "ece": expected_calibration_error(y_te, s_te_gnb, 10)[0],
            "roc_auc": auc_trapezoid(fpr_gn, tpr_gn),
            "ap": average_precision_scratch(y_te, s_te_gnb),
        },
        "gnb_platt_full": {
            "log_loss": ll_platt[-1],
            "brier": br_platt[-1],
        },
        "gnb_iso_full": {
            "log_loss": ll_iso[-1],
            "brier": br_iso[-1],
        },
        "lr_raw": {
            "log_loss": log_loss_scratch(y_te, s_te_lr),
            "brier": brier_score_scratch(y_te, s_te_lr),
            "ece": expected_calibration_error(y_te, s_te_lr, 10)[0],
            "roc_auc": auc_trapezoid(fpr_lr, tpr_lr),
            "ap": average_precision_scratch(y_te, s_te_lr),
        },
        "lr_platt_full": {
            "log_loss": log_loss_scratch(y_te, p_te_lr_pl),
            "brier": brier_score_scratch(y_te, p_te_lr_pl),
            "ece": expected_calibration_error(y_te, p_te_lr_pl, 10)[0],
        },
        "lr_iso_full": {
            "log_loss": log_loss_scratch(y_te, np.clip(p_te_lr_iso, 1e-6, 1 - 1e-6)),
            "brier": brier_score_scratch(y_te, p_te_lr_iso),
            "ece": expected_calibration_error(y_te, p_te_lr_iso, 10)[0],
        },
        "cal_size_curve": {
            "sizes": [int(x) for x in cal_sizes],
            "platt_log_loss": ll_platt,
            "iso_log_loss": ll_iso,
            "platt_brier": br_platt,
            "iso_brier": br_iso,
        },
    }


# ---------------------------------------------------------------------------
# 5. Мини-эксперимент по статье Romano, Sesia, Candès (NeurIPS 2020)
# ---------------------------------------------------------------------------

def run_conformal_experiment(
    X_df: pd.DataFrame, y: np.ndarray, num_cols: list[str], cat_cols: list[str]
) -> dict[str, Any]:
    """Сравнение SC-APS, SC-APS (det), CV+-APS и HCC на German Credit (40 повторов)."""
    n_runs = 40
    alphas = [0.05, 0.10, 0.15, 0.20]
    main_alpha = 0.10

    methods_keys = ["hcc", "aps", "aps_det", "cv_plus_aps"]
    metrics_runs: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in ("marginal_coverage", "cov_class_0", "cov_class_1", "mean_size", "empty_rate", "ambiguous_rate", "wsc")}
        for k in methods_keys
    }

    # Прогон на German Credit: 700 train+cal, 300 test (для SC: 450 train / 250 cal; для CV+: 5 фолдов на 700)
    for run_id in range(n_runs):
        seed = RANDOM_STATE + 500 + run_id
        X_dev, X_te, y_dev, y_te = train_test_split(X_df, y, test_size=300, stratify=y, random_state=seed)
        prep_dev = make_preprocessor(num_cols, cat_cols, dense=True)
        X_dev_m = prep_dev.fit_transform(X_dev)
        X_te_m = prep_dev.transform(X_te)

        # Split conformal: 450 train / 250 cal
        idx_tr, idx_cal = train_test_split(
            np.arange(len(y_dev)), test_size=250, stratify=y_dev, random_state=seed
        )
        clf_sc = LogisticRegression(C=0.5, max_iter=1000, random_state=seed).fit(X_dev_m[idx_tr], y_dev[idx_tr])
        p_cal = clf_sc.predict_proba(X_dev_m[idx_cal])
        p_te = clf_sc.predict_proba(X_te_m)

        for mk in ("hcc", "aps", "aps_det"):
            cp = AdaptiveConformalClassifier(alpha=main_alpha, method=mk, random_state=seed).fit(p_cal, y_dev[idx_cal])
            sets = cp.predict_sets(p_te, seed_offset=9000 + run_id)
            ev = evaluate_prediction_sets(y_te, sets)
            wsc = worst_slice_coverage(X_te_m[:, :7], y_te, sets, delta=0.25, n_directions=80, random_state=seed)
            ev["wsc"] = wsc
            for m_name, val in ev.items():
                if m_name in metrics_runs[mk]:
                    metrics_runs[mk][m_name].append(val)

        # CV+ APS (K=5)
        folds = stratified_kfold_indices(y_dev, n_splits=5, random_state=seed)
        fpv, fyv, fpt = [], [], []
        for tr_i, va_i in folds:
            clf_f = LogisticRegression(C=0.5, max_iter=1000, random_state=seed).fit(X_dev_m[tr_i], y_dev[tr_i])
            fpv.append(clf_f.predict_proba(X_dev_m[va_i]))
            fyv.append(y_dev[va_i])
            fpt.append(clf_f.predict_proba(X_te_m))
        sets_cv = cv_plus_aps_sets(fpv, fyv, fpt, alpha=main_alpha, randomized=True, random_state=seed)
        ev_cv = evaluate_prediction_sets(y_te, sets_cv)
        ev_cv["wsc"] = worst_slice_coverage(X_te_m[:, :7], y_te, sets_cv, delta=0.25, n_directions=80, random_state=seed)
        for m_name, val in ev_cv.items():
            if m_name in metrics_runs["cv_plus_aps"]:
                metrics_runs["cv_plus_aps"][m_name].append(val)

    summary_alpha010 = {
        mk: {m: summary_stats(vals) for m, vals in mdict.items()}
        for mk, mdict in metrics_runs.items()
    }

    # Влияние гиперпараметра alpha (от 0.05 до 0.20) на покрытие и долю неопределенных множеств (15 повторов)
    alpha_sweep: dict[str, Any] = {"alphas": alphas, "aps": {}, "hcc": {}}
    for mk in ("aps", "hcc"):
        covs, sizes, ambs, cov1s = [], [], [], []
        for a in alphas:
            rc, rs, ra, r1 = [], [], [], []
            for run_id in range(15):
                seed = RANDOM_STATE + 700 + run_id
                X_dev, X_te, y_dev, y_te = train_test_split(X_df, y, test_size=300, stratify=y, random_state=seed)
                prep_dev = make_preprocessor(num_cols, cat_cols, dense=True)
                X_dev_m = prep_dev.fit_transform(X_dev)
                X_te_m = prep_dev.transform(X_te)
                idx_tr, idx_cal = train_test_split(
                    np.arange(len(y_dev)), test_size=250, stratify=y_dev, random_state=seed
                )
                clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed).fit(X_dev_m[idx_tr], y_dev[idx_tr])
                cp = AdaptiveConformalClassifier(alpha=a, method=mk, random_state=seed).fit(
                    clf.predict_proba(X_dev_m[idx_cal]), y_dev[idx_cal]
                )
                sets = cp.predict_sets(clf.predict_proba(X_te_m), seed_offset=3000)
                ev = evaluate_prediction_sets(y_te, sets)
                rc.append(ev["marginal_coverage"])
                rs.append(ev["mean_size"])
                ra.append(ev["ambiguous_rate"])
                r1.append(ev["cov_class_1"])
            covs.append(float(np.mean(rc)))
            sizes.append(float(np.mean(rs)))
            ambs.append(float(np.mean(ra)))
            cov1s.append(float(np.mean(r1)))
        alpha_sweep[mk] = {
            "marginal_coverage": covs,
            "mean_size": sizes,
            "ambiguous_rate": ambs,
            "cov_class_1": cov1s,
        }

    # График: сравнение методов при alpha=0.10 + кривая по alpha
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    labels = ["HCC", "SC-APS", "SC-APS (det)", "CV+-APS"]
    keys = ["hcc", "aps", "aps_det", "cv_plus_aps"]
    x_pos = np.arange(len(keys))
    w = 0.24

    marg = [summary_alpha010[k]["marginal_coverage"]["mean"] for k in keys]
    cov0 = [summary_alpha010[k]["cov_class_0"]["mean"] for k in keys]
    cov1 = [summary_alpha010[k]["cov_class_1"]["mean"] for k in keys]
    axes[0].bar(x_pos - w, marg, w, color="#1D4ED8", label="Маргинальное")
    axes[0].bar(x_pos, cov0, w, color="#059669", label="Класс 0 (Good)")
    axes[0].bar(x_pos + w, cov1, w, color="#DC2626", label="Класс 1 (Bad)")
    axes[0].axhline(0.90, color="black", ls="--", lw=1.2, label="Цель 1−α = 0.90")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0.65, 1.03)
    axes[0].set_ylabel("Покрытие")
    axes[0].set_title("Покрытие на German Credit (α=0.10, 40 запусков)")
    axes[0].legend(fontsize=7.6, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.15))

    axes[1].plot(alphas, alpha_sweep["aps"]["mean_size"], "o-", lw=2, color="#1D4ED8", label="SC-APS: средний размер")
    axes[1].plot(alphas, alpha_sweep["hcc"]["mean_size"], "s--", lw=1.8, color="#DC2626", label="HCC: средний размер")
    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(alphas, alpha_sweep["aps"]["ambiguous_rate"], "o:", lw=1.5, color="#059669", label="SC-APS: доля |C|=2 (ручн. проверка)")
    ax2.set_ylabel("Доля множеств {|C|=2}", color="#059669")
    axes[1].set_xlabel("Уровень ошибки α")
    axes[1].set_ylabel("Средний размер множества |C(x)|")
    axes[1].set_title("Размер множеств в зависимости от α")
    lines1, l1 = axes[1].get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, l1 + l2, fontsize=7.6, loc="upper right")
    fig.savefig(FIG_DIR / "conformal_aps_vs_hcc.png")
    plt.close(fig)

    return {
        "n_runs": n_runs,
        "alpha": main_alpha,
        "summary_alpha010": summary_alpha010,
        "alpha_sweep": alpha_sweep,
    }


# ---------------------------------------------------------------------------
# 6. Прикладной мостик к проекту InDan (без обучения на 8 строках!)
# ---------------------------------------------------------------------------

def build_indan_bridge() -> dict[str, Any]:
    """Иллюстрирует перенос порогов цены ошибок и конформной зоны Hold на 8 вендоров InDan."""
    vendors = []
    with open(DATA_DIR / "indan_vendors.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ex = float(row["execution_manual"])
            vi = float(row["vision_manual"])
            # Нормированный индекс надежности по шкале [1, 5] -> [0, 1] (не обученная вероятность!)
            exec_norm = (ex - 1.0) / 4.0
            vision_norm = (vi - 1.0) / 4.0
            vendors.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "zone_manual": row["zone"],
                    "verdict_indan": row["verdict"],
                    "execution": ex,
                    "vision": vi,
                    "exec_risk_proxy": round(1.0 - exec_norm, 3),
                    "vision_risk_proxy": round(1.0 - vision_norm, 3),
                    "license": float(row["license"]),
                    "audit": float(row["audit"]),
                    "sla": float(row["sla"]),
                    "mpc": float(row["mpc"]),
                }
            )

    profiles = [
        {"profile": "Conservative (казначейство)", "c_fp": 1, "c_fn": 5, "t_star": optimal_cost_threshold(1, 5)},
        {"profile": "Moderate (гибридный контур)", "c_fp": 1, "c_fn": 2, "t_star": optimal_cost_threshold(1, 2)},
        {"profile": "Aggressive (пилот клиентского MPC)", "c_fp": 1, "c_fn": 1, "t_star": optimal_cost_threshold(1, 1)},
    ]

    # Для каждого профиля и прокси-риска по исполнению (1 - (exec-1)/4) считаем условную зону
    for v in vendors:
        r = v["exec_risk_proxy"]
        v["flags_by_profile"] = {
            p["profile"].split()[0]: ("Требует аудита / Hold" if r >= p["t_star"] else "Допуск к пилоту / Buy")
            for p in profiles
        }

    return {
        "note": "На 8 вендорах InDan модель не обучается; таблица показывает перенос формулы t* = c_FP/(c_FP+c_FN) из риск-профилей CIO.",
        "profiles": profiles,
        "vendors": vendors,
    }


def main() -> None:
    setup_matplotlib()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Проверка ручных примеров и эквивалентности APS...")
    manual = verify_manual_examples()

    print("[2/6] Загрузка датасетов German Credit и Bank Marketing...")
    Xg, yg, g_num, g_cat = load_german_credit()
    Xb, yb, b_num, b_cat = load_bank_marketing()

    print("[3/6] Сверка своих реализаций со scikit-learn...")
    checks = verify_against_sklearn(Xg, yg, g_num, g_cat)

    print("[4/6] Эксперименты на German Credit (ROC/PR, калибровка, пороги, nested CV)...")
    german = run_german_credit_experiments(Xg, yg, g_num, g_cat)

    print("[5/6] Эксперименты на Bank Marketing (дисбаланс 11.7%, кривая n_cal)...")
    bank = run_bank_marketing_experiments(Xb, yb, b_num, b_cat)

    print("[6/6] Мини-эксперимент по статье Romano et al. (2020) и перенос на InDan...")
    conformal = run_conformal_experiment(Xg, yg, g_num, g_cat)
    indan = build_indan_bridge()

    all_results = {
        "random_state": RANDOM_STATE,
        "manual_examples": manual,
        "sklearn_checks": checks,
        "german_credit": german,
        "bank_marketing": bank,
        "conformal_romano2020": conformal,
        "indan_bridge": indan,
    }
    out_path = RESULTS_DIR / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\nГотово! Результаты сохранены в {out_path}")
    print(f"Графики сохранены в {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

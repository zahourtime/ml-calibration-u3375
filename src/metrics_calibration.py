"""Метрики качества, калибровка вероятностей и адаптивные конформные множества.

Вся алгоритмическая часть реализована с нуля на Python + NumPy без вызовов
scikit-learn. Библиотека scikit-learn используется только в скрипте экспериментов
для базовых моделей (LogReg, RandomForest, GaussianNB) и сверки корректности.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Численно устойчивая логистическая функция."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# ---------------------------------------------------------------------------
# 1. Матрица ошибок, метрики и оптимальный порог по цене ошибок
# ---------------------------------------------------------------------------

def confusion_matrix_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Возвращает TP, FP, TN, FN для бинарных меток {0, 1}."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
) -> dict[str, float]:
    """Вычисляет основные метрики по матрице ошибок и средние потери."""
    cm = confusion_matrix_counts(y_true, y_pred)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    n = tp + fp + tn + fn

    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    bal_acc = 0.5 * (recall + specificity)
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    total_cost = cost_fp * fp + cost_fn * fn
    mean_cost = total_cost / n if n else 0.0

    return {
        **cm,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(bal_acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "f1": float(f1),
        "mcc": float(mcc),
        "total_cost": float(total_cost),
        "mean_cost": float(mean_cost),
    }


def optimal_cost_threshold(cost_fp: float, cost_fn: float) -> float:
    """Байесовский порог для откалиброванных вероятностей P(y=1 | x)."""
    if cost_fp < 0 or cost_fn < 0 or (cost_fp + cost_fn) == 0:
        raise ValueError("Цены ошибок должны быть неотрицательными и не обе нулевыми.")
    return float(cost_fp / (cost_fp + cost_fn))


# ---------------------------------------------------------------------------
# 2. ROC-кривая, PR-кривая и AUC (двумя способами)
# ---------------------------------------------------------------------------

def roc_curve_scratch(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Строит ROC-кривую с корректной обработкой совпадающих скоров (ties)."""
    yt = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("В y_true должны присутствовать оба класса.")

    order = np.argsort(-sc, kind="mergesort")
    sc_sorted = sc[order]
    y_sorted = yt[order]

    # Берем только позиции, где значение скора меняется (последнее вхождение равного скора)
    distinct_idx = np.where(np.diff(sc_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted == 1)[threshold_idxs]
    fps = np.cumsum(y_sorted == 0)[threshold_idxs]

    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, tps / n_pos]
    thresholds = np.r_[np.inf, sc_sorted[threshold_idxs]]
    return fpr, tpr, thresholds


def pr_curve_scratch(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Строит PR-кривую (recall возрастает от 0 до 1, precision от 1)."""
    yt = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        raise ValueError("В y_true должен быть хотя бы один положительный объект.")

    order = np.argsort(-sc, kind="mergesort")
    sc_sorted = sc[order]
    y_sorted = yt[order]

    distinct_idx = np.where(np.diff(sc_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted == 1)[threshold_idxs]
    fps = np.cumsum(y_sorted == 0)[threshold_idxs]

    precision = tps / (tps + fps)
    recall = tps / n_pos
    thresholds = sc_sorted[threshold_idxs]

    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    return precision, recall, thresholds


def auc_trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    """Площадь под кривой методом трапеций (x отсортирован по возрастанию)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    return float(np.sum(0.5 * (ya[1:] + ya[:-1]) * (xa[1:] - xa[:-1])))


def auc_pairwise(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Вероятностная формула ROC-AUC: P(s+ > s-) + 0.5 * P(s+ == s-)."""
    yt = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=float)
    s_pos = sc[yt == 1]
    s_neg = sc[yt == 0]
    if s_pos.size == 0 or s_neg.size == 0:
        raise ValueError("В y_true должны присутствовать оба класса.")

    # Для больших выборок считаем через ранги Манна—Уитни (O(n log n)),
    # для малых результат совпадает с прямым перебором пар.
    order = np.argsort(sc, kind="mergesort")
    sc_sorted = sc[order]
    n = sc.size
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sc_sorted[j + 1] == sc_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-индексация
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    n_pos = s_pos.size
    n_neg = s_neg.size
    rank_sum_pos = float(np.sum(ranks[yt == 1]))
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def average_precision_scratch(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Ступенчатая площадь Average Precision (AP), как в sklearn."""
    precision, recall, _ = pr_curve_scratch(y_true, scores)
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


# ---------------------------------------------------------------------------
# 3. Строго собственные функции потерь и диагностика калибровки
# ---------------------------------------------------------------------------

def log_loss_scratch(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-15) -> float:
    """Бинарная кросс-энтропия (log-loss)."""
    yt = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))


def brier_score_scratch(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Оценка Брайера: среднее (p - y)^2."""
    yt = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    return float(np.mean((p - yt) ** 2))


def reliability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> list[dict[str, float]]:
    """Разбиение предсказаний по бинам для reliability diagram и ECE."""
    yt = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
        edges = np.unique(edges)
    else:
        raise ValueError(f"Неизвестная стратегия: {strategy}")

    bins: list[dict[str, float]] = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        if k == len(edges) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(yt[mask]))
        bins.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "mean_pred": conf,
                "emp_freq": acc,
                "gap": abs(acc - conf),
            }
        )
    return bins


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> tuple[float, float]:
    """Возвращает (ECE, MCE) для заданного разбиения на бины."""
    bins = reliability_bins(y_true, probs, n_bins=n_bins, strategy=strategy)
    n = len(y_true)
    if n == 0 or not bins:
        return 0.0, 0.0
    ece = sum((b["count"] / n) * b["gap"] for b in bins)
    mce = max(b["gap"] for b in bins)
    return float(ece), float(mce)


# ---------------------------------------------------------------------------
# 4. Калибровка: Platt scaling и изотоническая регрессия (PAV)
# ---------------------------------------------------------------------------

class PlattScaler:
    """Калибровка Платта: p = sigmoid(a * s + b) по кросс-энтропии.

    Поддерживает метод Ньютона (по умолчанию) и градиентный спуск,
    а также опциональное сглаживание целей Платта (Platt, 1999):
    t+ = (N+ + 1) / (N+ + 2), t- = 1 / (N- + 2).
    """

    def __init__(
        self,
        method: str = "newton",
        max_iter: int = 50,
        tol: float = 1e-8,
        lr: float = 0.5,
        l2_reg: float = 1e-8,
        target_smoothing: bool = True,
        init_params: tuple[float, float] | None = None,
    ) -> None:
        self.method = method
        self.max_iter = max_iter
        self.tol = tol
        self.lr = lr
        self.l2_reg = l2_reg
        self.target_smoothing = target_smoothing
        self.init_params = init_params
        self.a_: float = 1.0
        self.b_: float = 0.0
        self.history_: list[dict[str, float]] = []

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "PlattScaler":
        s = np.asarray(scores, dtype=float).ravel()
        yt = np.asarray(y, dtype=float).ravel()
        if s.shape[0] != yt.shape[0]:
            raise ValueError("Размеры scores и y должны совпадать.")

        if self.target_smoothing:
            n_pos = float(np.sum(yt == 1))
            n_neg = float(np.sum(yt == 0))
            t_pos = (n_pos + 1.0) / (n_pos + 2.0)
            t_neg = 1.0 / (n_neg + 2.0)
            targets = np.where(yt == 1, t_pos, t_neg)
        else:
            targets = yt.copy()

        if self.init_params is not None:
            a, b = float(self.init_params[0]), float(self.init_params[1])
        else:
            n_pos = float(np.sum(yt == 1))
            n_neg = float(np.sum(yt == 0))
            a = 0.0
            b = float(np.log((n_pos + 1.0) / (n_neg + 1.0)))

        self.history_ = []
        n = float(len(s))

        for it in range(self.max_iter):
            z = a * s + b
            p = _sigmoid(z)
            # Суммарная кросс-энтропия + слабая L2-регуляризация на (a, b)
            p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
            loss = float(
                -np.sum(targets * np.log(p_clip) + (1.0 - targets) * np.log(1.0 - p_clip))
                + 0.5 * self.l2_reg * (a * a + b * b)
            )
            diff = p - targets
            g_a = float(np.sum(diff * s) + self.l2_reg * a)
            g_b = float(np.sum(diff) + self.l2_reg * b)

            self.history_.append(
                {
                    "iter": it,
                    "a": a,
                    "b": b,
                    "loss": loss,
                    "mean_loss": loss / n,
                    "grad_a": g_a,
                    "grad_b": g_b,
                }
            )

            if self.method == "gd":
                step_a = self.lr * g_a / n
                step_b = self.lr * g_b / n
                a_new = a - step_a
                b_new = b - step_b
            elif self.method == "newton":
                w = p * (1.0 - p)
                h11 = float(np.sum(w * s * s) + self.l2_reg)
                h12 = float(np.sum(w * s))
                h22 = float(np.sum(w) + self.l2_reg)
                det = h11 * h22 - h12 * h12
                if det <= 1e-18:
                    break
                step_a = (h22 * g_a - h12 * g_b) / det
                step_b = (-h12 * g_a + h11 * g_b) / det
                # Простое бэктрекинг-демпфирование на случай слишком большого шага
                alpha = 1.0
                while alpha > 1e-6:
                    a_try = a - alpha * step_a
                    b_try = b - alpha * step_b
                    p_try = np.clip(_sigmoid(a_try * s + b_try), 1e-15, 1.0 - 1e-15)
                    loss_try = float(
                        -np.sum(
                            targets * np.log(p_try)
                            + (1.0 - targets) * np.log(1.0 - p_try)
                        )
                        + 0.5 * self.l2_reg * (a_try * a_try + b_try * b_try)
                    )
                    if loss_try <= loss + 1e-12:
                        a_new, b_new = a_try, b_try
                        break
                    alpha *= 0.5
                else:
                    a_new, b_new = a, b
            else:
                raise ValueError(f"Неизвестный метод оптимизации: {self.method}")

            if np.hypot(a_new - a, b_new - b) < self.tol:
                a, b = a_new, b_new
                break
            a, b = a_new, b_new

        self.a_ = float(a)
        self.b_ = float(b)
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=float).ravel()
        p1 = _sigmoid(self.a_ * s + self.b_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, scores: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(scores)[:, 1] >= threshold).astype(int)


class IsotonicCalibrator:
    """Непараметрическая калибровка через алгоритм PAV (Pool Adjacent Violators)."""

    def __init__(self, out_of_bounds: str = "clip") -> None:
        self.out_of_bounds = out_of_bounds
        self.x_thresholds_: np.ndarray = np.array([])
        self.y_thresholds_: np.ndarray = np.array([])

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        s = np.asarray(scores, dtype=float).ravel()
        yt = np.asarray(y, dtype=float).ravel()
        if s.shape[0] != yt.shape[0]:
            raise ValueError("Размеры scores и y должны совпадать.")

        # Сначала группируем одинаковые значения s, затем сортируем по возрастанию
        order = np.argsort(s, kind="mergesort")
        s_sorted = s[order]
        y_sorted = yt[order]

        uniq_x: list[float] = []
        blocks_sum: list[float] = []
        blocks_cnt: list[float] = []

        i = 0
        n = s_sorted.size
        while i < n:
            j = i
            while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
                j += 1
            uniq_x.append(float(s_sorted[i]))
            blocks_sum.append(float(np.sum(y_sorted[i : j + 1])))
            blocks_cnt.append(float(j - i + 1))
            i = j + 1

        # Стек блоков: [sum_y, count, x_min, x_max]
        stack: list[list[float]] = []
        for x_val, sy, cnt in zip(uniq_x, blocks_sum, blocks_cnt):
            stack.append([sy, cnt, x_val, x_val])
            # Пока предпоследний блок имеет среднее больше последнего — сливаем
            while len(stack) >= 2:
                m_prev = stack[-2][0] / stack[-2][1]
                m_curr = stack[-1][0] / stack[-1][1]
                if m_prev > m_curr:
                    last = stack.pop()
                    stack[-1][0] += last[0]
                    stack[-1][1] += last[1]
                    stack[-1][3] = last[3]
                else:
                    break

        xs: list[float] = []
        ys: list[float] = []
        for sy, cnt, x_lo, x_hi in stack:
            val = sy / cnt
            xs.append(x_lo)
            ys.append(val)
            if x_hi > x_lo:
                xs.append(x_hi)
                ys.append(val)

        self.x_thresholds_ = np.asarray(xs, dtype=float)
        self.y_thresholds_ = np.asarray(ys, dtype=float)
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=float).ravel()
        if self.x_thresholds_.size == 0:
            raise RuntimeError("Калибратор еще не обучен.")
        if self.out_of_bounds == "clip":
            p1 = np.interp(
                s,
                self.x_thresholds_,
                self.y_thresholds_,
                left=self.y_thresholds_[0],
                right=self.y_thresholds_[-1],
            )
        else:
            raise ValueError(f"Неизвестный режим out_of_bounds: {self.out_of_bounds}")
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, scores: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(scores)[:, 1] >= threshold).astype(int)


# ---------------------------------------------------------------------------
# 5. Конформное предсказание: APS (Romano, Sesia, Candès, NeurIPS 2020) и HCC
# ---------------------------------------------------------------------------

def _rank_probs_desc(probs_row: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Индексы классов в порядке убывания вероятности (равные разбиваются случайно при rng != None)."""
    if rng is None:
        return np.argsort(-probs_row, kind="mergesort")
    tie_noise = rng.uniform(0.0, 1.0, size=probs_row.shape[0])
    # Сортировка по (-p, tie_noise)
    return np.lexsort((tie_noise, -probs_row))


def aps_prediction_set(
    probs_row: np.ndarray,
    tau: float,
    u: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Функция S(x, u; pi_hat, tau) из Romano et al. (2020), формула (5)."""
    order = _rank_probs_desc(probs_row, rng=rng)
    p_sorted = probs_row[order]
    cumsum = np.cumsum(p_sorted)
    # L = min{c : sum_{j<=c} p_(j) >= tau}
    ge = np.where(cumsum >= tau)[0]
    if ge.size == 0:
        return [int(c) for c in order]
    l_idx = int(ge[0])  # 0-индексация, соответствует L - 1
    p_l = float(p_sorted[l_idx])
    if p_l <= 0.0:
        v_val = 0.0
    else:
        v_val = (float(cumsum[l_idx]) - float(tau)) / p_l
    if u > 0.0 and u <= v_val:
        keep = order[:l_idx]
    else:
        keep = order[: l_idx + 1]
    return sorted(int(c) for c in keep)


def aps_conformity_score(
    probs_row: np.ndarray,
    y_true: int,
    u: float = 0.0,
    rng: np.random.Generator | None = None,
) -> float:
    """Обобщенный обратный квантильный скор E(x, y, u; pi_hat), формула (7).

    При фиксированном порядке ранжирования и непрерывном u in [0, 1]
    выполняется y in S(x, u; pi_hat, tau) <=> E(x, y, u; pi_hat) <= tau
    (с точностью до множества меры нуль).
    """
    order = _rank_probs_desc(probs_row, rng=rng)
    pos = int(np.where(order == int(y_true))[0][0])
    cum_before = float(np.sum(probs_row[order[:pos]]))
    p_y = float(probs_row[int(y_true)])
    return cum_before + (1.0 - float(u)) * p_y


def finite_sample_quantile(scores: np.ndarray, level: float) -> float:
    """Квантиль Q_{level}: ceil(level * (n + 1))-я порядковая статистика (по возрастанию)."""
    arr = np.sort(np.asarray(scores, dtype=float))
    n = arr.size
    k = int(np.ceil(level * (n + 1)))
    if k <= 0:
        return float(-np.inf)
    if k > n:
        return float(np.inf)
    return float(arr[k - 1])


@dataclass
class AdaptiveConformalClassifier:
    """Split-Conformal APS (Algorithm 1) и HCC baseline (Sadinle et al., 2019).

    method:
      - 'aps': Randomized Adaptive Prediction Sets (Romano et al., 2020)
      - 'aps_det': Детерминированный APS (u = 0, консервативный для банковского аудита)
      - 'hcc': Homogeneous Conformal Classification (score = 1 - p_y)
    """

    alpha: float = 0.10
    method: str = "aps"
    random_state: int = 42
    tau_: float = 1.0
    cal_scores_: np.ndarray | None = None

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "AdaptiveConformalClassifier":
        probs = np.asarray(probs_cal, dtype=float)
        y = np.asarray(y_cal, dtype=int)
        rng = np.random.default_rng(self.random_state)

        n = probs.shape[0]
        scores = np.empty(n, dtype=float)
        if self.method == "aps":
            u_cal = rng.uniform(0.0, 1.0, size=n)
            for i in range(n):
                scores[i] = aps_conformity_score(probs[i], int(y[i]), u=float(u_cal[i]), rng=rng)
        elif self.method == "aps_det":
            for i in range(n):
                scores[i] = aps_conformity_score(probs[i], int(y[i]), u=0.0, rng=None)
        elif self.method == "hcc":
            scores = 1.0 - probs[np.arange(n), y]
        else:
            raise ValueError(f"Неизвестный метод: {self.method}")

        self.cal_scores_ = scores
        q = finite_sample_quantile(scores, 1.0 - self.alpha)
        self.tau_ = float(min(q, 1.0)) if np.isfinite(q) else 1.0
        return self

    def predict_sets(self, probs_test: np.ndarray, seed_offset: int = 1000) -> list[list[int]]:
        probs = np.asarray(probs_test, dtype=float)
        rng = np.random.default_rng(self.random_state + seed_offset)
        n, n_classes = probs.shape
        sets: list[list[int]] = []

        if self.method == "aps":
            u_test = rng.uniform(0.0, 1.0, size=n)
            for i in range(n):
                sets.append(aps_prediction_set(probs[i], self.tau_, u=float(u_test[i]), rng=rng))
        elif self.method == "aps_det":
            for i in range(n):
                sets.append(aps_prediction_set(probs[i], self.tau_, u=0.0, rng=None))
        elif self.method == "hcc":
            p_thresh = 1.0 - self.tau_
            for i in range(n):
                chosen = [c for c in range(n_classes) if probs[i, c] >= p_thresh]
                sets.append(chosen)
        return sets


def cv_plus_aps_sets(
    fold_probs_val: list[np.ndarray],
    fold_y_val: list[np.ndarray],
    fold_probs_test: list[np.ndarray],
    alpha: float = 0.10,
    randomized: bool = True,
    random_state: int = 42,
) -> list[list[int]]:
    """Algorithm 2 (CV+ APS) из Romano, Sesia, Candès (2020), формула (11)."""
    rng = np.random.default_rng(random_state)
    cal_scores_per_fold: list[np.ndarray] = []
    n_total = 0
    for pv, yv in zip(fold_probs_val, fold_y_val):
        m = pv.shape[0]
        n_total += m
        sc = np.empty(m, dtype=float)
        u_vals = rng.uniform(0.0, 1.0, size=m) if randomized else np.zeros(m)
        for i in range(m):
            sc[i] = aps_conformity_score(
                pv[i], int(yv[i]), u=float(u_vals[i]), rng=(rng if randomized else None)
            )
        cal_scores_per_fold.append(sc)

    n_test, n_classes = fold_probs_test[0].shape
    u_test = rng.uniform(0.0, 1.0, size=n_test) if randomized else np.zeros(n_test)
    limit = (1.0 - alpha) * (n_total + 1)

    sets: list[list[int]] = []
    for t in range(n_test):
        pred_set: list[int] = []
        for c in range(n_classes):
            count_smaller = 0
            for k, pt in enumerate(fold_probs_test):
                e_test = aps_conformity_score(
                    pt[t], c, u=float(u_test[t]), rng=(rng if randomized else None)
                )
                count_smaller += int(np.sum(cal_scores_per_fold[k] < e_test))
            if count_smaller < limit:
                pred_set.append(c)
        sets.append(pred_set)
    return sets


def evaluate_prediction_sets(
    y_true: np.ndarray, pred_sets: list[list[int]]
) -> dict[str, float]:
    """Считает маргинальное покрытие, покрытие по классам, средний размер и долю пустых/неопределенных множеств."""
    yt = np.asarray(y_true, dtype=int)
    n = yt.size
    covered = np.array([int(yt[i]) in pred_sets[i] for i in range(n)], dtype=bool)
    sizes = np.array([len(s) for s in pred_sets], dtype=float)

    res: dict[str, float] = {
        "marginal_coverage": float(np.mean(covered)),
        "mean_size": float(np.mean(sizes)),
        "mean_size_cond_cover": float(np.mean(sizes[covered])) if np.any(covered) else 0.0,
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(sizes == 1)),
        "ambiguous_rate": float(np.mean(sizes >= 2)),
    }
    for cls in sorted(np.unique(yt)):
        mask = yt == cls
        res[f"cov_class_{int(cls)}"] = float(np.mean(covered[mask]))
    return res


def worst_slice_coverage(
    X: np.ndarray,
    y_true: np.ndarray,
    pred_sets: list[list[int]],
    delta: float = 0.20,
    n_directions: int = 200,
    random_state: int = 0,
) -> float:
    """Оценка худшего условного покрытия по полосам (WSC, Supp. S1.3 Romano et al., 2020).

    Чтобы убрать отрицательное смещение на конечной выборке, тестовая выборка
    делится на 25% (поиск наихудшей полосы v*, a*, b*) и 75% (оценка покрытия).
    """
    Xa = np.asarray(X, dtype=float)
    yt = np.asarray(y_true, dtype=int)
    covered = np.array([int(yt[i]) in pred_sets[i] for i in range(yt.size)], dtype=float)
    n, d = Xa.shape
    if n < 40:
        return float(np.mean(covered))

    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n)
    split = max(10, int(0.25 * n))
    idx_search, idx_eval = perm[:split], perm[split:]

    # Нормируем признаки по search-подвыборке для устойчивости направлений
    mu = Xa[idx_search].mean(axis=0)
    sd = Xa[idx_search].std(axis=0)
    sd[sd < 1e-12] = 1.0
    Xs = (Xa[idx_search] - mu) / sd
    Xe = (Xa[idx_eval] - mu) / sd
    cov_s = covered[idx_search]
    cov_e = covered[idx_eval]

    min_count = max(5, int(np.ceil(delta * split)))
    best_cov = 1.0
    best_params: tuple[np.ndarray, float, float] | None = None

    V = rng.normal(size=(n_directions, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12

    for v in V:
        proj = Xs @ v
        qs = np.quantile(proj, np.linspace(0.0, 1.0, 13))
        for i in range(len(qs) - 1):
            for j in range(i + 1, len(qs)):
                mask = (proj >= qs[i]) & (proj <= qs[j])
                if int(np.sum(mask)) < min_count:
                    continue
                c = float(np.mean(cov_s[mask]))
                if c < best_cov:
                    best_cov = c
                    best_params = (v, float(qs[i]), float(qs[j]))

    if best_params is None:
        return float(np.mean(cov_e))
    v_star, a_star, b_star = best_params
    proj_e = Xe @ v_star
    mask_e = (proj_e >= a_star) & (proj_e <= b_star)
    if int(np.sum(mask_e)) < 5:
        return float(np.mean(cov_e))
    return float(np.mean(cov_e[mask_e]))


# ---------------------------------------------------------------------------
# 6. Стратифицированная кросс-валидация с нуля
# ---------------------------------------------------------------------------

def stratified_kfold_indices(
    y: np.ndarray, n_splits: int = 5, random_state: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Разбиение индексов на K стратифицированных фолдов без sklearn."""
    yt = np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    folds: list[list[int]] = [[] for _ in range(n_splits)]

    for cls in np.unique(yt):
        cls_idx = np.where(yt == cls)[0].copy()
        rng.shuffle(cls_idx)
        for pos, idx in enumerate(cls_idx):
            folds[pos % n_splits].append(int(idx))

    all_idx = np.arange(yt.size)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val = np.sort(np.asarray(folds[k], dtype=int))
        mask = np.ones(yt.size, dtype=bool)
        mask[val] = False
        splits.append((all_idx[mask], val))
    return splits


def summary_stats(values: list[float] | np.ndarray) -> dict[str, Any]:
    """Среднее, стандартное отклонение и квантили (5%, 50%, 95%)."""
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
    }

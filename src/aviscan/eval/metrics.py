"""Binary-classification metrics and threshold selection for AviScan.

Pure functions over array-likes (numpy / list / torch tensors are accepted
via ``np.asarray``). No external metric library is required. Metrics are
engineering/development numbers only — they carry no clinical meaning by
themselves and must not be presented as clinically validated.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_float(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).reshape(-1)


def _as_int(a) -> np.ndarray:
    return np.asarray(a).reshape(-1).astype(np.int64)


def rankdata(a) -> np.ndarray:
    """Average-rank data (ties get the mean rank), numpy-only.

    Mirrors ``scipy.stats.rankdata(a, method="average")``.
    """
    a = np.asarray(a, dtype=np.float64)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(len(a), dtype=np.intp)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(a)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Return the 2x2 confusion matrix ``[[tn, fp], [fn, tp]]``.

    Labels are assumed to be 0 (negative / no-referral) and 1 (positive /
    referral).
    """
    y_true = _as_int(y_true)
    y_pred = _as_int(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return np.array([[tn, fp], [fn, tp]])


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def select_threshold(y_true, y_prob, method: str = "youden") -> float:
    """Select a classification threshold from probabilities.

    Methods:
      - ``"youden"`` (default): maximise Youden's J = sensitivity + specificity - 1.
      - ``"0.5"``: fixed threshold at 0.5.

    The chosen threshold is a data-driven engineering value; it is not a
    clinically meaningful operating point by itself.
    """
    y_true = _as_int(y_true)
    y_prob = _as_float(y_prob)
    if method == "0.5":
        return 0.5
    if method != "youden":
        raise ValueError(f"unknown threshold method: {method!r}")
    uniq = np.unique(np.concatenate([y_prob, np.array([0.0, 1.0])]))
    best_t, best_j = float(uniq[0]), -np.inf
    for t in uniq:
        pred = (y_prob >= t).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        j = sens + spec - 1.0
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


# ---------------------------------------------------------------------------
# Area-under-curve metrics
# ---------------------------------------------------------------------------


def roc_auc(y_true, y_prob) -> float:
    """Receiver-operating-characteristic area under the curve.

    Computed as the Mann-Whitney U statistic (rank-based), which equals the
    probability that a random positive scores higher than a random negative.
    Returns NaN if either class is absent.
    """
    y_true = _as_int(y_true)
    y_prob = _as_float(y_prob)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_prob)
    sum_ranks_pos = float(ranks[y_true == 1].sum())
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def pr_auc(y_true, y_prob) -> float:
    """Precision-recall area under the curve (average precision).

    Averaged over all unique probability thresholds, matching the standard
    average-precision definition. Returns NaN if the positive class is
    absent.
    """
    y_true = _as_int(y_true)
    y_prob = _as_float(y_prob)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    uniq = np.unique(np.concatenate([y_prob, np.array([-np.inf])]))[::-1]
    ap = 0.0
    prev_rec = 0.0
    for t in uniq:
        pred = (y_prob >= t).astype(np.int64)
        _tn, fp, _fn, tp = confusion_matrix(y_true, pred).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / n_pos
        ap += (rec - prev_rec) * prec
        prev_rec = rec
    return float(ap)


# ---------------------------------------------------------------------------
# Binary metrics bundle
# ---------------------------------------------------------------------------


def binary_metrics(y_true, y_prob, threshold: Optional[float] = None) -> Dict[str, Any]:
    """Compute a bundle of binary metrics at a decision threshold.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_prob: Predicted probabilities in [0, 1].
        threshold: Decision threshold. If None, selected on this data via
            Youden's J.

    Returns a dict with sensitivity/recall, specificity, precision, F1,
    accuracy, the 2x2 confusion matrix (as a nested list), the threshold
    used, and class counts.
    """
    y_true = _as_int(y_true)
    y_prob = _as_float(y_prob)
    n = len(y_true)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if threshold is None:
        threshold = select_threshold(y_true, y_prob, method="youden")
    pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec = sens
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else float("nan")
    acc = (tp + tn) / n if n > 0 else float("nan")
    return {
        "sensitivity": sens,
        "recall": rec,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "accuracy": acc,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": float(threshold),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n": n,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }

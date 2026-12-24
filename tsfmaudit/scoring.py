"""FP-k calibrated scorers and metrics.

Everything here sees calibration labels only; test labels enter in
:func:`metrics` after the scorer, epoch and threshold are fixed.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


def fp_threshold(y: np.ndarray, scores: np.ndarray, fp_k: int = 0) -> float:
    """Threshold ``tau`` such that ``score > tau`` flags at most ``fp_k`` clean calibration items."""
    clean = np.sort(scores[y == 0])[::-1]
    return float(clean[min(fp_k, len(clean) - 1)])


def mcc(tp, tn, fp, fn) -> float:
    den = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den ** 0.5 if den else 0.0


def metrics(y: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> dict:
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    tp, tn = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 0)).sum())
    fp, fn = int(((y == 0) & (pred == 1)).sum()), int(((y == 1) & (pred == 0)).sum())
    if not (tp + fn and tn + fp):
        raise ValueError("both classes are required to compute metrics")
    tpr, fpr = tp / (tp + fn), fp / (fp + tn)
    f1 = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2
    return dict(mcc=mcc(tp, tn, fp, fn), macro_f1=f1, balanced_acc=(tpr + 1 - fpr) / 2, tpr=tpr, fpr=fpr,
                auroc=float(roc_auc_score(y, scores)), auprc=float(average_precision_score(y, scores)),
                tp=tp, tn=tn, fp=fp, fn=fn)


def score_histgb(x: np.ndarray, y: np.ndarray, calib: np.ndarray, test: np.ndarray, *, fp_k: int = 0,
                 probe_lengths: tuple[int, ...] = (10,)) -> list[dict]:
    """Fit one HistGB per epoch, keep the epoch with the best calibration rank.

    Rank = (MCC, TPR, AUROC, -tau) on calibration. One result per probe length T,
    choosing among epochs ``0..T``.
    """
    yc = y[calib]
    fits = []
    for epoch in range(max(probe_lengths) + 1):
        clf = HistGradientBoostingClassifier(
            max_iter=64, learning_rate=0.05, max_depth=2, max_leaf_nodes=4, min_samples_leaf=3,
            l2_regularization=10.0, early_stopping=False, class_weight="balanced", random_state=1009 * epoch)
        clf.fit(x[calib, epoch], yc)
        s = clf.predict_proba(x[calib, epoch])[:, 1]
        tau = fp_threshold(yc, s, fp_k)
        m = metrics(yc, s > tau, s)
        fits.append(((m["mcc"], m["tpr"], m["auroc"], -tau), epoch, clf, tau))
    out = []
    for length in probe_lengths:
        _, epoch, clf, tau = max(fits[:length + 1], key=lambda f: f[0])
        s = clf.predict_proba(x[test, epoch])[:, 1]
        out.append(dict(probe_length=length, selected_epoch=epoch, tau=tau, **metrics(y[test], s > tau, s)))
    return out


def score_scalar(scores: np.ndarray, y: np.ndarray, calib: np.ndarray, test: np.ndarray, *, fp_k: int = 0) -> dict:
    """Single-score baseline: orientation and threshold both come from calibration."""
    sign = -1.0 if roc_auc_score(y[calib], scores[calib]) < 0.5 else 1.0
    s = sign * scores
    tau = fp_threshold(y[calib], s[calib], fp_k)
    return dict(tau=tau, **metrics(y[test], s[test] > tau, s[test]))

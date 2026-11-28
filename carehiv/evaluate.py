"""Discrimination, calibration and selective-prediction metrics."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, matthews_corrcoef,
                             roc_auc_score)


def expected_calibration_error(y, p, n_bins: int = 15):
    """Equal-width binned ECE and maximum calibration error."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        gap = abs(y[m].mean() - p[m].mean())
        ece += (m.sum() / len(y)) * gap
        mce = max(mce, gap)
    return ece, mce


def adaptive_ece(y, p, n_bins: int = 15):
    """Equal-mass binned ECE, robust to skewed confidence distributions."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    order = np.argsort(p)
    y, p = y[order], p[order]
    chunks = np.array_split(np.arange(len(p)), n_bins)
    return float(sum(len(c) / len(p) * abs(y[c].mean() - p[c].mean())
                     for c in chunks if len(c) > 0))


def risk_coverage(y, p):
    """Selective-prediction curve for a 0.5-threshold classifier.

    Confidence is max(p, 1 - p).  Returns coverage grid, selective error and
    the area under the risk-coverage curve (lower is better).
    """
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    conf = np.maximum(p, 1.0 - p)
    pred = (p > 0.5).astype(int)
    wrong = (pred != y).astype(float)
    order = np.argsort(-conf)              # most confident first
    wrong_sorted = wrong[order]
    cum_err = np.cumsum(wrong_sorted) / np.arange(1, len(y) + 1)
    coverage = np.arange(1, len(y) + 1) / len(y)
    aurc = float(np.trapezoid(cum_err, coverage))
    return coverage, cum_err, aurc


def error_at_coverage(coverage, cum_err, target: float) -> float:
    i = int(np.searchsorted(coverage, target, side="left"))
    i = min(i, len(cum_err) - 1)
    return float(cum_err[i])


def coverage_at_error(coverage, cum_err, max_error: float) -> float:
    """Largest coverage whose selective error stays at or below max_error."""
    ok = np.where(cum_err <= max_error)[0]
    return float(coverage[ok[-1]]) if len(ok) else 0.0


def all_metrics(y, p, n_bins: int = 15) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    pred = (p > 0.5).astype(int)
    ece, mce = expected_calibration_error(y, p, n_bins)
    cov, err, aurc = risk_coverage(y, p)
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "accuracy": float((pred == y).mean()),
        "brier": float(brier_score_loss(y, p)),
        "ece": float(ece),
        "mce": float(mce),
        "adaptive_ece": adaptive_ece(y, p, n_bins),
        "aurc": aurc,
        "error_at_cov90": error_at_coverage(cov, err, 0.90),
        "error_at_cov80": error_at_coverage(cov, err, 0.80),
        "error_at_cov70": error_at_coverage(cov, err, 0.70),
        "coverage_at_err5": coverage_at_error(cov, err, 0.05),
        "coverage_at_err10": coverage_at_error(cov, err, 0.10),
    }

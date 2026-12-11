"""Original count and adequacy evaluation functions; no dataset access."""
import math
import numpy as np
import pandas as pd
THRESHOLDS=(7,10)

def _pct(mask) -> float | None:
    mask = np.asarray(mask, bool)
    return float(mask.mean() * 100.0) if mask.size else None

def _pearson(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def _spearman(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    return _pearson(pd.Series(x).rank(method="average").to_numpy(), pd.Series(y).rank(method="average").to_numpy())

def _adequacy(pred, ref, thr: int) -> dict:
    """Positive class = adequate (N >= thr). The prediction is compared unrounded: pred >= thr."""
    tp = int(((ref >= thr) & (pred >= thr)).sum())
    fn = int(((ref >= thr) & (pred < thr)).sum())
    tn = int(((ref < thr) & (pred < thr)).sum())
    fp = int(((ref < thr) & (pred >= thr)).sum())
    n = tp + fn + tn + fp

    def r(a, b):
        return float(a / b * 100.0) if b else None
    return {"threshold": thr, "accuracy_pct": r(tp + tn, n), "sensitivity_pct": r(tp, tp + fn), "specificity_pct": r(tn, tn + fp),
            "ppv_pct": r(tp, tp + fp), "npv_pct": r(tn, tn + fn), "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "n_adequate_reference": tp + fn, "n_inadequate_reference": tn + fp}

def core_metrics(pred, ref) -> dict:
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    n = int(len(pred))
    if n == 0:
        return {"n": 0}
    err = pred - ref
    ae = np.abs(err)
    tol = 1e-9
    return {
        "n": n,
        "mae": float(ae.mean()), "mse": float((err ** 2).mean()), "rmse": float(math.sqrt((err ** 2).mean())),
        "median_abs_error": float(np.median(ae)),
        "bias_mean": float(err.mean()), "bias_median": float(np.median(err)),  # signed: prediction - reference
        "spearman": _spearman(pred, ref), "pearson": _pearson(pred, ref),
        "pct_within_2": _pct(ae <= 2 + tol), "pct_within_20pct": _pct(ae <= 0.2 * np.abs(ref) + tol),
        "pred_mean": float(pred.mean()), "ref_mean": float(ref.mean()),
        "adequacy": {str(t): _adequacy(pred, ref, t) for t in THRESHOLDS},
    }

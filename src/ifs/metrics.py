"""Error and calibration metrics.

Ward-Bond et al. (2026) metrics, for predicted and true lift vectors C_hat, C:
- MSE: mean over points and both components of (C_hat - C)^2 (as in their
  released notebook).
- angle error: arccos(C . C_hat / (|C| |C_hat|)), degrees (eqn 10).
- relative magnitude error: | |C_hat| - |C| | / |C| x 100 % (eqn 11).
They report medians (subscript 50) and 90th percentiles (subscript 90).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, spearmanr


def angle_error_deg(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(m,) angle between (m, 2) vectors, degrees; nan if either has zero length."""
    num = (pred * true).sum(1)
    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.clip(num / den, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def magnitude_error_pct(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(m,) relative magnitude error, percent; inf if |true| = 0."""
    mt = np.linalg.norm(true, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(np.linalg.norm(pred, axis=1) - mt) / mt * 100.0


def summary(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """MSE, median and 90th-percentile angle and magnitude errors, R^2 per component.

    Points with |C| = 0 are excluded from the angle and magnitude statistics.
    """
    ok = np.linalg.norm(true, axis=1) > 0
    ang = angle_error_deg(pred[ok], true[ok])
    mag = magnitude_error_pct(pred[ok], true[ok])
    r2 = [
        1 - ((pred[:, i] - true[:, i]) ** 2).sum() / ((true[:, i] - true[:, i].mean()) ** 2).sum()
        for i in range(2)
    ]
    return {
        "n": len(true),
        "mse": float(((pred - true) ** 2).mean()),
        "angle50": float(np.nanmedian(ang)),
        "angle90": float(np.nanpercentile(ang, 90)),
        "mag50": float(np.median(mag)),
        "mag90": float(np.percentile(mag, 90)),
        "r2x": float(r2[0]),
        "r2y": float(r2[1]),
    }


def interval_coverage(
    mean: np.ndarray, sd: np.ndarray, true: np.ndarray, level: float
) -> np.ndarray:
    """Fraction of points inside the central Gaussian ``level`` interval, per column.

    Args:
        mean, sd, true: (m, k) arrays.

    Returns:
        (k,) empirical coverage.
    """
    z = norm.ppf(0.5 + level / 2)
    inside = np.abs(true - mean) <= z * sd
    return inside.mean(axis=0)


def reliability_curve(
    mean: np.ndarray, sd: np.ndarray, true: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    """Empirical coverage of central intervals at each nominal level; (len(levels), k)."""
    return np.array([interval_coverage(mean, sd, true, lv) for lv in levels])


def spearman(u: np.ndarray, e: np.ndarray) -> float:
    """Spearman rank correlation between uncertainty and error."""
    return float(spearmanr(u, e).statistic)


def selective_curve(
    u: np.ndarray, e: np.ndarray, fractions: np.ndarray, stat: str = "median"
) -> np.ndarray:
    """Error statistic of the points kept when keeping the ``f`` least-uncertain fraction.

    Args:
        u: (m,) uncertainty; e: (m,) error; fractions: (q,) in (0, 1].

    Returns:
        (q,) error statistic (median or mean) of the kept points.
    """
    order = np.argsort(u)
    out = []
    for f in fractions:
        k = max(1, round(f * len(u)))
        kept = e[order[:k]]
        out.append(np.nanmedian(kept) if stat == "median" else np.nanmean(kept))
    return np.array(out)

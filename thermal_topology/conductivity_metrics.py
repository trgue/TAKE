"""Area-weighted evaluation for in-plane effective conductivity."""

from __future__ import annotations

import numpy as np


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = min(int(np.searchsorted(cumulative, q * cumulative[-1], side="left")), len(values) - 1)
    return float(values[order[index]])


def layout_conductivity_metrics(prediction: np.ndarray, golden: np.ndarray, areas: np.ndarray) -> dict[str, float | int]:
    """Report area-weighted tensor relative errors for one or more layouts."""
    prediction = np.asarray(prediction, dtype=float)
    golden = np.asarray(golden, dtype=float)
    areas = np.asarray(areas, dtype=float)
    if (golden.ndim != 2 or golden.shape[1] != 2 or not len(golden)
            or prediction.shape != golden.shape or areas.shape != (len(golden),)):
        raise ValueError("expected nonempty (n, 2) conductivities and (n,) areas")
    if not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(golden)):
        raise ValueError("conductivities must be finite")
    if not np.all(np.isfinite(areas)) or np.any(areas <= 0):
        raise ValueError("leaf areas must be finite and positive")
    scale = np.hypot(golden[:, 0], golden[:, 1])
    if np.any(scale == 0):
        raise ValueError("reference conductivity vectors must have nonzero norm")
    delta = prediction - golden
    error = np.hypot(delta[:, 0], delta[:, 1]) / scale
    return {
        "leaf_count": int(len(error)),
        "ATRE_percent": float(100.0 * np.average(error, weights=areas)),
        "P50_TRE_percent": float(100.0 * weighted_quantile(error, areas, 0.50)),
        "P90_TRE_percent": float(100.0 * weighted_quantile(error, areas, 0.90)),
        "P95_TRE_percent": float(100.0 * weighted_quantile(error, areas, 0.95)),
        "P99_TRE_percent": float(100.0 * weighted_quantile(error, areas, 0.99)),
        "A_at_10_percent": float(100.0 * areas[error <= 0.10].sum() / areas.sum()),
        "max_TRE_percent": float(100.0 * error.max()),
        "area_sum": float(areas.sum()),
    }

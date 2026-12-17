"""Outlier detection methods: Standard Deviation, IQR, Z-Score, Mahalanobis, and Isolation Forest."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def std_dev_outliers(
    series: pd.Series,
    n_std: float = 3.0,
) -> dict[str, Any]:
    """Detect outliers using the Standard Deviation method (mean +/- n_std * std)."""
    if n_std <= 0:
        raise ValueError("n_std must be positive.")
    values = pd.to_numeric(series, errors="coerce").astype(float)
    mean_val = float(values.mean())
    std_val = float(values.std(ddof=0))
    if std_val == 0 or np.isnan(std_val):
        scores = np.zeros(len(values), dtype=float)
        flags = np.zeros(len(values), dtype=int)
    else:
        scores = np.abs(values.to_numpy() - mean_val) / std_val
        flags = (scores > n_std).astype(int)

    lower = mean_val - n_std * std_val
    upper = mean_val + n_std * std_val
    return {
        "method": "Standard Deviation",
        "scores": np.nan_to_num(scores, nan=0.0),
        "flags": flags,
        "threshold": float(n_std),
        "bounds": (float(lower), float(upper)),
        "mean": mean_val,
        "std": std_val,
        "n_outliers": int(flags.sum()),
        "outlier_pct": float(flags.mean() * 100.0),
    }


def zscore_outliers(
    series: pd.Series,
    threshold: float = 3.0,
) -> dict[str, Any]:
    """Detect outliers using absolute Z-Score |z| > threshold."""
    if threshold <= 0:
        raise ValueError("Z-Score threshold must be positive.")
    result = std_dev_outliers(series, n_std=threshold)
    result["method"] = "Z-Score"
    return result


def iqr_outliers(
    series: pd.Series,
    factor: float = 1.5,
) -> dict[str, Any]:
    """Detect outliers using the Interquartile Range (IQR) fence method."""
    if factor <= 0:
        raise ValueError("IQR factor must be positive.")
    values = pd.to_numeric(series, errors="coerce").astype(float).to_numpy()
    q1 = float(np.nanpercentile(values, 25))
    q3 = float(np.nanpercentile(values, 75))
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr

    if iqr <= 0:
        scores = np.zeros(len(values), dtype=float)
        flags = np.zeros(len(values), dtype=int)
    else:
        below = np.maximum(0.0, (q1 - values) / iqr)
        above = np.maximum(0.0, (values - q3) / iqr)
        scores = np.maximum(below, above)
        flags = ((values < lower) | (values > upper)).astype(int)

    return {
        "method": "IQR",
        "scores": np.nan_to_num(scores, nan=0.0),
        "flags": flags,
        "threshold": float(factor),
        "bounds": (float(lower), float(upper)),
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "n_outliers": int(flags.sum()),
        "outlier_pct": float(flags.mean() * 100.0),
    }


def mahalanobis_outliers(
    X: pd.DataFrame | np.ndarray,
    threshold: float = 3.5,
) -> dict[str, Any]:
    """Compute multivariate Mahalanobis distance scores for anomaly detection."""
    if threshold <= 0:
        raise ValueError("Mahalanobis threshold must be positive.")
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError("X must be a 2D array with at least one feature.")
    mean = np.mean(arr, axis=0)
    cov = np.cov(arr, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    # Regularize covariance matrix for numerical stability
    cov_reg = cov + np.eye(cov.shape[0]) * 1e-6
    inv_cov = np.linalg.pinv(cov_reg)
    diff = arr - mean
    dist_sq = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    scores = np.sqrt(np.maximum(dist_sq, 0.0))
    flags = (scores > threshold).astype(int)
    return {
        "method": "Mahalanobis Distance",
        "scores": scores,
        "flags": flags,
        "threshold": float(threshold),
        "n_outliers": int(flags.sum()),
        "outlier_pct": float(flags.mean() * 100.0),
    }


def isolation_forest_outliers(
    X: pd.DataFrame | np.ndarray,
    contamination: float = 0.02,
    random_state: int = 42,
) -> dict[str, Any]:
    """Detect multivariate outliers using Isolation Forest."""
    if not (0 < contamination < 0.5):
        raise ValueError("contamination must be between 0 and 0.5.")
    arr = np.asarray(X, dtype=float)
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=150,
        n_jobs=-1,
    )
    preds = model.fit_predict(arr)
    # Higher positive score = more anomalous
    raw_scores = -model.decision_function(arr)
    threshold = float(-model.offset_ * 0 + np.quantile(raw_scores, 1.0 - contamination))
    flags = (preds == -1).astype(int)
    return {
        "method": "Isolation Forest",
        "scores": raw_scores,
        "flags": flags,
        "threshold": threshold,
        "contamination": float(contamination),
        "n_outliers": int(flags.sum()),
        "outlier_pct": float(flags.mean() * 100.0),
        "model": model,
    }

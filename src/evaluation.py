"""Evaluation metrics for classification, anomaly detection, clustering, and regression."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)


def evaluate_classification(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute confusion matrix, Precision, Recall, F1, Accuracy, ROC-AUC, and PR-AUC."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    unique_classes = np.unique(y_t)
    is_binary = len(unique_classes) == 2
    avg = "binary" if is_binary else "weighted"

    cm = confusion_matrix(y_t, y_p)
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "precision": float(precision_score(y_t, y_p, average=avg, zero_division=0)),
        "recall": float(recall_score(y_t, y_p, average=avg, zero_division=0)),
        "f1": float(f1_score(y_t, y_p, average=avg, zero_division=0)),
        "confusion_matrix": cm,
        "roc_auc": None,
        "pr_auc": None,
        "roc_curve": None,
        "pr_curve": None,
    }

    if y_score is not None and is_binary:
        scores = np.asarray(y_score, dtype=float)
        if scores.ndim == 2:
            scores = scores[:, 1]
        if len(np.unique(y_t)) == 2:
            fpr, tpr, roc_thresh = roc_curve(y_t, scores)
            prec_arr, rec_arr, pr_thresh = precision_recall_curve(y_t, scores)
            result["roc_auc"] = float(roc_auc_score(y_t, scores))
            result["pr_auc"] = float(average_precision_score(y_t, scores))
            result["roc_curve"] = (fpr, tpr, roc_thresh)
            result["pr_curve"] = (prec_arr, rec_arr, pr_thresh)

    return result


def evaluate_regression(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and SSE for regression predictions."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    sse = float(np.sum((y_t - y_p) ** 2))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    return {
        "mae": float(mean_absolute_error(y_t, y_p)),
        "rmse": rmse,
        "r2": float(r2_score(y_t, y_p)),
        "sse": sse,
    }


def compute_sse(X: pd.DataFrame | np.ndarray, labels: np.ndarray) -> float:
    """Compute Sum of Squared Errors (SSE) relative to cluster centroids."""
    arr = np.asarray(X, dtype=float)
    lbls = np.asarray(labels)
    total_sse = 0.0
    for cluster_id in np.unique(lbls):
        mask = lbls == cluster_id
        if not np.any(mask):
            continue
        pts = arr[mask]
        centroid = pts.mean(axis=0)
        total_sse += float(np.sum((pts - centroid) ** 2))
    return total_sse


def evaluate_clustering(
    X: pd.DataFrame | np.ndarray,
    labels: np.ndarray,
    silhouette_sample_cap: int = 3000,
) -> dict[str, Any]:
    """Compute SSE, cluster counts, and bounded-sample Silhouette score."""
    arr = np.asarray(X, dtype=float)
    lbls = np.asarray(labels)
    sse = compute_sse(arr, lbls)
    unique, counts = np.unique(lbls, return_counts=True)
    cluster_counts = {int(k): int(v) for k, v in zip(unique, counts)}

    sil: float | None = None
    if len(unique) > 1 and len(arr) > len(unique):
        if len(arr) > silhouette_sample_cap:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(arr), size=silhouette_sample_cap, replace=False)
            sil = float(silhouette_score(arr[idx], lbls[idx]))
        else:
            sil = float(silhouette_score(arr, lbls))

    return {
        "sse": float(sse),
        "silhouette": sil,
        "n_clusters": int(len(unique)),
        "cluster_counts": cluster_counts,
    }


def build_comparison_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Convert a mapping of method_name -> evaluation dict into a clean comparison table."""
    rows = []
    for name, metrics in results.items():
        rows.append(
            {
                "Method": name,
                "Accuracy": round(metrics.get("accuracy", 0.0), 4),
                "Precision": round(metrics.get("precision", 0.0), 4),
                "Recall": round(metrics.get("recall", 0.0), 4),
                "F1-Score": round(metrics.get("f1", 0.0), 4),
                "ROC-AUC": round(metrics["roc_auc"], 4) if metrics.get("roc_auc") is not None else np.nan,
                "PR-AUC": round(metrics["pr_auc"], 4) if metrics.get("pr_auc") is not None else np.nan,
            }
        )
    return pd.DataFrame(rows)

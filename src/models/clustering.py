"""Clustering algorithms: K-Means and Hierarchical Clustering with SSE tracking."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from src.evaluation import compute_sse, evaluate_clustering


def run_kmeans(
    X: pd.DataFrame | np.ndarray,
    n_clusters: int = 4,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit K-Means clustering and return labels, centroids, SSE, and silhouette score."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")
    arr = np.asarray(X, dtype=float)
    if len(arr) < n_clusters:
        raise ValueError("Number of samples must be >= n_clusters.")

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(arr)
    metrics = evaluate_clustering(arr, labels)
    metrics["inertia_sse"] = float(model.inertia_)

    return {
        "method": "K-Means",
        "labels": labels,
        "centroids": model.cluster_centers_,
        "metrics": metrics,
        "model": model,
    }


def compute_kmeans_elbow(
    X: pd.DataFrame | np.ndarray,
    k_values: list[int] | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute SSE (inertia) across a range of k values for the Elbow plot."""
    arr = np.asarray(X, dtype=float)
    ks = k_values or list(range(2, min(11, len(arr))))
    rows = []
    for k in ks:
        if k < 2 or k >= len(arr):
            continue
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(arr)
        rows.append({"k": int(k), "sse": float(km.inertia_)})
    return pd.DataFrame(rows)


def run_hierarchical(
    X: pd.DataFrame | np.ndarray,
    n_clusters: int = 4,
    linkage: str = "ward",
    max_samples: int = 3000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit Agglomerative Hierarchical Clustering (subsampling cleanly if dataset is huge)."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")
    if linkage not in {"ward", "complete", "average", "single"}:
        raise ValueError("linkage must be one of 'ward', 'complete', 'average', 'single'.")

    arr = np.asarray(X, dtype=float)
    sampled_idx: np.ndarray | None = None
    if len(arr) > max_samples:
        rng = np.random.default_rng(random_state)
        sampled_idx = np.sort(rng.choice(len(arr), size=max_samples, replace=False))
        fit_arr = arr[sampled_idx]
    else:
        fit_arr = arr

    if len(fit_arr) < n_clusters:
        raise ValueError("Number of samples must be >= n_clusters.")

    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(fit_arr)
    metrics = evaluate_clustering(fit_arr, labels)
    metrics["sse"] = compute_sse(fit_arr, labels)
    metrics["n_samples_fitted"] = int(len(fit_arr))

    return {
        "method": f"Hierarchical ({linkage})",
        "labels": labels,
        "sampled_indices": sampled_idx,
        "metrics": metrics,
        "model": model,
    }

"""Supervised classification and regression models."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


CLASSIFIER_REGISTRY = {
    "Logistic Regression": lambda **kw: LogisticRegression(
        max_iter=1000,
        class_weight=kw.get("class_weight", "balanced"),
        C=float(kw.get("C", 1.0)),
        random_state=42,
    ),
    "Decision Tree": lambda **kw: DecisionTreeClassifier(
        max_depth=kw.get("max_depth", 8),
        class_weight=kw.get("class_weight", "balanced"),
        random_state=42,
    ),
    "Random Forest": lambda **kw: RandomForestClassifier(
        n_estimators=int(kw.get("n_estimators", 120)),
        max_depth=kw.get("max_depth", 12),
        class_weight=kw.get("class_weight", "balanced"),
        random_state=42,
        n_jobs=-1,
    ),
    "K-Nearest Neighbors": lambda **kw: KNeighborsClassifier(
        n_neighbors=int(kw.get("n_neighbors", 7)),
        n_jobs=-1,
    ),
}

REGRESSOR_REGISTRY = {
    "Linear Regression": lambda **kw: LinearRegression(),
    "Ridge Regression": lambda **kw: Ridge(alpha=float(kw.get("alpha", 1.0))),
    "Decision Tree Regressor": lambda **kw: DecisionTreeRegressor(
        max_depth=kw.get("max_depth", 8),
        random_state=42,
    ),
    "Random Forest Regressor": lambda **kw: RandomForestRegressor(
        n_estimators=int(kw.get("n_estimators", 100)),
        max_depth=kw.get("max_depth", 12),
        random_state=42,
        n_jobs=-1,
    ),
    "KNN Regressor": lambda **kw: KNeighborsRegressor(
        n_neighbors=int(kw.get("n_neighbors", 7)),
        n_jobs=-1,
    ),
}


def train_classifier(
    method_name: str,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    threshold: float = 0.5,
    **params: Any,
) -> dict[str, Any]:
    """Fit a named classifier and return predicted classes and probability scores."""
    if method_name not in CLASSIFIER_REGISTRY:
        raise ValueError(f"Unknown classifier '{method_name}'. Available: {list(CLASSIFIER_REGISTRY)}")

    model = CLASSIFIER_REGISTRY[method_name](**params)
    model.fit(X_train, y_train)

    y_proba: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        proba_matrix = model.predict_proba(X_test)
        if proba_matrix.shape[1] == 2:
            y_proba = proba_matrix[:, 1]
            y_pred = (y_proba >= threshold).astype(int)
        else:
            y_proba = proba_matrix
            y_pred = model.predict(X_test)
    else:
        y_pred = model.predict(X_test)

    return {
        "method": method_name,
        "model": model,
        "y_pred": y_pred,
        "y_score": y_proba,
    }


def train_regressor(
    method_name: str,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    **params: Any,
) -> dict[str, Any]:
    """Fit a named regressor and return numerical predictions."""
    if method_name not in REGRESSOR_REGISTRY:
        raise ValueError(f"Unknown regressor '{method_name}'. Available: {list(REGRESSOR_REGISTRY)}")

    model = REGRESSOR_REGISTRY[method_name](**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "method": method_name,
        "model": model,
        "y_pred": y_pred,
    }

"""Automated tests covering data loading, preprocessing, modeling, and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataValidationError, detect_schema, is_retail_dataset, load_csv, load_default_dataset
from src.evaluation import compute_sse, evaluate_classification, evaluate_clustering, evaluate_regression
from src.models.association_rules import run_apriori
from src.models.clustering import compute_kmeans_elbow, run_hierarchical, run_kmeans
from src.models.outlier_detection import (
    iqr_outliers,
    isolation_forest_outliers,
    mahalanobis_outliers,
    std_dev_outliers,
    zscore_outliers,
)
from src.models.supervised import train_classifier, train_regressor
from src.preprocessing import (
    build_customer_rfm,
    build_feature_matrices,
    build_transaction_basket,
    clean_generic_dataset,
    clean_retail_dataset,
    missingness_report,
)


@pytest.fixture(scope="module")
def sample_retail_df() -> pd.DataFrame:
    return load_default_dataset(full=False)


def test_load_default_dataset_and_schema(sample_retail_df: pd.DataFrame) -> None:
    assert not sample_retail_df.empty
    assert is_retail_dataset(sample_retail_df)
    schema = detect_schema(sample_retail_df)
    assert schema["is_retail"] is True
    assert schema["n_rows"] == len(sample_retail_df)


def test_load_csv_validation_errors(tmp_path) -> None:
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_csv(empty_file)

    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "does_not_exist.csv")


def test_clean_retail_dataset_and_missingness(sample_retail_df: pd.DataFrame) -> None:
    miss = missingness_report(sample_retail_df)
    assert set(["column", "missing_count", "missing_pct"]).issubset(miss.columns)

    cleaned, audit = clean_retail_dataset(sample_retail_df.head(5000))
    assert audit.duplicates_removed >= 0
    assert (cleaned["UnitPrice"] > 0).all()
    assert set(cleaned["IsCancelled"].unique()).issubset({0, 1})
    assert "AbsTotal" in cleaned.columns
    assert "CustomerID" not in cleaned.columns


def test_clean_generic_dataset_and_feature_scaling() -> None:
    df = pd.DataFrame(
        {
            "CustomerID": [1, 2, 3, 4, 5, 6],
            "Age": [25.0, np.nan, 35.0, 45.0, 29.0, 50.0],
            "City": [" cairo ", "Giza", "cairo", None, "Alex", "Giza"],
            "Target": [0, 1, 0, 1, 0, 1],
        }
    )
    cleaned, summary = clean_generic_dataset(df, target_col="Target")
    assert cleaned.isnull().sum().sum() == 0
    assert "CustomerID" not in cleaned.columns

    std_bundle = build_feature_matrices(cleaned, ["Age", "City"], target_col="Target", scaling="standard")
    mm_bundle = build_feature_matrices(cleaned, ["Age", "City"], target_col="Target", scaling="minmax")
    raw_bundle = build_feature_matrices(cleaned, ["Age", "City"], target_col="Target", scaling="none")

    assert std_bundle["X_train"].shape == raw_bundle["X_train"].shape
    assert mm_bundle["X_train"]["Age"].min() >= -1e-9
    assert mm_bundle["X_train"]["Age"].max() <= 1.0 + 1e-9


def test_outlier_detectors(sample_retail_df: pd.DataFrame) -> None:
    cleaned, _ = clean_retail_dataset(sample_retail_df.head(4000))
    s = cleaned["AbsTotal"]

    r_std = std_dev_outliers(s, n_std=3.0)
    r_iqr = iqr_outliers(s, factor=1.5)
    r_z = zscore_outliers(s, threshold=3.0)
    r_maha = mahalanobis_outliers(cleaned[["AbsQuantity", "UnitPrice", "AbsTotal"]], threshold=3.5)
    r_iso = isolation_forest_outliers(cleaned[["AbsQuantity", "UnitPrice", "AbsTotal"]], contamination=0.02)

    for res in [r_std, r_iqr, r_z, r_maha, r_iso]:
        assert len(res["flags"]) == len(cleaned)
        assert len(res["scores"]) == len(cleaned)
        assert set(np.unique(res["flags"])).issubset({0, 1})


def test_classifiers_and_regressors(sample_retail_df: pd.DataFrame) -> None:
    cleaned, _ = clean_retail_dataset(sample_retail_df.head(6000))
    feats = ["AbsQuantity", "UnitPrice", "AbsTotal", "HasCustomerID", "IsSpecialCode", "Hour", "CountryGroup"]
    bundle = build_feature_matrices(cleaned, feats, target_col="IsCancelled", scaling="standard")

    for name in ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors"]:
        out = train_classifier(name, bundle["X_train"], bundle["y_train"], bundle["X_test"])
        ev = evaluate_classification(bundle["y_test"], out["y_pred"], out["y_score"])
        assert 0.0 <= ev["accuracy"] <= 1.0
        assert ev["confusion_matrix"].shape == (2, 2)
        assert ev["roc_auc"] is not None

    reg_bundle = build_feature_matrices(
        cleaned, ["AbsQuantity", "UnitPrice", "Hour"], target_col="AbsTotal", scaling="standard"
    )
    reg_out = train_regressor("Random Forest Regressor", reg_bundle["X_train"], reg_bundle["y_train"], reg_bundle["X_test"])
    reg_ev = evaluate_regression(reg_bundle["y_test"], reg_out["y_pred"])
    assert reg_ev["rmse"] >= 0.0
    assert reg_ev["sse"] >= 0.0


def test_clustering_and_apriori(sample_retail_df: pd.DataFrame) -> None:
    rfm = build_customer_rfm(sample_retail_df)
    mat = build_feature_matrices(rfm, ["Recency", "Frequency", "Monetary"], target_col=None, scaling="standard")["X"]

    km = run_kmeans(mat, n_clusters=3)
    hier = run_hierarchical(mat, n_clusters=3, linkage="ward", max_samples=500)
    elbow = compute_kmeans_elbow(mat, k_values=[2, 3, 4])

    assert km["metrics"]["sse"] > 0
    assert hier["metrics"]["sse"] > 0
    assert compute_sse(mat, km["labels"]) == pytest.approx(km["metrics"]["inertia_sse"], rel=1e-4)
    assert len(elbow) == 3

    basket = build_transaction_basket(sample_retail_df, top_n_items=50, max_invoices=1500)
    ap = run_apriori(basket, min_support=0.02, min_confidence=0.35, min_lift=1.1)
    assert ap["n_itemsets"] > 0
    assert ap["n_rules"] > 0
    assert {"support", "confidence", "lift"}.issubset(ap["rules"].columns)

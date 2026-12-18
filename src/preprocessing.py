"""Data cleaning, feature engineering, scaling, encoding, and basket preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler


@dataclass
class CleaningAudit:
    """Summary of transformations applied during data cleaning."""

    initial_rows: int
    initial_cols: int
    duplicates_removed: int
    missing_description_removed: int
    invalid_price_removed: int
    non_cancel_negative_qty_removed: int
    final_rows: int
    final_cols: int
    dropped_columns: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_rows": self.initial_rows,
            "initial_cols": self.initial_cols,
            "duplicates_removed": self.duplicates_removed,
            "missing_description_removed": self.missing_description_removed,
            "invalid_price_removed": self.invalid_price_removed,
            "non_cancel_negative_qty_removed": self.non_cancel_negative_qty_removed,
            "final_rows": self.final_rows,
            "final_cols": self.final_cols,
            "dropped_columns": self.dropped_columns,
            "notes": self.notes,
        }


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missing value counts and percentages per column."""
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / max(len(df), 1) * 100.0).round(2)
    report = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "missing_count": missing_count.values,
            "missing_pct": missing_pct.values,
            "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    return report.sort_values("missing_count", ascending=False).reset_index(drop=True)


def unify_text_columns(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Strip whitespace and normalize inconsistent spacing/casing in string columns."""
    out = df.copy()
    target_cols = (
        columns
        if columns is not None
        else out.select_dtypes(include=["object", "string"]).columns.tolist()
    )
    for col in target_cols:
        if col not in out.columns:
            continue
        mask = out[col].notna()
        cleaned = (
            out.loc[mask, col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        # Unify Country / categorical case inconsistencies while keeping readable labels
        if col.lower() == "country":
            cleaned = cleaned.replace({"EIRE": "Ireland", "RSA": "South Africa", "Unspecified": "Unknown"})
        out.loc[mask, col] = cleaned
    return out


def clean_retail_dataset(
    df: pd.DataFrame,
    customer_impute_strategy: str = "median",
    keep_invoice_col: bool = False,
) -> tuple[pd.DataFrame, CleaningAudit]:
    """Clean and feature-engineer the UCI Online Retail dataset.

    Steps implemented per project specification:
    1. Parse timestamps and extract leak-free cancellation anomaly label (IsCancelled).
    2. Strip whitespace and unify categorical text entries (Description, Country).
    3. Detect and drop exact duplicate rows.
    4. Remove rows missing Description (cannot identify item); extract HasCustomerID
       and demonstrate SimpleImputer on skewed CustomerID before dropping ID columns.
    5. Remove clear data errors (UnitPrice <= 0, and non-cancellation Quantity <= 0)
       while retaining valid extreme bulk orders and cancellations for anomaly detection.
    6. Drop constant or ID-like columns (StockCode, InvoiceNo unless requested) after
       deriving clean numeric/time/categorical features.
    """
    initial_rows, initial_cols = df.shape
    work = df.copy()
    notes: list[str] = []

    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    work = work.dropna(subset=["InvoiceDate"])

    work = unify_text_columns(work, ["InvoiceNo", "StockCode", "Description", "Country"])

    # Target: operational anomaly (cancelled invoice starting with 'C')
    work["IsCancelled"] = work["InvoiceNo"].astype(str).str.upper().str.startswith("C").astype(int)

    # Exact duplicates
    before_dupes = len(work)
    work = work.drop_duplicates().copy()
    duplicates_removed = before_dupes - len(work)

    # Missing Description rows cannot be mapped to products
    before_desc = len(work)
    work = work.dropna(subset=["Description"]).copy()
    missing_desc_removed = before_desc - len(work)

    # Indicator for missing CustomerID + SimpleImputer demonstration
    work["HasCustomerID"] = work["CustomerID"].notna().astype(int)
    if "CustomerID" in work.columns and work["CustomerID"].notna().any():
        imputer = SimpleImputer(strategy=customer_impute_strategy)
        work["CustomerID_Imputed"] = imputer.fit_transform(work[["CustomerID"]]).ravel()
        notes.append(f"Imputed CustomerID with SimpleImputer(strategy='{customer_impute_strategy}') and saved HasCustomerID indicator.")

    # Clear data errors vs valid extreme anomalies:
    # 1) UnitPrice <= 0 are pricing errors / bad debt adjustments
    before_price = len(work)
    work = work[work["UnitPrice"] > 0].copy()
    invalid_price_removed = before_price - len(work)

    # 2) Non-cancellation rows with Quantity <= 0 are inventory adjustment errors;
    #    cancellations (IsCancelled == 1) legitimately have negative Quantity.
    before_qty = len(work)
    work = work[(work["Quantity"] > 0) | (work["IsCancelled"] == 1)].copy()
    non_cancel_neg_removed = before_qty - len(work)

    # Leak-free engineered features (never pass signed Quantity directly to predict IsCancelled)
    work["AbsQuantity"] = work["Quantity"].abs().astype(float)
    work["AbsTotal"] = (work["AbsQuantity"] * work["UnitPrice"]).astype(float)
    work["SignedTotal"] = (work["Quantity"] * work["UnitPrice"]).astype(float)
    work["Hour"] = work["InvoiceDate"].dt.hour.astype(int)
    work["DayOfWeek"] = work["InvoiceDate"].dt.dayofweek.astype(int)
    work["Month"] = work["InvoiceDate"].dt.month.astype(int)
    work["DescLength"] = work["Description"].astype(str).str.len().astype(int)
    work["IsSpecialCode"] = (~work["StockCode"].astype(str).str[0].str.isdigit()).astype(int)
    work["CountryGroup"] = np.where(
        work["Country"] == "United Kingdom",
        "United Kingdom",
        np.where(work["Country"].isin(["Germany", "France", "Ireland", "Spain", "Netherlands", "Belgium", "Switzerland", "Portugal"]), "Europe", "Other"),
    )

    # Drop constant columns if any
    constant_cols = [c for c in work.columns if work[c].nunique(dropna=False) <= 1]
    dropped_cols = ["CustomerID", "CustomerID_Imputed", "StockCode"]
    if not keep_invoice_col:
        dropped_cols.append("InvoiceNo")
    dropped_cols = [c for c in dict.fromkeys(dropped_cols + constant_cols) if c in work.columns]

    cleaned = work.drop(columns=dropped_cols).reset_index(drop=True)
    notes.append("Retained valid extreme bulk orders and cancellations for anomaly/classification modeling.")

    audit = CleaningAudit(
        initial_rows=int(initial_rows),
        initial_cols=int(initial_cols),
        duplicates_removed=int(duplicates_removed),
        missing_description_removed=int(missing_desc_removed),
        invalid_price_removed=int(invalid_price_removed),
        non_cancel_negative_qty_removed=int(non_cancel_neg_removed),
        final_rows=int(cleaned.shape[0]),
        final_cols=int(cleaned.shape[1]),
        dropped_columns=dropped_cols,
        notes=notes,
    )
    return cleaned, audit


def clean_generic_dataset(
    df: pd.DataFrame,
    target_col: str | None = None,
    numeric_impute: str = "median",
    categorical_impute: str = "most_frequent",
    drop_id_cols: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean an arbitrary uploaded tabular CSV using standard preprocessing steps."""
    if df.empty:
        raise ValueError("Cannot clean an empty DataFrame.")

    work = df.copy()
    initial_rows = len(work)
    work = unify_text_columns(work)

    before_dupes = len(work)
    work = work.drop_duplicates().copy()
    dupes_removed = before_dupes - len(work)

    # Drop constant columns and all-null columns
    dropped_cols: list[str] = []
    for col in list(work.columns):
        if col == target_col:
            continue
        if work[col].isna().all() or work[col].nunique(dropna=True) <= 1:
            dropped_cols.append(col)
        elif drop_id_cols and (
            col.lower() in {"id", "invoiceno", "customerid"}
            or (col.lower().endswith("id") and work[col].nunique(dropna=True) > 0.8 * len(work))
        ):
            dropped_cols.append(col)

    if dropped_cols:
        work = work.drop(columns=dropped_cols)

    if target_col and target_col in work.columns:
        work = work.dropna(subset=[target_col]).copy()

    num_cols = [c for c in work.select_dtypes(include=["number"]).columns if c != target_col]
    cat_cols = [c for c in work.select_dtypes(include=["object", "category", "string"]).columns if c != target_col]

    if num_cols:
        num_imputer = SimpleImputer(strategy=numeric_impute)
        work[num_cols] = num_imputer.fit_transform(work[num_cols])

    if cat_cols:
        work[cat_cols] = work[cat_cols].astype(object).where(work[cat_cols].notna(), np.nan)
        cat_imputer = SimpleImputer(strategy=categorical_impute, missing_values=np.nan)
        work[cat_cols] = cat_imputer.fit_transform(work[cat_cols])

    work = work.reset_index(drop=True)
    summary = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": int(dupes_removed),
        "dropped_columns": dropped_cols,
        "final_rows": int(work.shape[0]),
        "final_cols": int(work.shape[1]),
    }
    return work, summary


def build_feature_matrices(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str | None = None,
    scaling: str = "standard",
    categorical_encoding: str = "onehot",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Build unscaled or scaled feature matrices via ColumnTransformer.

    Parameters
    ----------
    scaling:
        One of ``'none'``, ``'standard'``, or ``'minmax'``.
    categorical_encoding:
        One of ``'onehot'`` or ``'label'``.
    """
    if scaling not in {"none", "standard", "minmax"}:
        raise ValueError("scaling must be 'none', 'standard', or 'minmax'.")
    if categorical_encoding not in {"onehot", "label"}:
        raise ValueError("categorical_encoding must be 'onehot' or 'label'.")

    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Feature columns not found: {missing_cols}")

    X = df[feature_cols].copy()
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    if categorical_encoding == "label" and cat_cols:
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        num_cols = list(feature_cols)
        cat_cols = []

    if scaling == "standard":
        num_transformer: Any = StandardScaler()
    elif scaling == "minmax":
        num_transformer = MinMaxScaler()
    else:
        num_transformer = "passthrough"

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", num_transformer, num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if target_col is None:
        X_arr = preprocessor.fit_transform(X)
        feat_names = _extract_feature_names(preprocessor, num_cols, cat_cols)
        return {
            "X": pd.DataFrame(X_arr, columns=feat_names, index=df.index),
            "preprocessor": preprocessor,
            "feature_names": feat_names,
        }

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    y_raw = df[target_col].copy()
    label_encoder: LabelEncoder | None = None
    if y_raw.dtype == object or str(y_raw.dtype) in {"category", "str"}:
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y_raw.astype(str)), index=df.index, name=target_col)
    else:
        y = y_raw

    stratify = y if y.nunique() <= 20 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=stratify, random_state=random_state
    )

    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr = preprocessor.transform(X_test)
    feat_names = _extract_feature_names(preprocessor, num_cols, cat_cols)

    return {
        "X_train": pd.DataFrame(X_train_arr, columns=feat_names, index=X_train.index),
        "X_test": pd.DataFrame(X_test_arr, columns=feat_names, index=X_test.index),
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_names": feat_names,
        "label_encoder": label_encoder,
    }


def _extract_feature_names(
    preprocessor: ColumnTransformer, num_cols: list[str], cat_cols: list[str]
) -> list[str]:
    names: list[str] = list(num_cols)
    if cat_cols and "cat" in preprocessor.named_transformers_:
        ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
        names.extend(ohe.get_feature_names_out(cat_cols).tolist())
    return names


def build_customer_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate valid retail transactions into customer-level RFM features for clustering."""
    required = {"CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"}
    if not required.issubset(df.columns):
        raise ValueError(f"RFM aggregation requires columns: {sorted(required)}")

    valid = df.dropna(subset=["CustomerID", "Description"]).copy()
    valid["InvoiceDate"] = pd.to_datetime(valid["InvoiceDate"], errors="coerce")
    valid = valid[(valid["Quantity"] > 0) & (valid["UnitPrice"] > 0) & valid["InvoiceDate"].notna()].copy()
    valid["TotalPrice"] = valid["Quantity"] * valid["UnitPrice"]

    ref_date = valid["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        valid.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: (ref_date - s.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
            TotalItems=("Quantity", "sum"),
            UniqueProducts=("Description", "nunique"),
        )
        .reset_index()
    )
    rfm["AvgOrderValue"] = rfm["Monetary"] / rfm["Frequency"].clip(lower=1)
    return rfm


def build_transaction_basket(
    df: pd.DataFrame,
    invoice_col: str = "InvoiceNo",
    item_col: str = "Description",
    qty_col: str | None = "Quantity",
    top_n_items: int = 80,
    max_invoices: int = 4000,
) -> pd.DataFrame:
    """Convert retail transaction rows into a boolean one-hot basket table for Apriori."""
    if invoice_col not in df.columns or item_col not in df.columns:
        raise ValueError(f"Basket requires '{invoice_col}' and '{item_col}' columns.")

    work = df.dropna(subset=[invoice_col, item_col]).copy()
    work = unify_text_columns(work, [invoice_col, item_col])

    # Exclude cancellations and non-positive lines when quantity is present
    work = work[~work[invoice_col].astype(str).str.upper().str.startswith("C")]
    if qty_col and qty_col in work.columns:
        work = work[work[qty_col] > 0]

    # Exclude non-merchandise service codes if StockCode is present
    if "StockCode" in work.columns:
        work = work[~work["StockCode"].astype(str).isin(["POST", "DOT", "M", "BANK CHARGES", "PADS", "C2"])]

    top_items = work[item_col].value_counts().head(top_n_items).index
    work = work[work[item_col].isin(top_items)]

    if work[invoice_col].nunique() > max_invoices:
        sampled_invoices = work[invoice_col].drop_duplicates().head(max_invoices)
        work = work[work[invoice_col].isin(sampled_invoices)]

    if work.empty:
        raise ValueError("No valid positive transactions remain to build an association basket.")

    if qty_col and qty_col in work.columns:
        basket = (
            work.groupby([invoice_col, item_col])[qty_col]
            .sum()
            .unstack(fill_value=0)
            > 0
        )
    else:
        basket = (
            work.assign(_present=1)
            .groupby([invoice_col, item_col])["_present"]
            .max()
            .unstack(fill_value=0)
            > 0
        )
    return basket.astype(bool)

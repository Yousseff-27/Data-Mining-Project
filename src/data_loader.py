"""Data loading and schema detection utilities for retail and generic CSV datasets."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail_nov2011.csv"
FULL_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail.csv"

RETAIL_REQUIRED_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "Country",
}


class DataValidationError(ValueError):
    """Raised when an input dataset fails structural or content validation."""


def load_csv(source: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Load a CSV file from a path or file-like buffer with encoding fallback.

    Parameters
    ----------
    source:
        Filesystem path or uploaded file buffer.

    Returns
    -------
    pd.DataFrame
        Validated non-empty DataFrame.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if path.stat().st_size == 0:
            raise DataValidationError(f"Dataset file is empty: {path}")

    last_exc: Exception | None = None
    df: pd.DataFrame | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_exc = exc
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError("The provided CSV file contains no data.") from exc

    if df is None:
        raise DataValidationError(
            "Unable to decode CSV file using UTF-8 or Latin-1 encoding."
        ) from last_exc

    if df.empty or df.shape[1] == 0:
        raise DataValidationError("Loaded dataset is empty or has no columns.")

    return df


def load_default_dataset(full: bool = False) -> pd.DataFrame:
    """Load the bundled UCI Online Retail dataset (November 2011 slice or full).

    Parameters
    ----------
    full:
        If True, load the full 541,909-row UCI Online Retail CSV when present;
        otherwise load the fast 84,711-row November 2011 real slice.
    """
    target_path = FULL_DATASET_PATH if full else DEFAULT_SAMPLE_PATH
    if not target_path.exists():
        fallback = DEFAULT_SAMPLE_PATH if full else FULL_DATASET_PATH
        if fallback.exists():
            target_path = fallback
        else:
            raise FileNotFoundError(
                f"Default dataset not found at {target_path}. "
                "Please place online_retail_nov2011.csv or online_retail.csv in data/raw/."
            )
    return load_csv(target_path)


def is_retail_dataset(df: pd.DataFrame) -> bool:
    """Return True if the DataFrame matches the UCI Online Retail schema."""
    return RETAIL_REQUIRED_COLUMNS.issubset(set(df.columns))


def detect_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect column types, candidate IDs, and dataset metadata."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime"]).columns.tolist()

    id_like_cols: list[str] = []
    for col in df.columns:
        lower = col.lower()
        if lower.endswith("id") or lower in {"id", "invoiceno", "stockcode"}:
            id_like_cols.append(col)
        elif df[col].nunique(dropna=True) == len(df) and len(df) > 20 and col not in numeric_cols:
            id_like_cols.append(col)

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "id_like_cols": id_like_cols,
        "is_retail": is_retail_dataset(df),
    }

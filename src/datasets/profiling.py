"""Initial feature labels describe the data without mutating its values or dtype."""

import re

import pandas as pd
from pandas.api import types

MAX_PREVIEW_ROWS = 500
MAX_PREVIEW_COLUMNS = 50


def classify_feature(series: pd.Series, name: str) -> tuple[str, str]:
    values = series.dropna()
    if values.empty:
        return "other", "No non-null values to classify"
    if types.is_bool_dtype(series.dtype):
        return "boolean", "Boolean storage type"
    if types.is_datetime64_any_dtype(series.dtype):
        return "datetime", "Datetime storage type"
    identifier = bool(re.search(r"(^|[_\s-])(id|code|zip|zipcode|postal)([_\s-]|$)", name.lower()))
    if types.is_numeric_dtype(series.dtype):
        unique = values.nunique()
        if identifier:
            return "categorical", "Name suggests an identifier or code; review this estimate"
        integral = types.is_integer_dtype(series.dtype) or bool((values % 1 == 0).all())
        if integral and unique <= 20 and unique / len(values) <= 0.05:
            return "categorical", "Repeated integer values (≤20 distinct, ≤5% of non-null rows); review"
        return "numerical", "Numeric values; semantic meaning still requires review"
    if types.is_string_dtype(series.dtype) or types.is_object_dtype(series.dtype):
        text = values.astype("string").str.strip()
        if text.str.lower().isin(["true", "false", "yes", "no"]).all():
            return "boolean", "Boolean-like text; original values retained"
        # ISO-only avoids guessing ambiguous dates such as 01/02/03 or numeric IDs.
        iso = text.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?")
        if iso.all() and pd.to_datetime(text, format="ISO8601", errors="coerce", utc=True).notna().all():
            return "datetime", "Valid ISO date/time text; original values retained"
        return "categorical", "Text or mixed values; may include identifiers or free text"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical", "Categorical storage type"
    return "other", "No initial classification rule applies"


def profile_columns(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for name, series in frame.items():
        feature, reason = classify_feature(series, str(name))
        records.append({
            "Column": name, "Data type": str(series.dtype),
            "Non-null": int(series.count()), "Missing": int(series.isna().sum()),
            "Unique": int(series.nunique(dropna=True)), "Feature type": feature,
            "Classification basis": reason,
        })
    return pd.DataFrame(records)


def preview_rows(frame: pd.DataFrame, rows: int, columns: list[str]) -> pd.DataFrame:
    """Bound rows and columns server-side, not only through widget constraints."""
    selected = [name for name in columns if name in frame.columns][:MAX_PREVIEW_COLUMNS]
    return frame.loc[:, selected].head(max(1, min(int(rows), MAX_PREVIEW_ROWS)))

"""Descriptive quality analysis. No cleaning, inference models, or UI dependencies."""

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype

from src.datasets.profiling import profile_columns


@dataclass(frozen=True)
class QualityThresholds:
    high_missing_pct: float = 30.0
    identifier_unique_ratio: float = 0.98
    identifier_min_values: int = 20
    high_cardinality_count: int = 50
    high_cardinality_ratio: float = 0.5
    type_match_ratio: float = 0.9
    top_categories: int = 10

    def __post_init__(self):
        if not 0 < self.high_missing_pct <= 100:
            raise ValueError("Missingness threshold must be in (0, 100].")
        for value in (self.identifier_unique_ratio, self.high_cardinality_ratio, self.type_match_ratio):
            if not 0 < value <= 1:
                raise ValueError("Ratio thresholds must be in (0, 1].")
        if min(self.identifier_min_values, self.high_cardinality_count, self.top_categories) < 1:
            raise ValueError("Count thresholds must be positive.")


DEFAULT_THRESHOLDS = QualityThresholds()


@dataclass
class QualityReport:
    thresholds: QualityThresholds
    missing_total: int
    missing_pct: float
    duplicate_rows: int
    duplicate_pct: float
    columns: pd.DataFrame
    numerical: pd.DataFrame
    categorical: pd.DataFrame
    distributions: dict[str, pd.DataFrame]
    warnings: pd.DataFrame


def finite_quantiles(values, probabilities):
    """Linear interpolation without subtracting opposite-sign extreme endpoints."""
    ordered = np.sort(np.asarray(values, dtype=float))
    if not len(ordered) or not np.isfinite(ordered).all():
        raise ValueError('Quantiles require finite observations.')
    positions = np.asarray(probabilities, dtype=float) * (len(ordered)-1)
    lower, upper = np.floor(positions).astype(int), np.ceil(positions).astype(int)
    weight = positions-lower
    with np.errstate(over='ignore', invalid='ignore'):
        result = (1-weight)*ordered[lower] + weight*ordered[upper]
    if not np.isfinite(result).all():
        raise ValueError('Quantile boundaries cannot be represented safely.')
    return result


def numeric_statistics(series: pd.Series) -> dict:
    # Exclude infinities from descriptive statistics but report them as a quality issue.
    values = series.dropna()
    values = values[~values.isin([float("inf"), float("-inf")])].astype("float64")
    count = len(values)
    result = {"Finite values": count}
    notes = []
    # Scale extreme magnitudes before reductions; ordinary datasets retain Pandas behavior.
    magnitude = float(values.abs().max()) if count else 0.
    scale = magnitude if magnitude > 1e150 else 1.
    scaled = values / scale
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        result['Mean'] = float(scaled.mean()*scale) if count else None
        result['Minimum'] = float(values.min()) if count else None
        result['Maximum'] = float(values.max()) if count else None
        result['Std deviation'] = float(scaled.std(ddof=1)*scale) if count >= 2 else None
        result['Skewness'] = float(scaled.skew()) if count >= 3 and values.nunique()>1 else None
    quantiles = [None]*3
    if count:
        try:
            quantiles = finite_quantiles(values, [.25,.5,.75]).tolist()
        except ValueError as exc:
            notes.append(str(exc))
    result.update({'25%':quantiles[0], '50%':quantiles[1], '75%':quantiles[2], 'Median':quantiles[1]})
    for key, value in list(result.items()):
        if value is not None and not np.isfinite(value):
            result[key] = None
            notes.append(f'{key} unavailable: result exceeds finite floating-point precision/range.')
    if not count:
        notes.append('Statistics unavailable: no finite observations.')
    elif count < 2:
        notes.append('Standard deviation unavailable: at least two finite observations are required.')
    if count < 3 or values.nunique() <= 1:
        notes.append('Skewness unavailable: at least three finite observations and variation are required.')
    result['Statistic notes'] = ' '.join(notes)
    return result


def analyze_quality(frame: pd.DataFrame, columns: pd.DataFrame | None = None,
                    thresholds: QualityThresholds = DEFAULT_THRESHOLDS) -> QualityReport:
    """Reuse basic counts; retain only compact summaries and top-N category counts."""
    basic = profile_columns(frame) if columns is None else columns
    rows = len(frame)
    missing_total = int(basic["Missing"].sum()) if not basic.empty else 0
    duplicates = int(frame.duplicated(keep="first").sum()) if rows and len(frame.columns) else 0
    details, numerical, categorical, warnings, distributions = [], [], [], [], {}

    def warn(check, column, finding, action):
        warnings.append({"Check": check, "Column": column, "Finding": finding, "Review": action})

    if duplicates:
        warn("Duplicate rows", "Dataset", f"{duplicates:,} repeated rows ({duplicates / rows * 100:.2f}%).",
             "Check whether repetitions are valid observations before removing anything.")
    for record in basic.to_dict("records"):
        name = record["Column"]
        series = frame[name]
        non_null, unique = int(record["Non-null"]), int(record["Unique"])
        missing_pct = record["Missing"] / rows * 100 if rows else 0.0
        constant = unique == 1
        feature = record["Feature type"]
        numeric = is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype)
        named_id = bool(re.search(r"(^|[_\s-])(id|uuid|guid|code|zip|zipcode|postal)([_\s-]|$)|Id$|ID$", str(name)))
        identifier = non_null > 0 and (named_id or (
            non_null >= thresholds.identifier_min_values and unique / non_null >= thresholds.identifier_unique_ratio
            and (feature == "categorical" or (numeric and bool((series.dropna() % 1 == 0).all())))
        ))
        high_cardinality = (feature == "categorical" and non_null > 0
                            and unique >= thresholds.high_cardinality_count
                            and unique / non_null >= thresholds.high_cardinality_ratio)
        issues = []
        if record["Missing"] and missing_pct >= thresholds.high_missing_pct:
            warn("High missingness", name, f"{missing_pct:.2f}% missing ({record['Missing']:,} rows).",
                 "Review collection gaps and whether this feature is usable.")
        if constant:
            warn("Constant feature", name, "One distinct non-null value.",
                 "May carry little information; missingness could still be meaningful.")
        if identifier:
            warn("Potential identifier", name, "Identifier-like name or near-unique discrete values.",
                 "Confirm its meaning; avoid treating an identifier as a measured quantity automatically.")
        if high_cardinality:
            warn("High cardinality", name, f"{unique:,} categories across {non_null:,} non-null values.",
                 "Check for identifiers, free text or inconsistent category labels.")
        if not non_null:
            issues.append("No observed values; type cannot be assessed")
        elif numeric:
            infinite = int(series.isin([float("inf"), float("-inf")]).sum())
            if infinite:
                issues.append(f"{infinite:,} infinite values; excluded from numerical statistics")
        elif feature == "categorical":
            values = series.dropna().astype("string").str.strip()
            numeric_ratio = float(pd.to_numeric(values, errors="coerce").notna().mean())
            date_shape = values.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?")
            date_ratio = float(pd.to_datetime(values.where(date_shape), format="ISO8601", errors="coerce", utc=True).notna().mean())
            boolean_ratio = float(values.str.lower().isin(["true", "false", "yes", "no"]).mean())
            if numeric_ratio >= thresholds.type_match_ratio:
                issues.append(f"{numeric_ratio:.0%} numeric-looking text; check formatting or mixed tokens")
            if date_ratio >= thresholds.type_match_ratio:
                issues.append(f"{date_ratio:.0%} ISO date/time values; check mixed or invalid dates")
            if boolean_ratio >= thresholds.type_match_ratio:
                issues.append(f"{boolean_ratio:.0%} boolean-like text; check inconsistent tokens")
        for issue in issues:
            warn("Potential type issue", name, issue, "Review source values; no conversion has been applied.")
        details.append({**record, "Missing %": missing_pct, "Constant": constant,
                        "Potential identifier": identifier, "High cardinality": high_cardinality,
                        "Type review": "; ".join(issues)})
        # Include all numeric storage, including integer IDs/encoded categories; annotate meaning separately.
        if numeric:
            numerical.append({"Column": name, "Feature estimate": feature, **numeric_statistics(series)})
        if feature in ("categorical", "boolean"):
            counts = series.value_counts(dropna=True)
            counts = counts[counts > 0]
            top = counts.head(thresholds.top_categories)
            categorical.append({"Column": name, "Unique categories": unique,
                                "Most frequent": str(counts.index[0]) if len(counts) else None,
                                "Frequency": int(counts.iloc[0]) if len(counts) else 0,
                                "Tied modes": int((counts == counts.iloc[0]).sum()) if len(counts) else 0,
                                "Non-null": non_null})
            distribution = [{"Category": str(category), "Count": int(count),
                             "% of non-null": count / non_null * 100, "Kind": "Category"}
                            for category, count in top.items()]
            remainder = int(counts.iloc[thresholds.top_categories:].sum())
            if remainder:
                distribution.append({"Category": f"Remaining {len(counts) - len(top):,} categories",
                                     "Count": remainder, "% of non-null": remainder / non_null * 100,
                                     "Kind": "Aggregate (not a category)"})
            distributions[name] = pd.DataFrame(distribution, columns=["Category", "Count", "% of non-null", "Kind"])
    return QualityReport(
        thresholds, missing_total, missing_total / frame.size * 100 if frame.size else 0.0,
        duplicates, duplicates / rows * 100 if rows else 0.0,
        pd.DataFrame(details), pd.DataFrame(numerical), pd.DataFrame(categorical), distributions,
        pd.DataFrame(warnings, columns=["Check", "Column", "Finding", "Review"]),
    )

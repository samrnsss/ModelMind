"""Session-local dataset cache. Pass st.session_state (or a dict in unit tests)."""

from dataclasses import dataclass, field
from hashlib import sha256
from typing import MutableMapping

import pandas as pd

from src.datasets.loading import ENCODINGS, load_csv, validate_file
from src.datasets.profiling import profile_columns
from src.datasets.quality import DEFAULT_THRESHOLDS, QualityReport, QualityThresholds, analyze_quality

ACTIVE_KEY = "modelmind_dataset"


@dataclass
class ActiveDataset:
    name: str
    fingerprint: str
    frame: pd.DataFrame
    columns: pd.DataFrame
    memory_bytes: int
    encoding: str
    renamed_columns: list[dict]
    quality_report: QualityReport | None = None
    eda_cache: dict = field(default_factory=dict)
    prepared_experiment: object | None = None


def get_quality_report(active: ActiveDataset, thresholds: QualityThresholds = DEFAULT_THRESHOLDS) -> QualityReport:
    """Lazy per-session cache; old in-memory Checkpoint 02 objects are supported."""
    report = getattr(active, "quality_report", None)
    if report is None or report.thresholds != thresholds:
        report = analyze_quality(active.frame, active.columns, thresholds)
        active.quality_report = report
    return report


def initialize_state(state: MutableMapping) -> None:
    state.setdefault(ACTIVE_KEY, None)
    state.setdefault("dataset_upload_generation", 0)
    state.setdefault("dataset_upload_error", None)


def replace_dataset(state: MutableMapping, name: str, data: bytes,
                    encoding: str = ENCODINGS[0]) -> ActiveDataset:
    """Commit only after both validation and profiling succeed; never lose good data."""
    initialize_state(state)
    validate_file(name, len(data))
    fingerprint = sha256(data).hexdigest() + ":" + encoding
    active = state[ACTIVE_KEY]
    if active is not None and active.fingerprint == fingerprint and active.name == name:
        state["dataset_upload_error"] = None
        return active
    loaded = load_csv(name, data, encoding)
    candidate = ActiveDataset(
        name=name, fingerprint=fingerprint, frame=loaded.frame,
        columns=profile_columns(loaded.frame),
        memory_bytes=int(loaded.frame.memory_usage(index=True, deep=True).sum()),
        encoding=loaded.encoding, renamed_columns=loaded.renamed_columns,
    )
    state[ACTIVE_KEY] = candidate
    state["dataset_upload_error"] = None
    # Remove controls before rendering a dataset with a different schema.
    for key in ("dataset_preview_columns", "dataset_preview_rows"):
        state.pop(key, None)
    return candidate


def clear_dataset(state: MutableMapping) -> None:
    initialize_state(state)
    state[ACTIVE_KEY] = None
    state["dataset_upload_error"] = None
    state["dataset_upload_generation"] += 1
    for key in ("dataset_preview_columns", "dataset_preview_rows"):
        state.pop(key, None)

"""Strict CSV ingestion. No Streamlit, file writes, or preprocessing pipelines."""

import codecs
import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import PurePath

import pandas as pd

MAX_FILE_MIB = 10
MAX_FILE_BYTES = MAX_FILE_MIB * 1024 * 1024
MAX_ROWS = 250_000
MAX_COLUMNS = 500
MAX_CELLS = 2_000_000
ENCODINGS = ("Auto (UTF-8 / UTF-16 BOM)", "Windows-1252")


class DatasetValidationError(ValueError):
    """A problem the user can resolve by changing the file or encoding."""


@dataclass
class LoadedCSV:
    frame: pd.DataFrame
    encoding: str
    renamed_columns: list[dict]


def validate_file(name: str, size: int) -> None:
    if PurePath(name).suffix.lower() != ".csv":
        raise DatasetValidationError("Choose a .csv file. Other file formats are not supported.")
    if size == 0:
        raise DatasetValidationError("This file is empty. Include a header and at least one data row.")
    if size > MAX_FILE_BYTES:
        raise DatasetValidationError(f"This file exceeds the {MAX_FILE_MIB} MiB limit. Upload a smaller CSV.")


def unique_headers(headers: list[str]) -> tuple[list[str], list[dict]]:
    """Reserve original names so a generated suffix never steals a later name."""
    reserved = {name.strip() for name in headers if name.strip()}
    used: set[str] = set()
    result, changes = [], []
    for position, original in enumerate(headers, start=1):
        base = original.strip() or f"column_{position}"
        name = base
        suffix = 2
        while name in used or (not original.strip() and name in reserved):
            name = f"{base}__{suffix}"
            suffix += 1
        if name != base:
            while name in reserved or name in used:
                name = f"{base}__{suffix}"
                suffix += 1
        used.add(name)
        result.append(name)
        if original != name:
            changes.append({"Position": position, "Original name": original, "Loaded name": name})
    return result, changes


def load_csv(name: str, data: bytes, encoding_choice: str = ENCODINGS[0]) -> LoadedCSV:
    validate_file(name, len(data))
    if data.startswith((b"PK\x03\x04", b"%PDF-", b"\x89PNG", b"\xff\xd8\xff", b"\xd0\xcf\x11\xe0", b"\x1f\x8b")):
        raise DatasetValidationError("This appears to be a binary document or archive, not a CSV. Export it as CSV first.")
    if encoding_choice not in ENCODINGS:
        raise DatasetValidationError("Select one of the supported encodings.")
    encoding = "cp1252" if encoding_choice == ENCODINGS[1] else "utf-8-sig"
    if encoding_choice == ENCODINGS[0] and data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    try:
        text = data.decode(encoding, errors="strict")
    except UnicodeError as exc:
        raise DatasetValidationError(
            "The file cannot be decoded with this encoding. Try Windows-1252 for a legacy CSV, "
            "or export it as UTF-8 and upload again."
        ) from exc
    if not text.strip():
        raise DatasetValidationError("This file has no content. Include a header and at least one data row.")
    if any(ord(char) < 32 and char not in "\r\n\t" for char in text):
        raise DatasetValidationError("The file contains binary/control characters. Export a plain-text CSV.")

    # Validate before Pandas can pad short records or reinterpret extra fields as an index.
    reader = csv.reader(StringIO(text, newline=""), strict=True)
    headers = None
    count = 0
    try:
        for row in reader:
            if not row:  # Ignore physically empty lines, not rows of empty fields.
                continue
            if headers is None:
                headers = row
                if len(headers) > MAX_COLUMNS:
                    raise DatasetValidationError(f"This CSV exceeds the {MAX_COLUMNS}-column limit.")
                if len(headers) == 1 and any(delimiter in headers[0] for delimiter in (";", "\t", "|")):
                    raise DatasetValidationError("Use a comma-separated CSV; this header appears to use another delimiter.")
                continue
            if len(row) != len(headers):
                raise DatasetValidationError(
                    f"Malformed CSV near line {reader.line_num}: expected {len(headers)} fields, found {len(row)}. "
                    "Check delimiters and quote fields containing commas."
                )
            count += 1
            if count > MAX_ROWS or count * len(headers) > MAX_CELLS:
                raise DatasetValidationError(
                    f"This CSV exceeds the workspace limit of {MAX_ROWS:,} rows or {MAX_CELLS:,} cells."
                )
    except csv.Error as exc:
        raise DatasetValidationError(
            f"Malformed CSV near line {reader.line_num}. Check quoting and unusually long fields."
        ) from exc
    if headers is None or count == 0:
        raise DatasetValidationError("No data rows found. Include a header and at least one data row.")
    names, changes = unique_headers(headers)
    try:
        frame = pd.read_csv(
            StringIO(text), header=0, names=names, index_col=False,
            dtype_backend="numpy_nullable", low_memory=False,
            keep_default_na=False, na_values=[""], on_bad_lines="error",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DatasetValidationError("The CSV could not be parsed. Check its header, delimiters and quoting.") from exc
    if len(frame) != count:
        raise DatasetValidationError("CSV records could not be read consistently. Remove whitespace-only lines and retry.")
    return LoadedCSV(frame, encoding, changes)

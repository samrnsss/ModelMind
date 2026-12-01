"""Dataset-specific presentation and widget callbacks; no parsing rules here."""

import streamlit as st

from src.datasets.loading import (
    ENCODINGS, MAX_FILE_MIB, MAX_ROWS, MAX_COLUMNS, MAX_CELLS,
    DatasetValidationError, validate_file,
)
from src.datasets.profiling import MAX_PREVIEW_COLUMNS, MAX_PREVIEW_ROWS, preview_rows
from src.datasets.state import ActiveDataset, clear_dataset, replace_dataset


def receive_upload(key: str) -> None:
    uploaded = st.session_state.get(key)
    if uploaded is None:
        return
    try:
        validate_file(uploaded.name, uploaded.size)
        replace_dataset(st.session_state, uploaded.name, uploaded.getvalue(),
                        st.session_state.get("dataset_encoding", ENCODINGS[0]))
    except DatasetValidationError as exc:
        st.session_state["dataset_upload_error"] = str(exc)
    except MemoryError:
        st.session_state["dataset_upload_error"] = "Not enough memory to load this file. Try a smaller CSV."
    finally:
        # A fresh widget releases the upload buffer and permits uploading the same file again.
        st.session_state["dataset_upload_generation"] += 1


def upload_panel(has_dataset: bool) -> None:
    with st.container(border=True, gap="medium"):
        st.subheader("Bring your data into focus" if not has_dataset else "Replace your dataset", anchor=False)
        st.caption(f"Comma-separated CSV · Header required · Up to {MAX_FILE_MIB} MiB per file")
        st.selectbox("File encoding", ENCODINGS, key="dataset_encoding", width=320,
                     help="Choose the encoding before uploading. Auto supports UTF-8 and UTF-16 with a byte-order mark.")
        key = f"dataset_upload_{st.session_state['dataset_upload_generation']}"
        st.file_uploader("Upload a CSV" if not has_dataset else "Upload a replacement CSV",
                         type=["csv"], max_upload_size=MAX_FILE_MIB, key=key,
                         on_change=receive_upload, args=(key,))
        st.caption(f"Workspace limits: {MAX_ROWS:,} rows, {MAX_COLUMNS:,} columns and {MAX_CELLS:,} cells. "
                   "A replacement becomes active only after validation succeeds.")


def dataset_summary(active: ActiveDataset) -> None:
    with st.container(border=True, gap="medium"):
        st.caption("ACTIVE DATASET / SESSION WORKSPACE")
        st.text(active.name)  # Treat filenames as text, not Markdown or HTML.
        with st.container(horizontal=True, horizontal_alignment="distribute"):
            st.metric("Rows", f"{len(active.frame):,}", width="content")
            st.metric("Columns", f"{len(active.frame.columns):,}", width="content")
            st.metric("Numerical", str((active.columns["Feature type"] == "numerical").sum()), width="content")
            st.metric("Categorical", str((active.columns["Feature type"] == "categorical").sum()), width="content")
            st.metric("Memory", f"{active.memory_bytes / 1024**2:,.2f} MiB", width="content")
        st.caption(f"DataFrame memory: {active.memory_bytes:,} bytes, including its index and string values. "
                   f"Decoded as {active.encoding}. Boolean, datetime and other columns are counted separately in the column explorer.")
        st.button("Remove dataset", icon=":material/delete:",
                  on_click=clear_dataset, args=(st.session_state,))
    if active.renamed_columns:
        st.warning("Some column names were blank, duplicated or had surrounding whitespace. Names were made unique; no columns were dropped.")
        with st.expander("Review column name changes"):
            st.dataframe(active.renamed_columns, hide_index=True, width="stretch")


def dataset_tables(active: ActiveDataset) -> None:
    st.header("A closer look", anchor=False)
    st.caption("Preview the first rows in file order. Table sorting applies only to this preview, not the full dataset.")
    rows = st.selectbox("Rows to preview", [10, 25, 50, 100, 250, MAX_PREVIEW_ROWS], index=1,
                        key="dataset_preview_rows", width=220)
    columns = list(active.frame.columns)
    selected = st.multiselect("Preview columns", columns, default=columns[:MAX_PREVIEW_COLUMNS],
                              max_selections=MAX_PREVIEW_COLUMNS, key="dataset_preview_columns",
                              help="Choose up to 50 columns. Scroll horizontally within the table to inspect wide data.")
    if selected:
        preview = preview_rows(active.frame, rows, selected)
        st.caption(f"Showing {len(preview):,} of {len(active.frame):,} rows · {len(preview.columns):,} of {len(columns):,} columns")
        st.dataframe(preview, hide_index=True, width="stretch", height=420)
    else:
        st.caption("Select at least one column to display the preview.")
    st.header("Column explorer", anchor=False)
    st.caption("Initial feature estimates, not preprocessing decisions. Unique counts exclude missing values. "
               "Only empty CSV fields are treated as missing; literal NA, N/A and NULL remain text.")
    st.dataframe(active.columns, hide_index=True, width="stretch", height=420,
                 column_config={"Column": st.column_config.TextColumn(pinned=True)})
    with st.expander("How feature types are estimated"):
        st.markdown(
            "- **Numerical:** numeric storage, unless an identifier or repeated-integer heuristic applies.\n"
            "- **Categorical:** text/mixed values, identifier-like names, or integers with at most 20 distinct values "
            "representing at most 5% of non-null rows.\n"
            "- **Boolean:** boolean storage or text containing only true/false/yes/no.\n"
            "- **Datetime:** datetime storage or consistently valid ISO date/time text. Ambiguous date formats stay categorical.\n"
            "- **Other:** all-null columns or unrecognized storage types.\n\n"
            "These estimates can be refined in later checkpoints. Pandas infers storage types when loading; "
            "numeric-looking fields may lose formatting such as leading zeros. No values are imputed, encoded or scaled."
        )

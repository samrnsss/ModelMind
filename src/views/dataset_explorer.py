"""Dataset Explorer composes UI; parsing, profiling and lifecycle live separately."""

import streamlit as st

from src.datasets.state import ACTIVE_KEY, initialize_state
from src.ui.components import page_header
from src.ui.dataset_explorer import dataset_summary, dataset_tables, upload_panel
from src.ui.dataset_quality import quality_panel

initialize_state(st.session_state)
page_header("Dataset Explorer", "Understand the data behind your next question.", "DATASET EXPLORER")
active = st.session_state[ACTIVE_KEY]
if active is None:
    upload_panel(has_dataset=False)
else:
    dataset_summary(active)
    with st.expander("Upload a replacement dataset"):
        upload_panel(has_dataset=True)

error = st.session_state["dataset_upload_error"]
if error:
    st.error(error)
    if active is not None:
        st.caption("Your previous dataset is still active and has not been changed.")

if active is None:
    st.header("Your dataset belongs here", anchor=False)
    st.markdown("Drop a CSV above to inspect its structure, preview its contents and explore each column.")
    st.caption("No dataset connected. Your file will stay in this session only; it is not saved to disk.")
else:
    preview_tab, quality_tab = st.tabs(["Preview & columns", "Quality & profiles"])
    with preview_tab:
        dataset_tables(active)
    with quality_tab:
        quality_panel(active)
    st.caption("Available across pages in this browser session. Reloading the browser or restarting the server may clear it.")

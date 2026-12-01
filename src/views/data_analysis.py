"""EDA page: reuse the active session dataset without loading or changing it."""
import streamlit as st

from src.datasets.state import ACTIVE_KEY
from src.ui.components import page_header
from src.ui.data_analysis import eda_workspace

page_header('Data Analysis', 'Explore distributions. Compare features. Find the next question.', 'DATA ANALYSIS')
active = st.session_state.get(ACTIVE_KEY)
if active is None:
    with st.container(border=True):
        st.header('Start with your dataset', anchor=False)
        st.markdown('Connect a CSV in Dataset Explorer to explore distributions and relationships here.')
        st.caption('No active dataset. Charts will only appear after you load your own data.')
        st.page_link('src/views/dataset_explorer.py', label='Open Dataset Explorer', icon=':material/arrow_forward:')
else:
    eda_workspace(active)

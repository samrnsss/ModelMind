"""Model Arena reads the current session; it never trains or evaluates models."""
import streamlit as st

from src.datasets.state import ACTIVE_KEY
from src.ui.components import page_header
from src.ui.model_arena import model_arena

page_header('Model Arena','Compare held-out performance. Understand the cost of each result.','MODEL ARENA')
model_arena(st.session_state.get(ACTIVE_KEY))

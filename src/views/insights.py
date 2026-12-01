"""Model explanations grounded in the active fitted experiment."""
import streamlit as st
from src.datasets.state import ACTIVE_KEY
from src.ui.components import page_header
from src.ui.insights import insights_workspace

page_header('Insights','Understand feature influence and examine held-out prediction errors.','INSIGHTS')
insights_workspace(st.session_state.get(ACTIVE_KEY))

"""Experiment setup and classification using the shared session dataset."""
import streamlit as st

from src.datasets.state import ACTIVE_KEY
from src.ui.components import page_header
from src.ui.experiments import experiment_setup

page_header('Experiments', 'Define your target. Prepare your features. Build on a sound foundation.', 'EXPERIMENTS')
active = st.session_state.get(ACTIVE_KEY)
if active is None:
    with st.container(border=True):
        st.header('Start with a dataset', anchor=False)
        st.markdown('Upload a CSV in Dataset Explorer before configuring an experiment.')
        st.page_link('src/views/dataset_explorer.py', label='Open Dataset Explorer')
else:
    experiment_setup(active)

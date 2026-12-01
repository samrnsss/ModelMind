"""Editorial overview reflecting the current session workspace."""

import streamlit as st

from src.ui.components import workspace_panel
from src.datasets.state import ACTIVE_KEY
from src.ml.arena import current_run

active = st.session_state.get(ACTIVE_KEY)
prepared = getattr(active, 'prepared_experiment', None)
run = current_run(active)
experiment_status = 'No experiment prepared'
if prepared is not None:
    experiment_status = f'{prepared.config.problem.title()} prepared · Not trained'
if run is not None:
    succeeded = sum(result.status == 'succeeded' for result in run.results)
    experiment_status = f'{succeeded} models completed · {len(run.results)-succeeded} failed'

with st.container(key="overview"):
    with st.container(key="hero"):
        st.caption("MODELMIND / MACHINE LEARNING WORKSPACE")
        st.title("Make sense of data. Make better models.")
        left, right = st.columns([1.5, 1], gap="large", vertical_alignment="center")
        with left:
            st.markdown("A considered space to explore your datasets, shape experiments, and understand what your models are telling you.")
        with right:
            st.caption("FROM CURIOSITY TO CLARITY")
            st.markdown("Data → Experiments → Understanding")
        st.space("medium")

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.header("Your workspace", anchor=False)
        st.caption("Your active session workspace." if active is not None else "Start by connecting a dataset.")

    with st.container(key="workspace_grid"):
        dataset, experiments = st.columns([1.25, 1], gap="medium")
        with dataset:
            workspace_panel(
                key="dataset_workspace", number="01", title="Dataset workspace",
                headline="Every model starts with understanding.",
                description="Get to know the data behind your next question.",
                status=f'{len(active.frame):,} rows · {len(active.frame.columns):,} columns' if active is not None else "No dataset connected",
                detail="Upload a CSV, inspect data quality and explore feature distributions.",
                path="src/views/dataset_explorer.py", link="Open dataset workspace",
                icon=":material/table_chart:",
            )
        with experiments:
            workspace_panel(
                key="experiment_workspace", number="02", title="Experiment workspace",
                headline="A place to test your thinking.",
                description="Turn questions into thoughtful model comparisons.",
                status=experiment_status,
                detail="Prepare features, train models, compare results and inspect held-out errors.",
                path="src/views/experiments.py", link="Open experiment workspace",
                icon=":material/tune:",
            )

    with st.container(key="workflow", gap="medium"):
        st.caption("YOUR MACHINE LEARNING WORKFLOW")
        for col, title, description in zip(
            st.columns(3, gap="large"),
            ("Explore deliberately", "Experiment thoughtfully", "Evaluate with context"),
            ("Understand quality, features and distributions before modeling.",
             "Configure classification and regression experiments around your questions.",
             "Compare performance and interpret what drives the results."),
        ):
            with col:
                st.markdown(f"**{title}**")
                st.caption(description)
    st.caption("ModelMind · Data exploration, model evaluation and explainability · Session-based workspace")



"""Application entry point: configure the workspace, register views, and route."""

import streamlit as st

from src.config import APP_NAME, VIEWS
from src.ui.components import load_styles, sidebar


def main() -> None:
    st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="expanded")
    load_styles()
    pages = [
        st.Page(path, title=title, url_path=slug, default=index == 0)
        for index, (title, slug, path) in enumerate(VIEWS)
    ]
    current_page = st.navigation(pages, position="hidden")
    sidebar(pages)
    current_page.run()


if __name__ == "__main__":
    main()

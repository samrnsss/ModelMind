"""Small presentation helpers shared across views."""

from html import escape
from pathlib import Path

import streamlit as st


def load_styles() -> None:
    css = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def sidebar(pages: list) -> None:
    with st.sidebar:
        st.html('<div class="brand"><span class="brand-mark">M<span> / </span>M</span>'
                '<strong>ModelMind</strong></div><p class="brand-caption">MACHINE LEARNING WORKSPACE</p>')
        st.html('<p class="nav-label">WORKSPACE</p>')
        for page in pages:
            st.page_link(page, width="stretch")
        st.html('<div class="sidebar-note"><span class="status-dot"></span> Session workspace'
                '<p>A space for your next question.</p></div>')


def page_header(title: str, description: str, label: str = "WORKSPACE") -> None:
    st.html(f'<div class="eyebrow">MODELMIND <span>/</span> {escape(label)}</div>')
    st.title(title)
    st.markdown(description)


def empty_state(title: str, description: str, symbol: str = "—") -> None:
    st.html(f'<div class="empty-state"><div class="empty-symbol" aria-hidden="true">{escape(symbol)}</div>'
            f'<h3>{escape(title)}</h3><p>{escape(description)}</p>'
            '<span class="state-label">NOT AVAILABLE IN THIS CHECKPOINT</span></div>')


def section_heading(number: str, title: str, status: str = "Empty") -> None:
    st.html(f'<div class="section-heading"><h2><span>{escape(number)}</span> {escape(title)}</h2>'
            f'<span class="tag">{escape(status)}</span></div>')


def placeholder_page(title: str, description: str, empty_title: str, empty_description: str) -> None:
    page_header(title, description, title.upper())
    with st.container(border=True):
        empty_state(empty_title, empty_description)
    st.caption("This section is reserved for a future checkpoint. No data has been processed or generated.")


def workspace_panel(*, key: str, number: str, title: str, headline: str,
                    description: str, status: str, detail: str,
                    path: str, link: str, icon: str) -> None:
    """An editorial empty state built with native, accessible Streamlit elements."""
    with st.container(key=key, gap="small"):
        st.caption(f"{number} / {title.upper()}")
        st.space("medium")
        st.subheader(headline, anchor=False)
        st.markdown(description)
        st.space("medium")
        st.markdown(f"{icon} **{status}**")
        st.caption(detail)
        st.page_link(path, label=link, icon=":material/arrow_forward:",
                     icon_position="right", width="content")

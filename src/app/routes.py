"""The app's pages, registered explicitly with st.navigation.

Streamlit's automatic pages/ folder matched links by file path, and on
Streamlit Cloud that match failed, so links between the admin pages crashed
or reloaded the app (dropping the admin sign-in). Registering the pages here
and linking to these Page objects avoids any path matching.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]


def complaints() -> st.Page:
    return st.Page(str(ROOT / "complaints.py"), title="ClariCase", default=True)


def admin() -> st.Page:
    return st.Page(str(ROOT / "pages" / "admin.py"), title="Analytics", url_path="admin")


def review() -> st.Page:
    return st.Page(str(ROOT / "pages" / "review.py"), title="Review queue",
                   url_path="review")


def all_pages() -> list[st.Page]:
    return [complaints(), admin(), review()]

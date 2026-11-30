"""ClariCase entrypoint: registers the pages and runs the one requested.

    streamlit run streamlit_app.py

/          complaint intake (complaints.py)
/admin     admin analytics (pages/admin.py)
/review    admin review queue (pages/review.py)

The admin pages are not linked from the complaint page; navigation is hidden.
"""

import sys
from pathlib import Path

# Make `src` importable however the host starts the app.
ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st  # noqa: E402

from src.app import routes  # noqa: E402

st.navigation(routes.all_pages(), position="hidden").run()

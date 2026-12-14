"""DatePalm AI — entry point.

Run:  streamlit run app.py   (from the demo/ directory)
"""

import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import streamlit as st  # noqa: E402
from src import i18n  # noqa: E402

st.set_page_config(
    page_title="DatePalm AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES_DIR = DEMO_DIR / "pages"

pg = st.navigation(
    [
        st.Page(PAGES_DIR / "home.py", title=i18n.t("nav.home"), icon=":material/home:", default=True),
        st.Page(PAGES_DIR / "detection.py", title=i18n.t("nav.detection"), icon=":material/search:"),
        st.Page(PAGES_DIR / "batch.py", title=i18n.t("nav.batch"), icon=":material/batch_prediction:"),
        st.Page(PAGES_DIR / "comparison.py", title=i18n.t("nav.comparison"), icon=":material/compare_arrows:"),
        st.Page(PAGES_DIR / "dataset.py", title=i18n.t("nav.dataset"), icon=":material/dataset:"),
        st.Page(PAGES_DIR / "features.py", title=i18n.t("nav.features"), icon=":material/biotech:"),
        st.Page(PAGES_DIR / "performance.py", title=i18n.t("nav.performance"), icon=":material/bar_chart:"),
        st.Page(PAGES_DIR / "ensemble.py", title=i18n.t("nav.ensemble"), icon=":material/hub:"),
        st.Page(PAGES_DIR / "errors.py", title=i18n.t("nav.errors"), icon=":material/troubleshoot:"),
        st.Page(PAGES_DIR / "experiments.py", title=i18n.t("nav.experiments"), icon=":material/science:"),
        st.Page(PAGES_DIR / "history.py", title=i18n.t("nav.history"), icon=":material/history:"),
        st.Page(PAGES_DIR / "transparency.py", title=i18n.t("nav.transparency"), icon=":material/verified_user:"),
        st.Page(PAGES_DIR / "about.py", title=i18n.t("nav.about"), icon=":material/menu_book:"),
        st.Page(PAGES_DIR / "technical_info.py", title=i18n.t("nav.tech"), icon=":material/build:"),
    ]
)

with st.sidebar:
    st.markdown(
        '<div style="font-size:1.3rem;font-weight:800;color:#f0fdf4;">DatePalm AI</div>'
        f'<div style="font-size:.78rem;color:#a7f3d0;margin-bottom:.8rem;">{i18n.t("side.tagline")}</div>',
        unsafe_allow_html=True,
    )
    st.radio(
        i18n.t("common.language"),
        options=["Français", "English", "العربية"],
        horizontal=True,
        key=i18n.LANG_KEY,
        label_visibility="collapsed",
    )
    st.markdown("---")

pg.run()

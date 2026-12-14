"""Page — unified image analysis: single / batch / comparison modes.

The three analysis interfaces live in their own modules (detection.py,
batch.py, comparison.py) and are rendered here through a persistent
radio selector — one nav entry instead of three.
"""

import runpy
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import streamlit as st  # noqa: E402
from src import i18n, ui  # noqa: E402

ui.page_setup(i18n.t("analyze.title"), i18n.t("analyze.subtitle"))

PAGES_DIR = Path(__file__).resolve().parent

MODES = {
    i18n.t("analyze.tab_single"): "detection.py",
    i18n.t("analyze.tab_batch"): "batch.py",
    i18n.t("analyze.tab_compare"): "comparison.py",
}

mode = st.radio(
    i18n.t("analyze.mode"),
    options=list(MODES.keys()),
    horizontal=True,
    key="analyze_mode",
    label_visibility="collapsed",
)

runpy.run_path(str(PAGES_DIR / MODES[mode]), run_name="__main__")

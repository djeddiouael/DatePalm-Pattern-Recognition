"""Page 4 — About the Project."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src import i18n, ui

ui.page_setup(i18n.t("about.title"))

st.markdown(i18n.t("about.intro"))

st.markdown(f"### {i18n.t('about.rq_title')}")
st.info(i18n.t("about.rq"))

st.markdown(f"### {i18n.t('about.workflow_title')}")
st.markdown(i18n.t("about.workflow"))

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="dpr-card dpr-stat-card"><div class="num">2,659</div>'
                f'<div class="lbl">{i18n.t("about.stat_imgs")}</div></div>',
                unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="dpr-card dpr-stat-card"><div class="num">70/15/15</div>'
                f'<div class="lbl">{i18n.t("about.stat_split")}</div></div>',
                unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="dpr-card dpr-stat-card"><div class="num">3</div>'
                f'<div class="lbl">{i18n.t("about.stat_classes")}</div></div>',
                unsafe_allow_html=True)

st.markdown(f"### {i18n.t('about.dataset_title')}")
st.markdown(i18n.t("about.dataset_body"))

st.markdown(f"### {i18n.t('about.models_title')}")
st.markdown(i18n.t("about.models_body"))

st.markdown(f"### {i18n.t('about.team_title')}")
st.markdown(i18n.t("about.team"))

ui.disclaimer()

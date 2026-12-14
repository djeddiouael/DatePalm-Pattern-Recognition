"""Page — Research Transparency & Limitations (spec section K)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src import data_access as da, i18n, ui

ui.page_setup(i18n.t("transp.title"), i18n.t("transp.subtitle"))

SECTIONS = [
    ("transp.dataset_title", "transp.dataset_body"),
    ("transp.split_title", "transp.split_body"),
    ("transp.leakage_title", "transp.leakage_body"),
    ("transp.models_title", "transp.models_body"),
    ("transp.preproc_title", "transp.preproc_body"),
    ("transp.ensemble_title", "transp.ensemble_body"),
    ("transp.ood_title", "transp.ood_body"),
    ("transp.repro_title", "transp.repro_body"),
]

for title_key, body_key in SECTIONS:
    st.markdown(f"### {i18n.t(title_key)}")
    st.markdown(i18n.t(body_key))

# ---------------------------------------------------------- facts vs assumptions
st.markdown(f"### {i18n.t('transp.facts_title')}")

report = da.dataset_report()
split = da.load_split()
comp = da.test_model_comparison()

verified = [
    f"Dataset: {report.get('final_total_images', '—'):,} clean images "
    f"({report.get('total_images_raw', '—'):,} raw), source {report.get('source', '—')}",
    f"Split: train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])} "
    "(seed 42, fixed before this platform)",
    f"Live model: SVM + LBP only — test accuracy "
    f"{comp[comp['model'] == 'svm_lbp']['accuracy'].iloc[0]*100:.2f}%" if len(comp) else "",
    "Abstention thresholds calibrated on validation data only",
    "ResNet50 / SimCLR metrics are historical training outputs",
]
assumed = [
    "Geographic/seasonal representativeness of Biskra-only data",
    "Near-duplicate freedom between splits (only exact dupes removed)",
    "Deep-learning 99.5% test scores may be optimistic (possible residual similarity)",
]
unavailable = [
    "ResNet50 / SimCLR live inference (.pth checkpoints absent)",
    "Dataset images inside the repo (hosted externally; 9 samples embedded for display)",
    "Calibrated probability estimates (SVC probability=False — margins shown instead)",
    "UMAP projections (dependency/justification absent — PCA & t-SNE only)",
]

def _col(title_key, items):
    st.markdown(f"**{i18n.t(title_key)}**")
    for it in items:
        if it:
            st.markdown(f"- {it}")

c1, c2, c3 = st.columns(3)
with c1:
    _col("transp.facts_verified", verified)
with c2:
    _col("transp.facts_assumed", assumed)
with c3:
    _col("transp.facts_unavailable", unavailable)

st.caption(i18n.t("common.disclaimer"))

ui.disclaimer()

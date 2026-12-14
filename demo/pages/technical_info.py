"""Page 5 — Technical Information dashboard."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src import abstention, i18n, model_loader, preprocessing, ui


def abstention_thresholds() -> dict:
    try:
        g = abstention.AbstentionGate()
        return g.thresholds
    except Exception:
        return {}

ui.page_setup(i18n.t("tech.title"))

status = model_loader.model_status()

st.markdown(f"### {i18n.t('tech.models_avail')}")
rows = ""
for key, info in status.items():
    if info["available"]:
        state = i18n.t("tech.ready")
    elif not info["checkpoint_present"]:
        state = i18n.t("tech.ckpt_missing")
    else:
        state = i18n.t("tech.inference_pending")
    rows += (
        '<div class="dpr-kv">'
        f'<span class="k">{info["display"]}</span>'
        f'<span class="v">{state}</span>'
        "</div>"
    )
st.markdown(f'<div class="dpr-card" style="padding:.4rem 1.2rem;">{rows}</div>',
            unsafe_allow_html=True)

st.markdown(f"### {i18n.t('tech.system')}")
kv_rows = [
    (i18n.t("tech.app"), "DatePalm AI"),
    (i18n.t("tech.version"), ui.APP_VERSION),
    (i18n.t("tech.framework"), "Streamlit"),
    (i18n.t("tech.lang"), i18n.t("tech.lang_val")),
    (i18n.t("tech.formats"), "JPG, JPEG, PNG"),
    (i18n.t("tech.maxsize"), "10 MB"),
    (i18n.t("tech.classes"), i18n.t("tech.classes_val")),
]
sys_html = "".join(
    f'<div class="dpr-kv"><span class="k">{k}</span><span class="v">{v}</span></div>'
    for k, v in kv_rows
)
st.markdown(f'<div class="dpr-card" style="padding:.4rem 1.2rem;">{sys_html}</div>',
            unsafe_allow_html=True)

st.markdown(f"### {i18n.t('tech.pipeline_title')}")
pipe_rows = [
    (i18n.t("tech.preproc"), i18n.t("tech.preproc_val")),
    (i18n.t("tech.hog"), i18n.t("tech.hog_val")),
    (i18n.t("tech.lbp"), i18n.t("tech.lbp_val")),
    (i18n.t("tech.featvec"), f"{preprocessing.N_FEATURES:,}"),
    (i18n.t("tech.classifier"), i18n.t("tech.classifier_val")),
    (i18n.t("tech.probs"), i18n.t("tech.probs_val")),
]
pipe_html = "".join(
    f'<div class="dpr-kv"><span class="k">{k}</span><span class="v">{v}</span></div>'
    for k, v in pipe_rows
)
st.markdown(f'<div class="dpr-card" style="padding:.4rem 1.2rem;">{pipe_html}</div>',
            unsafe_allow_html=True)

st.markdown(f"### {i18n.t('tech.deep_title')}")
st.markdown(i18n.t("tech.deep_body"))

st.markdown(f"### {i18n.t('tech.abstain_title')}")
thr = abstention_thresholds()
abst = [
    (i18n.t("tech.abstain_gate"), ""),
]
abst_rows = [
    (i18n.t("tech.abstain_domain"), ""),
    (i18n.t("tech.abstain_ood_rej"),
     f"{thr.get('ood_reject_distance', '—')} {i18n.t('tech.ood_pct_rej')}"),
    (i18n.t("tech.abstain_ood_unc"),
     f"{thr.get('ood_uncertain_distance', '—')} {i18n.t('tech.ood_pct_unc')}"),
    (i18n.t("tech.abstain_unc"), ""),
    (i18n.t("tech.abstain_calib"), ""),
    (i18n.t("tech.abstain_limit"), ""),
]
abst_html = "".join(
    f'<div class="dpr-kv"><span class="k">{k}</span><span class="v">{v}</span></div>'
    for k, v in abst_rows
)
st.markdown(
    f'<div class="dpr-card" style="padding:.4rem 1.2rem;">'
    f'<div class="dpr-kv"><span class="k">{i18n.t("tech.abstain_gate")}</span>'
    f'<span class="v">ACCEPTED · UNCERTAIN · REJECTED</span></div>{abst_html}</div>',
    unsafe_allow_html=True,
)

st.markdown(f"### {i18n.t('tech.classmap_title')}")
map_rows = "".join(
    f'<div class="dpr-kv"><span class="k">{i18n.t("tech.idx", i=i)} — {i18n.class_name(i)}</span>'
    f'<span class="v">{model_loader.IDX_TO_CLASS_NAME.get(i, "")}</span></div>'
    for i in range(3)
)
st.markdown(f'<div class="dpr-card" style="padding:.4rem 1.2rem;">{map_rows}</div>',
            unsafe_allow_html=True)

ui.disclaimer()

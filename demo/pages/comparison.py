"""Page 3 — Model Comparison workspace."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from src import (abstention, activity, history, i18n, image_utils,
                 inference, model_loader, ui)

ui.page_setup(i18n.t("comparison.title"), i18n.t("comparison.subtitle"))

status = model_loader.model_status()
available = [k for k, v in status.items() if v["available"]]

# Show all models with availability pills
pills = "".join(
    f'<span class="dpr-pill {"ok" if v["available"] else "off"}">'
    f'{v["display"]} · {i18n.t("detection.ready" if v["available"] else "comparison.checkpoint_missing")}</span>&nbsp;&nbsp;'
    for v in status.values()
)
st.markdown(pills, unsafe_allow_html=True)
st.markdown("---")

left, right = st.columns([3, 2], gap="large")

with left:
    uploaded = st.file_uploader(
        i18n.t("comparison.upload"),
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
        key="cmp_uploader",
        help=i18n.t("detection.uploader_help"),
    )
    if uploaded is not None and uploaded.size <= image_utils.MAX_FILE_SIZE_BYTES:
        st.image(uploaded, use_container_width=True)
    elif uploaded is not None:
        st.error(i18n.t("detection.too_large"))

with right:
    st.markdown(f'<p class="dpr-section-title">{i18n.t("comparison.models_title")}</p>', unsafe_allow_html=True)
    if available:
        chosen = st.multiselect(
            i18n.t("comparison.select_models"),
            options=available,
            default=available,
            format_func=lambda k: status[k]["display"],
            label_visibility="collapsed",
        )
    else:
        chosen = []
        st.error(i18n.t("comparison.no_models"))
    st.caption(i18n.t("comparison.caption"))

if uploaded is None:
    st.info(i18n.t("comparison.empty_info"))

can_run = uploaded is not None and uploaded.size <= image_utils.MAX_FILE_SIZE_BYTES and chosen
if st.button(i18n.t("comparison.compare"), type="primary", disabled=not can_run,
             use_container_width=True):
    file_bytes = uploaded.getvalue()
    results = []
    errors = []
    gate_reports = []
    progress = st.progress(0, text=i18n.t("comparison.running"))
    for i, key in enumerate(chosen):
        progress.progress(int(i / len(chosen) * 100),
                          text=i18n.t("comparison.running_one", model=status[key]["display"]))
        try:
            if key == "svm_lbp":
                model = st.cache_resource(model_loader.load_svm_lbp)()
                gate = st.cache_resource(abstention.AbstentionGate)()
                analysis = inference.analyze_svm_lbp(
                    model, gate, file_bytes, uploaded.name)
                gate_reports.append(analysis["gate"])
                activity.record(analysis["gate"]["status"], analysis["result"])
                res = analysis["result"]
                history.record(
                    filename=uploaded.name,
                    model=status[key]["display"],
                    gate_status=analysis["gate"]["status"],
                    prediction=i18n.class_name(res["class_idx"]) if res else None,
                    class_idx=res["class_idx"] if res else None,
                    latency_ms=res["inference_time_ms"] if res else None,
                    match=None,
                    reasons=analysis["gate"].get("reasons", []),
                    source="comparison",
                )
                if res is not None:
                    results.append(res)
            else:
                res = inference.predict_deep(key, file_bytes, uploaded.name)
                activity.record("ACCEPTED", res)
                history.record(
                    filename=uploaded.name,
                    model=status[key]["display"],
                    gate_status="ACCEPTED",
                    prediction=i18n.class_name(res["class_idx"]),
                    class_idx=res["class_idx"],
                    latency_ms=res["inference_time_ms"],
                    match=None,
                    reasons=[],
                    source="comparison",
                )
                results.append(res)
        except Exception as exc:
            errors.append(f"{status[key]['display']}: {exc}")
    progress.progress(100, text="Done")
    progress.empty()

    for err in errors:
        st.warning(err)

    # Abstention gate outcome — classification only proceeds when ACCEPTED.
    for g in gate_reports:
        ui.render_gate(g)

    if results:
        st.markdown(f"## {i18n.t('comparison.results')}")
        rows = []
        for r in results:
            rows.append({
                i18n.t("comparison.col_model"): r["model_display"],
                i18n.t("comparison.col_pred"): i18n.class_name(r["class_idx"]),
                i18n.t("comparison.col_time"): r["inference_time_ms"],
                i18n.t("comparison.col_probs"): i18n.t("comparison.yes" if r["probabilities"] else "comparison.no"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{i18n.t('comparison.time_chart')}**")
            st.bar_chart(
                pd.DataFrame(
                    {"ms": [r["inference_time_ms"] for r in results]},
                    index=[r["model_display"] for r in results],
                )
            )
        with c2:
            prob_results = [r for r in results if r["probabilities"]]
            if prob_results:
                st.markdown(f"**{i18n.t('comparison.probs_chart')}**")
                chart_data = {}
                for r in prob_results:
                    chart_data[r["model_display"]] = {
                        i18n.class_name(i): p
                        for i, p in sorted(r["probabilities"].items())
                    }
                st.bar_chart(pd.DataFrame(chart_data))
            else:
                st.caption(i18n.t("comparison.no_probs"))

        for r in results:
            ui.render_result(r)

st.markdown("---")
st.page_link("pages/analyze.py", label=i18n.t("comparison.back"))

ui.disclaimer()

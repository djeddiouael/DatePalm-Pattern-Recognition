"""Page 2 — Disease Detection (main feature)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from skimage.feature import hog as hog_fn, local_binary_pattern
from src import (abstention, activity, dataset_match, history, i18n,
                 image_utils, inference, model_loader, preprocessing, ui)

ui.page_setup(i18n.t("detection.title"), i18n.t("detection.subtitle"))

status = model_loader.model_status()
available = [k for k, v in status.items() if v["available"]]

# Model pills row
pills = "".join(
    f'<span class="dpr-pill {"ok" if v["available"] else "off"}">'
    f'{v["display"]} · {i18n.t("detection.ready" if v["available"] else "detection.unavailable")}</span>&nbsp;&nbsp;'
    for v in status.values()
)
st.markdown(pills, unsafe_allow_html=True)

# Inference pipeline flow chips
flow_steps = [i18n.t(f"pipe.step.{k}") for k in
              ("exif", "gray", "resize", "hog", "lbp", "scaler")]
flow_html = (f'<p class="dpr-muted" style="margin:.2rem 0 .2rem;">'
             f'{i18n.t("detection.flow_title")}</p><div class="dpr-flow">'
             + '<span class="f-arrow">→</span>'.join(
                 f'<span class="f-step">{s}</span>' for s in flow_steps)
             + "</div>")
st.markdown(flow_html, unsafe_allow_html=True)
st.markdown("---")

left, right = st.columns([3, 2], gap="large")

pipe_data = None

with left:
    st.markdown('<div class="dpr-upload">', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        i18n.t("detection.upload_label"),
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
        help=i18n.t("detection.uploader_help"),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is not None:
        if uploaded.size > image_utils.MAX_FILE_SIZE_BYTES:
            st.error(i18n.t("detection.too_large"))
            uploaded = None
        else:
            try:
                st.image(uploaded, use_container_width=True)
                img = image_utils.decode_image(uploaded.getvalue())
                st.markdown(
                    f'<div class="dpr-img-meta">'
                    f'{i18n.t("detection.img_info", w=img.size[0], h=img.size[1], fmt=img.format or uploaded.name.rsplit(".", 1)[-1].upper())}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                gray = preprocessing.preprocess_image(img)
                lbp_map = local_binary_pattern(
                    gray, P=preprocessing.LBP_P, R=preprocessing.LBP_R,
                    method=preprocessing.LBP_METHOD)
                _, hog_img = hog_fn(gray, **{**preprocessing.HOG_PARAMS,
                                             "visualize": True})
                fig, axes = plt.subplots(1, 4, figsize=(12, 3.0))
                axis_labels = i18n.t("detection.axes")
                axes[0].imshow(img); axes[0].set_title(axis_labels[0], fontsize=10)
                axes[1].imshow(gray, cmap="gray"); axes[1].set_title(axis_labels[1], fontsize=10)
                axes[2].imshow(lbp_map, cmap="inferno")
                gh, gw = preprocessing.E2_GRID
                for gx in range(1, gw):
                    axes[2].axvline(gx * gray.shape[1] / gw, color="cyan", lw=0.8)
                for gy in range(1, gh):
                    axes[2].axhline(gy * gray.shape[0] / gh, color="cyan", lw=0.8)
                axes[2].set_title(axis_labels[2] + " · 4×4", fontsize=10)
                axes[3].imshow(hog_img, cmap="gray"); axes[3].set_title(axis_labels[3], fontsize=10)
                for ax in axes:
                    ax.axis("off")
                plt.tight_layout()
                pipe_data = fig
            except image_utils.InvalidImageError as exc:
                st.error(i18n.t("detection.invalid_image", exc=str(exc)))
            except Exception as exc:
                st.warning(i18n.t("detection.preview_fail_generic", exc=exc))

with right:
    st.markdown(
        f'<div class="dpr-side-card"><h4>{i18n.t("detection.classes_title")}</h4></div>',
        unsafe_allow_html=True,
    )
    ui.class_legend_card()

    st.markdown(
        f'<div class="dpr-side-card" style="margin-top:1rem;">'
        f'<h4>{i18n.t("detection.select_model")}</h4></div>',
        unsafe_allow_html=True,
    )
    if available:
        labels = {k: status[k]["display"] for k in available}
        selected = st.radio(
            i18n.t("detection.model_label"), options=available,
            format_func=lambda k: labels[k],
            label_visibility="collapsed",
        )
        st.caption(status[selected]["architecture"])
    else:
        selected = None
        st.error(i18n.t("detection.no_models"))

    st.markdown(
        f'<div class="dpr-side-card" style="margin-top:1rem;">'
        f'<h4>{i18n.t("detection.how_title")}</h4>'
        f'<div class="dpr-muted" style="font-size:.85rem;line-height:1.55;">'
        f'{i18n.t("detection.how_gate")}<br><br>'
        f'{i18n.t("detection.how_match")}<br><br>'
        f'{i18n.t("detection.how_pred")}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Preprocessing visualization — full width, shown automatically on upload
# ---------------------------------------------------------------------------

if pipe_data is not None:
    st.markdown(f"### {i18n.t('detection.expander')}")
    st.caption(i18n.t("detection.exp_caption"))
    pl, pr = st.columns([3, 2], gap="large")
    with pl:
        st.pyplot(pipe_data)
        st.caption(
            i18n.t("detection.feat_dims",
                   hog=8100,
                   lbp=preprocessing.E2_GRID[0] * preprocessing.E2_GRID[1] * preprocessing.E2_N_BINS,
                   total=preprocessing.N_FEATURES)
            + " — " + i18n.t("pipe.output")
        )
    with pr:
        steps = [
            (i18n.t("pipe.step.exif"), i18n.t("pipe.p.exif")),
            (i18n.t("pipe.step.gray"), i18n.t("pipe.p.gray")),
            (i18n.t("pipe.step.resize"), i18n.t("pipe.p.resize")),
            (i18n.t("pipe.step.hog"), i18n.t("pipe.p.hog")),
            (i18n.t("pipe.step.lbp"), i18n.t("pipe.p.lbp")),
            (i18n.t("pipe.step.scaler"), i18n.t("pipe.p.scaler")),
        ]
        st.markdown(f"**{i18n.t('pipe.steps_title')}**")
        st.dataframe(
            [{i18n.t("pipe.step"): s, i18n.t("pipe.params"): p}
             for s, p in steps],
            use_container_width=True, hide_index=True,
        )

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

if uploaded is None:
    st.info(i18n.t("detection.empty_info"))

can_analyze = uploaded is not None and selected is not None
if can_analyze:
    st.caption(i18n.t("detection.analyze_hint"))
if st.button(i18n.t("detection.analyze"), type="primary", disabled=not can_analyze,
             use_container_width=True):
    file_bytes = uploaded.getvalue()

    # Dataset identity matching — shared by ALL models. An "external"
    # image (no resemblance to any dataset sample) is never classified.
    match = None
    try:
        didx = st.cache_resource(dataset_match.DatasetIndex)()
        match = didx.match(file_bytes)
    except dataset_match.DatasetIndexUnavailableError:
        match = {"status": "unavailable"}
    except Exception:
        match = None
    external_block = bool(match and match.get("status") == "external")

    if selected == "svm_lbp":
        # Abstention gate: validate domain & uncertainty BEFORE classifying.
        try:
            model = st.cache_resource(model_loader.load_svm_lbp)()
            gate = st.cache_resource(abstention.AbstentionGate)()
        except (model_loader.ModelUnavailableError,
                abstention.CalibrationUnavailableError) as exc:
            st.error(str(exc))
            gate = model = None

        if gate is not None:
            if external_block:
                # Screen the domain but never classify an external image.
                analysis = {"gate": abstention.screen_image(
                    model, gate, file_bytes, uploaded.name), "result": None}
                analysis["gate"]["status"] = abstention.STATUS_REJECTED
                analysis["gate"]["reasons"].append(
                    {"code": "dataset_external", "params": {}})
            else:
                with st.spinner(i18n.t("detection.validating")):
                    try:
                        analysis = inference.analyze_svm_lbp(
                            model, gate, file_bytes, uploaded.name)
                    except Exception as exc:
                        st.error(i18n.t("detection.analysis_failed", exc=exc))
                        analysis = None

            if analysis is not None:
                activity.record(analysis["gate"]["status"], analysis["result"])
                res = analysis["result"]
                history.record(
                    filename=uploaded.name,
                    model=status[selected]["display"],
                    gate_status=analysis["gate"]["status"],
                    prediction=i18n.class_name(res["class_idx"]) if res else None,
                    class_idx=res["class_idx"] if res else None,
                    latency_ms=res["inference_time_ms"] if res else None,
                    match=match,
                    reasons=analysis["gate"].get("reasons", []),
                )
                ui.render_gate(analysis["gate"])
                ui.render_match(match)
                if res is not None:
                    ui.render_result(analysis["result"])
                    st.toast(i18n.t("hist.recorded"), icon="✅")
                    st.caption(i18n.t("detection.after_gate"))
                    st.page_link("pages/analyze.py", label=i18n.t("detection.compare_link"))
                elif external_block:
                    st.info(i18n.t("detection.blocked_by_match"))
    else:
        # Deep models: same domain gate (validity + quality + OOD distance),
        # no SVM margin — that check is classifier-specific.
        try:
            svm_pipe = st.cache_resource(model_loader.load_svm_lbp)()
            gate = st.cache_resource(abstention.AbstentionGate)()
            gate_report = abstention.screen_domain(
                svm_pipe, gate, file_bytes, uploaded.name)
        except Exception:
            gate_report = abstention.screen_domain(
                None, None, file_bytes, uploaded.name)

        ui.render_gate(gate_report)
        ui.render_match(match)

        res = None
        if external_block:
            st.info(i18n.t("detection.blocked_by_match"))
        elif gate_report["status"] == abstention.STATUS_ACCEPTED:
            with st.spinner(i18n.t("detection.running_deep", model=status[selected]["display"])):
                try:
                    res = inference.predict_deep(selected, file_bytes, uploaded.name)
                except Exception as exc:
                    st.error(i18n.t("detection.analysis_failed", exc=exc))
        else:
            st.info(i18n.t("detection.blocked_by_gate"))

        if res is not None:
            activity.record("ACCEPTED", res)
            history.record(
                filename=uploaded.name,
                model=status[selected]["display"],
                gate_status="ACCEPTED",
                prediction=i18n.class_name(res["class_idx"]),
                class_idx=res["class_idx"],
                latency_ms=res["inference_time_ms"],
                match=match,
                reasons=[],
            )
            ui.render_result(res)
            st.toast(i18n.t("hist.recorded"), icon="✅")

ui.disclaimer()

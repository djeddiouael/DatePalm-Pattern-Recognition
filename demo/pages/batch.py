"""Page — Batch image analysis: many uploads, independent validation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from src import (abstention, activity, dataset_match, history, i18n,
                 image_utils, inference, model_loader, ui)

MAX_BATCH = 30

ui.page_setup(i18n.t("batch.title"), i18n.t("batch.subtitle"))

status = model_loader.model_status()
svm_ok = status["svm_lbp"]["available"]

if not svm_ok:
    st.error(i18n.t("detection.model_missing"))
    st.stop()

uploaded_files = st.file_uploader(
    i18n.t("batch.upload"),
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help=i18n.t("batch.uploader_help"),
)

if uploaded_files and len(uploaded_files) > MAX_BATCH:
    st.warning(i18n.t("batch.too_many", n=len(uploaded_files)))
    uploaded_files = uploaded_files[:MAX_BATCH]

if not uploaded_files:
    st.info(i18n.t("batch.empty"))
    ui.disclaimer()
    st.stop()

if st.button(i18n.t("batch.run"), type="primary", use_container_width=True):
    model = st.cache_resource(model_loader.load_svm_lbp)()
    gate = st.cache_resource(abstention.AbstentionGate)()
    try:
        didx = st.cache_resource(dataset_match.DatasetIndex)()
    except dataset_match.DatasetIndexUnavailableError:
        didx = None

    rows = []
    progress = st.progress(0, text=i18n.t("batch.running", i=0, n=len(uploaded_files), name=""))
    n_ok = 0
    n_skipped = 0

    for i, uf in enumerate(uploaded_files, start=1):
        progress.progress(int(i / len(uploaded_files) * 100),
                          text=i18n.t("batch.running", i=i, n=len(uploaded_files), name=uf.name))
        row = {
            i18n.t("batch.col_file"): uf.name,
            i18n.t("batch.col_match"): "—",
            i18n.t("batch.col_gate"): "—",
            i18n.t("batch.col_pred"): "—",
            i18n.t("batch.col_time"): "—",
            i18n.t("batch.col_reason"): "",
        }
        try:
            data = uf.getvalue()
            if len(data) > image_utils.MAX_FILE_SIZE_BYTES:
                raise image_utils.InvalidImageError("too large")
            image_utils.validate_upload(data, uf.name)

            match = didx.match(data) if didx else {"status": "unavailable"}
            row[i18n.t("batch.col_match")] = i18n.t(f"match.st_{match['status']}")

            if match.get("status") == "external":
                row[i18n.t("batch.col_gate")] = i18n.t("mon.rejected")
                row[i18n.t("batch.col_reason")] = i18n.t("reason.dataset_external")
                n_skipped += 1
                history.record(
                    filename=uf.name, model="SVM + LBP", gate_status="REJECTED",
                    prediction=None, class_idx=None, latency_ms=None,
                    match=match, reasons=[{"code": "dataset_external"}],
                    source="batch",
                )
                rows.append(row)
                continue

            analysis = inference.analyze_svm_lbp(model, gate, data, uf.name)
            g = analysis["gate"]
            row[i18n.t("batch.col_gate")] = i18n.t(
                {"ACCEPTED": "mon.accepted", "UNCERTAIN": "mon.uncertain",
                 "REJECTED": "mon.rejected"}.get(g["status"], "mon.rejected"))
            reasons = g.get("reasons", [])
            row[i18n.t("batch.col_reason")] = "; ".join(
                i18n.t(f"reason.{r.get('code')}", **r.get("params", {}))
                if isinstance(r, dict) and r.get("code") in (
                    "invalid_image", "unsupported_type", "too_small", "blank",
                    "ood_reject", "uncertainty_high", "domain_edge")
                else str(r.get("code", r))[:80]
                for r in reasons
            )
            res = analysis["result"]
            if res is not None:
                row[i18n.t("batch.col_pred")] = i18n.class_name(res["class_idx"])
                row[i18n.t("batch.col_time")] = res["inference_time_ms"]
                n_ok += 1
            activity.record(g["status"], res)
            history.record(
                filename=uf.name, model="SVM + LBP", gate_status=g["status"],
                prediction=i18n.class_name(res["class_idx"]) if res else None,
                class_idx=res["class_idx"] if res else None,
                latency_ms=res["inference_time_ms"] if res else None,
                match=match, reasons=g.get("reasons", []), source="batch",
            )
        except Exception as exc:
            n_skipped += 1
            row[i18n.t("batch.col_gate")] = i18n.t("mon.rejected")
            row[i18n.t("batch.col_reason")] = str(exc)[:120]
            history.record(
                filename=uf.name, model="SVM + LBP", gate_status="REJECTED",
                prediction=None, class_idx=None, latency_ms=None,
                match=None, reasons=[str(exc)[:120]], source="batch",
            )
        rows.append(row)

    progress.empty()
    st.toast(i18n.t("batch.done", ok=n_ok, n=len(uploaded_files)), icon="✅")
    st.success(i18n.t("batch.done", ok=n_ok, n=len(uploaded_files)))
    if n_skipped:
        st.warning(i18n.t("batch.skipped", n=n_skipped))

    df = pd.DataFrame(rows)
    st.markdown(f"### {i18n.t('batch.results')}")

    statuses = sorted({r[i18n.t("batch.col_gate")] for r in rows} |
                      {i18n.t("batch.status_all")})
    filt = st.multiselect(i18n.t("batch.filter"),
                          options=[s for s in statuses if s != i18n.t("batch.status_all")],
                          default=[], placeholder=i18n.t("batch.status_all"))
    view = df[df[i18n.t("batch.col_gate")].isin(filt)] if filt else df
    st.dataframe(view, use_container_width=True, hide_index=True)

    st.download_button(
        i18n.t("batch.export"),
        df.to_csv(index=False).encode("utf-8"),
        "batch_results.csv", "text/csv",
    )

ui.disclaimer()

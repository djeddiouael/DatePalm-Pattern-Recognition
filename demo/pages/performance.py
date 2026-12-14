"""Page — Model Performance: real metrics, charts and confusion matrices."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src import abstention, data_access as da, i18n, ui

ui.page_setup(i18n.t("perf.title"), i18n.t("perf.subtitle"))

comparison = da.test_model_comparison()
per_class = da.test_per_class_metrics()

MODEL_LABELS = {k: i18n.model_display(k) for k in
                ["svm_lbp", "resnet50", "simclr", "hard_voting",
                 "stacking_logistic_regression"]}
METRIC_NAMES = i18n.tr_map("perf.metric_names")

comparison = comparison.copy()
comparison["Model"] = comparison["model"].map(MODEL_LABELS).fillna(comparison["model"])

MODEL_COLORS = {
    "SVM + LBP": "#92400e", "ResNet50": "#2563eb", "SimCLR": "#7c3aed",
    "Hard Voting": "#0f766e", "Stacking (LR)": "#be185d",
    "التصويت الصلب": "#0f766e", "التكديس (LR)": "#be185d",
}

# ------------------------------------------------------------------ overview
st.markdown(f"### {i18n.t('perf.headline')}")
fig = px.bar(
    comparison, x="Model", y="accuracy",
    color="Model",
    color_discrete_map=MODEL_COLORS,
    text=comparison["accuracy"].map(lambda v: f"{v*100:.2f}%"),
    title=i18n.t("perf.acc_title"),
    labels={"accuracy": METRIC_NAMES.get("accuracy", "Accuracy")},
)
fig.update_traces(textposition="outside")
fig.update_layout(height=400, showlegend=False, yaxis_tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)

metric = st.selectbox(
    i18n.t("perf.metric_label"),
    ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
     "f1_macro", "f1_weighted"],
    format_func=lambda m: METRIC_NAMES.get(m, m.replace("_", " ").title()),
)
srt = comparison.sort_values(metric)
fig = px.bar(
    srt, x=metric, y="Model", orientation="h",
    color="Model",
    color_discrete_map=MODEL_COLORS,
    text=srt[metric].map(lambda v: f"{v:.4f}"),
    title=i18n.t("perf.metric_title", m=METRIC_NAMES.get(metric, metric)),
    labels={metric: METRIC_NAMES.get(metric, metric.replace("_", " ").title())},
)
fig.update_traces(textposition="outside")
fig.update_layout(height=380, showlegend=False)
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ full table
st.markdown(f"### {i18n.t('perf.full_table')}")
cols = ["Model", "accuracy", "balanced_accuracy", "precision_macro",
        "recall_macro", "f1_macro", "precision_weighted", "recall_weighted",
        "f1_weighted"]
disp = comparison[cols].copy()
metric_cols = [c for c in cols[1:]]
disp.columns = ["Model"] + [METRIC_NAMES.get(c, c.replace("_", " ").title())
                            for c in metric_cols]
for c in disp.columns[1:]:
    disp[c] = disp[c].map(lambda v: f"{v:.4f}")
st.dataframe(disp, use_container_width=True, hide_index=True)

st.download_button(
    "Download CSV", comparison.to_csv(index=False).encode("utf-8"),
    "test_model_comparison.csv", "text/csv",
)

# ------------------------------------------------------------------ radar
st.markdown(f"### {i18n.t('perf.radar')}")
metrics_radar = ["accuracy", "balanced_accuracy", "precision_macro",
                 "recall_macro", "f1_macro"]
fig = go.Figure()
for _, row in comparison.iterrows():
    fig.add_trace(go.Scatterpolar(
        r=[row[m] for m in metrics_radar] + [row[metrics_radar[0]]],
        theta=[METRIC_NAMES.get(m, m.replace("_", " ").title()) for m in metrics_radar]
              + [METRIC_NAMES.get("accuracy", "Accuracy")],
        fill="toself", name=row["Model"], opacity=0.55,
    ))
fig.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0.85, 1.0])),
    height=480, title=i18n.t("perf.radar_title"),
)
st.plotly_chart(fig, use_container_width=True)
st.caption(i18n.t("perf.radar_note"))

# ------------------------------------------------------------------ per class
st.markdown(f"### {i18n.t('perf.perclass_title')}")
pc = per_class.copy()
pc["class_name"] = pc["class_name"].map(
    lambda c: i18n.class_name(da.CLASS_NAMES.index(c)) if c in da.CLASS_NAMES else c
)
fig = px.bar(
    pc, x="class_name", y="f1", color="model",
    color_discrete_map={"svm_lbp": "#92400e", "resnet50": "#2563eb",
                        "simclr": "#7c3aed"},
    barmode="group", text=pc["f1"].round(3),
    title=i18n.t("perf.perclass_chart"),
    labels={"class_name": i18n.t("dataset.class_col"), "f1": "F1-score",
            "model": i18n.t("comparison.col_model")},
)
fig.update_traces(textposition="outside")
fig.update_layout(height=400, legend_title_text=i18n.t("comparison.col_model"))
st.plotly_chart(fig, use_container_width=True)

pc_display = per_class.rename(columns={
    "model": i18n.t("comparison.col_model"),
    "class_name": i18n.t("dataset.class_col"),
    "support": i18n.t("errors.support"),
    "precision": "Precision", "recall": "Recall", "f1": "F1",
    "correct": "Correct" if i18n.lang() == "en" else "صحيح",
    "errors": i18n.t("errors.errors"),
})
pc_display[i18n.t("comparison.col_model")] = pc_display[i18n.t("comparison.col_model")].map(MODEL_LABELS).fillna(pc_display[i18n.t("comparison.col_model")])
for c in ("Precision", "Recall", "F1"):
    pc_display[c] = pc_display[c].map(lambda v: f"{v:.4f}")
st.dataframe(pc_display, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ confusion
st.markdown(f"### {i18n.t('perf.cm_title')}")
st.caption(i18n.t("perf.cm_caption"))

all_matrices = dict(da.test_confusion_matrices())
all_matrices.update(da.ensemble_confusion_matrices())
labels = [i18n.class_name(i) for i in range(3)]

sel = st.selectbox(
    i18n.t("perf.select_model"), list(all_matrices.keys()),
    format_func=lambda m: MODEL_LABELS.get(m, m),
)
mat = all_matrices[sel]
norm = st.checkbox(i18n.t("perf.normalize"), value=False)

if norm:
    mat_plot = mat / mat.sum(axis=1, keepdims=True)
    text = [[f"{v:.2f}" for v in row] for row in mat_plot]
    zmax = 1.0
else:
    mat_plot = mat
    text = [[str(v) for v in row] for row in mat]
    zmax = mat.max()

fig = px.imshow(
    mat_plot, x=labels, y=labels, color_continuous_scale="Greens",
    text_auto=False, aspect="auto",
    title=i18n.t("perf.cm_chart_title", m=MODEL_LABELS.get(sel, sel)),
    labels={"x": i18n.t("ens.predicted"), "y": i18n.t("ens.true")},
)
for i in range(3):
    for j in range(3):
        fig.add_annotation(x=j, y=i, text=text[i][j], showarrow=False,
                           font=dict(size=16, color="white" if mat_plot[i, j] > zmax * 0.5 else "#111"))
fig.update_layout(height=430)
st.plotly_chart(fig, use_container_width=True)

st.caption(i18n.t("perf.cm_note"))

# ------------------------------------------------------------------ classification reports
st.markdown(f"### {i18n.t('perf.report_title')}")
st.caption(i18n.t("perf.report_caption"))
reports = da.classification_reports()
if reports:
    rep_model = st.selectbox(
        i18n.t("perf.select_model"), list(reports.keys()),
        format_func=lambda m: MODEL_LABELS.get(m, m),
        key="perf_report_model",
    )
    st.code(reports[rep_model], language=None)
else:
    st.info(i18n.t("features.unavailable"))

# ------------------------------------------------------------------ SVM decision margin
st.markdown(f"### {i18n.t('perf.margin_title')}")
st.caption(i18n.t("perf.margin_body"))
try:
    gate_info = st.cache_resource(abstention.AbstentionGate)()
    thr = gate_info.thresholds
    m1, m2 = st.columns(2)
    m1.metric(i18n.t("perf.margin_reject"), f"{thr.get('margin_reject', float('nan')):.3f}")
    m2.metric(i18n.t("perf.margin_uncertain"), f"{thr.get('margin_uncertain', float('nan')):.3f}")
    st.caption(
        f"Reference: {gate_info.n_val} validation images · "
        f"val acc {gate_info.val_accuracy:.3f} · OOD reject > {thr.get('ood_reject_distance', float('nan')):.2f}"
    )
except Exception:
    st.info(i18n.t("mon.model_metrics_pending"))

ui.disclaimer()

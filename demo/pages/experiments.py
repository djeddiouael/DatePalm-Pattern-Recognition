"""Page — Training curves & classical experiments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src import data_access as da, i18n, ui

ui.page_setup(i18n.t("exp.title"), i18n.t("exp.subtitle"))

# ---------------------------------------------------------- ResNet50 history
st.markdown(f"### {i18n.t('exp.rn_title')}")
hist = da.resnet50_history()
if hist:
    epochs = list(range(1, len(hist["train_loss"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=hist["train_loss"],
                             name=i18n.t("exp.train_loss"), line=dict(color="#2563eb")))
    fig.add_trace(go.Scatter(x=epochs, y=hist["val_loss"],
                             name=i18n.t("exp.val_loss"),
                             line=dict(color="#dc2626", dash="dash")))
    fig.update_layout(title=i18n.t("exp.loss_title"), height=340,
                      xaxis_title=i18n.t("exp.epoch"), yaxis_title=i18n.t("exp.loss"))
    st.plotly_chart(fig, use_container_width=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=hist["train_acc"],
                             name=i18n.t("exp.train_acc"), line=dict(color="#2563eb")))
    fig.add_trace(go.Scatter(x=epochs, y=hist["val_acc"],
                             name=i18n.t("exp.val_acc"),
                             line=dict(color="#16a34a", dash="dash")))
    fig.update_layout(title=i18n.t("exp.acc_title"), height=340,
                      xaxis_title=i18n.t("exp.epoch"), yaxis_title=i18n.t("exp.acc"),
                      yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info(i18n.t("exp.no_history"))

st.caption(i18n.t("exp.rn_caption"))

# ---------------------------------------------------------- LBP comparative
st.markdown(f"### {i18n.t('exp.lbp_title')}")
comp = da.lbp_comparative_metrics()
comp_display = comp.rename(columns={
    "Expérience": "Exp", "Modèle": "Model", "Caractéristiques": "Features",
    "Accuracy train": i18n.t("exp.train_acc"), "Accuracy": "Val acc.",
    "Balanced Accuracy": "Balanced acc.", "Précision macro": "Precision (macro)",
    "Rappel macro": "Recall (macro)", "F1-score macro": "F1 (macro)",
    "Temps entraînement (s)": "Train time (s)", "LBP Features": "LBP dims",
    "Generalization Gap (points)": "Gen. gap (pts)",
})
for c in [i18n.t("exp.train_acc"), "Val acc.", "Balanced acc.", "Precision (macro)",
          "Recall (macro)", "F1 (macro)"]:
    comp_display[c] = (comp_display[c] * 100).round(2).astype(str) + "%"
comp_display["Gen. gap (pts)"] = comp_display["Gen. gap (pts)"].round(2)
st.dataframe(comp_display, use_container_width=True, hide_index=True)
st.download_button(
    i18n.t("exp.download_comp"), comp.to_csv(index=False).encode("utf-8"),
    "lbp_comparative_metrics.csv", "text/csv",
)

# learning curves
lc = da.lbp_learning_curves()
if not lc.empty:
    st.markdown(f"#### {i18n.t('exp.lc_title')}")
    sel_model = st.selectbox(
        i18n.t("exp.experiment"), sorted(lc["Expérience"].unique()),
        format_func=lambda e: f"{e} — {lc[lc['Expérience']==e]['Modèle'].iloc[0]}",
    )
    sub = lc[lc["Expérience"] == sel_model].sort_values("Taille (%)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sub["Taille (%)"], y=sub["Val_mean"] * 100, mode="lines+markers",
        name=i18n.t("exp.val_acc_line"), line=dict(color="#16a34a"),
        error_y=dict(type="data", array=(sub["Val_std"] * 100).fillna(0)),
    ))
    fig.add_trace(go.Scatter(
        x=sub["Taille (%)"], y=sub["Train_mean"] * 100, mode="lines+markers",
        name=i18n.t("exp.train_acc_line"), line=dict(color="#2563eb", dash="dash"),
    ))
    fig.update_layout(height=380, xaxis_title=i18n.t("exp.train_size"),
                      yaxis_title=i18n.t("exp.acc_pct"), yaxis_tickformat=".0f")
    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        sub, x="Taille (%)", y="Gap_mean", text=sub["Gap_mean"].round(2),
        title=i18n.t("exp.gap_title"),
        labels={"Gap_mean": i18n.t("exp.gap_axis"),
                "Taille (%)": i18n.t("exp.train_size")},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=340, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# experiment comparison bar
st.markdown(f"#### {i18n.t('exp.ranking_title')}")
err = da.lbp_classification_errors()
fig = px.bar(
    err.sort_values("Accuracy (%)", ascending=True),
    x="Accuracy (%)", y="Expérience", color="Modèle", orientation="h",
    text=err.sort_values("Accuracy (%)")["Accuracy (%)"].round(2).astype(str) + "%",
    title=i18n.t("exp.ranking_chart"),
    labels={"Accuracy (%)": i18n.t("exp.acc_pct")},
    color_discrete_map={"SVM": "#92400e", "Random Forest": "#0e7490"},
)
fig.update_traces(textposition="outside")
fig.update_layout(height=420, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

ui.disclaimer()

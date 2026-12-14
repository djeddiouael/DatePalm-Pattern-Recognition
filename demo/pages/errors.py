"""Page — Error & Confusion Analysis (validation split)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st
from src import data_access as da, i18n, ui

ui.page_setup(i18n.t("errors.title"), i18n.t("errors.subtitle"))

conf = da.dominant_confusions()
perr = da.per_class_errors()
mis = da.misclassified_samples()

MODEL_NAMES = i18n.tr_map("perf.model_names")

def loc_class(name: str) -> str:
    return i18n.class_name(da.CLASS_NAMES.index(name)) if name in da.CLASS_NAMES else name

# ------------------------------------------------------- dominant confusions
st.markdown(f"### {i18n.t('errors.conf_title')}")
conf_disp = conf.rename(columns={
    "model": i18n.t("errors.col_model"),
    "true_name": i18n.t("errors.col_true"),
    "pred_name": i18n.t("errors.col_pred"),
    "count": i18n.t("errors.col_count"),
    "model_errors": i18n.t("errors.col_errors"),
})
conf_disp[i18n.t("errors.col_model")] = conf_disp[i18n.t("errors.col_model")].map(
    MODEL_NAMES).fillna(conf_disp[i18n.t("errors.col_model")])
conf_disp[i18n.t("errors.col_true")] = conf_disp[i18n.t("errors.col_true")].map(loc_class)
conf_disp[i18n.t("errors.col_pred")] = conf_disp[i18n.t("errors.col_pred")].map(loc_class)
conf_disp[i18n.t("errors.col_share")] = (conf_disp["rate_within_model_errors"] * 100).round(1).astype(str) + "%"
conf_disp = conf_disp.drop(columns=["rate_within_model_errors"])
st.dataframe(conf_disp, use_container_width=True, hide_index=True)

conf_pivot = conf.pivot_table(index=["true_name", "pred_name"], values="count",
                              aggfunc="sum").reset_index()
conf_pivot["true_name"] = conf_pivot["true_name"].map(loc_class)
conf_pivot["pred_name"] = conf_pivot["pred_name"].map(loc_class)
fig = px.bar(
    conf_pivot.sort_values("count", ascending=True),
    x="count", y="true_name", color="pred_name",
    orientation="h", text="count",
    title=i18n.t("errors.conf_chart"),
    labels={"count": i18n.t("errors.col_misclassified"),
            "true_name": i18n.t("errors.col_true"),
            "pred_name": i18n.t("errors.col_pred")},
    color_discrete_map=dict(zip([loc_class(c) for c in da.CLASS_NAMES], da.CLASS_COLORS_PX)),
)
fig.update_traces(textposition="outside")
fig.update_layout(height=max(320, 60 * len(conf_pivot)), barmode="stack")
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------- per-class errors
st.markdown(f"### {i18n.t('errors.perclass_title')}")
perr2 = perr.copy()
perr2["class_name"] = perr2["class_name"].map(loc_class)
fig = px.bar(
    perr2, x="class_name", y="error_rate", color="model",
    color_discrete_map={"svm_lbp": "#92400e", "resnet50": "#2563eb",
                        "simclr": "#7c3aed"},
    barmode="group", text=(perr2["error_rate"] * 100).round(1).astype(str) + "%",
    title=i18n.t("errors.perclass_chart"),
    labels={"class_name": i18n.t("errors.true_class"),
            "error_rate": i18n.t("errors.error_rate"),
            "model": i18n.t("errors.col_model")},
)
fig.update_traces(textposition="outside")
fig.update_layout(height=400, legend_title_text=i18n.t("errors.col_model"),
                  yaxis_tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)

pc_disp = perr.rename(columns={
    "model": i18n.t("errors.col_model"),
    "class_name": i18n.t("dataset.class_col"),
    "support": i18n.t("errors.support"),
    "errors": i18n.t("errors.errors"),
})
pc_disp[i18n.t("errors.col_model")] = pc_disp[i18n.t("errors.col_model")].map(MODEL_NAMES).fillna(pc_disp[i18n.t("errors.col_model")])
pc_disp[i18n.t("dataset.class_col")] = pc_disp[i18n.t("dataset.class_col")].map(loc_class)
pc_disp[i18n.t("errors.error_rate")] = (pc_disp["error_rate"] * 100).round(1).astype(str) + "%"
pc_disp = pc_disp.drop(columns=["error_rate"])
st.dataframe(pc_disp, use_container_width=True, hide_index=True)

# ------------------------------------------------------- misclassified table
st.markdown(f"### {i18n.t('errors.mis_title')}")
model_sel = st.selectbox(
    i18n.t("errors.col_model"), sorted(mis["model"].unique()),
    format_func=lambda m: MODEL_NAMES.get(m, m),
)
sub = mis[mis["model"] == model_sel].copy()
st.caption(i18n.t("errors.mis_caption", n=len(sub), m=MODEL_NAMES.get(model_sel, model_sel)))
sub_disp = sub[["sample_id", "true_name", "pred_name"]].copy()
sub_disp["true_name"] = sub_disp["true_name"].map(loc_class)
sub_disp["pred_name"] = sub_disp["pred_name"].map(loc_class)
st.dataframe(
    sub_disp.rename(columns={
        "sample_id": i18n.t("errors.col_image"),
        "true_name": i18n.t("errors.col_true"),
        "pred_name": i18n.t("errors.col_pred")}),
    use_container_width=True, hide_index=True, height=320,
)
st.download_button(
    i18n.t("errors.download"), sub.to_csv(index=False).encode("utf-8"),
    f"misclassified_{model_sel}.csv", "text/csv",
)

# ------------------------------------------------------- cross-model overlap
st.markdown(f"### {i18n.t('errors.overlap_title')}")
st.caption(i18n.t("errors.overlap_caption"))
if mis is not None and not mis.empty:
    per_sample = mis.groupby("sample_id")["model"].nunique().reset_index(name="n_models")
    counts_k = per_sample["n_models"].value_counts().sort_index()
    fig = px.bar(
        x=counts_k.index.astype(str), y=counts_k.values,
        labels={"x": i18n.t("errors.overlap_models"), "y": "n"},
        title=i18n.t("errors.overlap_chart"),
        color_discrete_sequence=["#b91c1c"],
    )
    fig.update_layout(height=340, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(i18n.t("errors.overlap_note"))

ui.disclaimer()

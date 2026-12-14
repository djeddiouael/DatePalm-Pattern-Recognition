"""Page — Ensemble Learning (Phase 5): methods, metrics, probabilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st
from src import data_access as da, i18n, ui

ui.page_setup(i18n.t("ens.title"), i18n.t("ens.subtitle"))

comparison = da.test_model_comparison().copy()
BASE = {"svm_lbp": "SVM + LBP", "resnet50": "ResNet50", "simclr": "SimCLR"}
ENS = {"hard_voting": i18n.model_display("hard_voting"),
       "stacking_logistic_regression": i18n.model_display("stacking_logistic_regression")}
ALL_LABELS = {**BASE, **ENS}
comparison["Model"] = comparison["model"].map(ALL_LABELS).fillna(comparison["model"])
kind_map = {v: (i18n.t("ens.kind_ens") if v in ENS.values() else i18n.t("ens.kind_base"))
            for v in ALL_LABELS.values()}
comparison["kind"] = comparison["Model"].map(kind_map)

MODEL_COLORS_ENS = {i18n.t("ens.kind_base"): "#2563eb", i18n.t("ens.kind_ens"): "#be185d"}

# ---------------------------------------------------------- architecture explainer
st.markdown(f"### {i18n.t('ens.how_title')}")
c1, c2 = st.columns(2)
with c1:
    st.markdown(
        f"""
        <div class="dpr-card">
        <h3>{i18n.t('ens.hard_title')} <span class="accent">· majority vote</span></h3>
        {i18n.t('ens.hard_body')}
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="dpr-card">
        <h3>{i18n.t('ens.stack_title')} <span class="accent">· logistic regression</span></h3>
        {i18n.t('ens.stack_body')}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------- metrics comparison
st.markdown(f"### {i18n.t('ens.compare_title')}")
fig = px.bar(
    comparison, x="Model", y="f1_macro", color="kind",
    color_discrete_map=MODEL_COLORS_ENS,
    text=comparison["f1_macro"].map(lambda v: f"{v*100:.2f}%"),
    title=i18n.t("ens.f1_title"),
    labels={"f1_macro": "F1 (macro)", "kind": i18n.t("dataset.split")},
)
fig.update_traces(textposition="outside")
fig.update_layout(height=400, showlegend=True, yaxis_tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)

metrics_long = comparison.melt(
    id_vars=["Model", "kind"],
    value_vars=["accuracy", "balanced_accuracy", "f1_macro"],
    var_name="metric", value_name="value",
)
metrics_long["metric"] = metrics_long["metric"].str.replace("_", " ").str.title()
fig = px.bar(
    metrics_long, x="Model", y="value", color="metric", barmode="group",
    title=i18n.t("ens.metrics_title"),
    labels={"value": "Score", "Model": ""},
    color_discrete_sequence=px.colors.sequential.Emrld,
)
fig.update_layout(height=420, yaxis_tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    comparison[["Model", "accuracy", "balanced_accuracy", "precision_macro",
                "recall_macro", "f1_macro"]].assign(
        Model=comparison["Model"],
    ).rename(columns={c: c.replace("_", " ").title() for c in
                      ["accuracy", "balanced_accuracy", "precision_macro",
                       "recall_macro", "f1_macro"]}),
    use_container_width=True, hide_index=True,
)

# ---------------------------------------------------------- stacking probabilities
st.markdown(f"### {i18n.t('ens.stack_probs_title')}")
st.caption(i18n.t("ens.stack_probs_caption"))
stack_preds_path = da.OUT_ENSEMBLE_TEST / "stacking_test_predictions.csv"
if stack_preds_path.is_file():
    sp = pd.read_csv(stack_preds_path)
    prob_cols = ["prob_0", "prob_1", "prob_2"]
    fig = px.histogram(
        sp.melt(value_vars=prob_cols, var_name="class", value_name="probability"),
        x="probability", color="class", nbins=40, barmode="overlay",
        opacity=0.65,
        color_discrete_map={"prob_0": da.CLASS_COLORS_PX[0],
                            "prob_1": da.CLASS_COLORS_PX[1],
                            "prob_2": da.CLASS_COLORS_PX[2]},
        title=i18n.t("ens.prob_dist_title"),
        labels={"probability": i18n.t("ens.confidence"), "class": i18n.t("dataset.class_col")},
    )
    fig.update_layout(height=360, legend_title_text=i18n.t("dataset.class_col"))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"**{i18n.t('ens.conf_title')}**")
    summ = pd.DataFrame({
        i18n.t("ens.statistic"):
            [i18n.t("ens.mean"), i18n.t("ens.median"), i18n.t("ens.min"),
             i18n.t("ens.max"), i18n.t("ens.std")],
        i18n.t("ens.confidence"): [sp["confidence"].mean(), sp["confidence"].median(),
                       sp["confidence"].min(), sp["confidence"].max(),
                       sp["confidence"].std()],
    })
    st.dataframe(summ.assign(**{i18n.t("ens.confidence"): lambda d: d[i18n.t("ens.confidence")].round(4)}),
                 use_container_width=True, hide_index=True)

# ---------------------------------------------------------- ensemble confusion
st.markdown(f"### {i18n.t('ens.cm_title')}")
cm = da.ensemble_confusion_matrices()
sel = st.radio(i18n.t("ens.kind_ens"), list(cm.keys()), horizontal=True)
mat = cm[sel]
labels = [i18n.class_name(i) for i in range(3)]
fig = px.imshow(
    mat, x=labels, y=labels, color_continuous_scale="Purples", aspect="auto",
    title=i18n.t("perf.cm_chart_title", m=i18n.model_display(sel)),
    labels={"x": i18n.t("ens.predicted"), "y": i18n.t("ens.true")},
)
for i in range(3):
    for j in range(3):
        fig.add_annotation(x=j, y=i, text=str(mat[i, j]), showarrow=False,
                           font=dict(size=16))
fig.update_layout(height=400)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------- agreement analysis
st.markdown(f"### {i18n.t('ens.agree_title')}")
st.caption(i18n.t("ens.agree_caption"))
vp = da.voting_predictions()
if vp is not None and not vp.empty and "agreement" in vp.columns:
    vp = vp.copy()
    vp["correct"] = (vp["prediction"] == vp["true_label"]).astype(int)
    vp["unanimous"] = vp["agreement"] >= 0.999
    n = len(vp)

    fig = px.histogram(
        vp, x="agreement", nbins=20,
        title=i18n.t("ens.agree_chart"),
        labels={"agreement": i18n.t("ens.agree_chart"), "count": "n"},
        color_discrete_sequence=["#0f766e"],
    )
    fig.update_layout(height=340, showlegend=False, bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)

    u = vp[vp["unanimous"]]
    s = vp[~vp["unanimous"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(i18n.t("ens.agree_unanimous"), f"{len(u)} ({len(u)/n*100:.1f}%)")
    c2.metric(i18n.t("ens.agree_split"), f"{len(s)} ({len(s)/n*100:.1f}%)")
    c3.metric(i18n.t("ens.agree_acc_unanimous"),
              f"{u['correct'].mean()*100:.2f}%" if len(u) else "—")
    c4.metric(i18n.t("ens.agree_acc_split"),
              f"{s['correct'].mean()*100:.2f}%" if len(s) else "—")
    st.caption(i18n.t("ens.agree_n", n=n))

ui.disclaimer()

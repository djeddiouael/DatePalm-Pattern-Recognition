"""Page — Feature Space Explorer: real PCA / t-SNE embeddings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st
from src import data_access as da, i18n, ui

ui.page_setup(i18n.t("features.title"), i18n.t("features.subtitle"))

MODELS = {"resnet50": "ResNet50", "simclr": "SimCLR", "svm_lbp": "SVM + LBP"}
model = st.selectbox(i18n.t("features.model"), list(MODELS),
                     format_func=lambda k: MODELS[k])
kind = st.radio(i18n.t("features.projection"),
                [i18n.t("features.pca"), i18n.t("features.tsne")], horizontal=True)
proj_key = "pca" if i18n.t("features.pca") == kind else "tsne"

coords = da.embedding_coords(model, proj_key)
summary = da.feature_analysis_summary(model)
pca_ev = da.pca_explained_variance().get(model)

if coords is None:
    st.warning(i18n.t("features.unavailable"))
    st.stop()

# localize class names for display
coords = coords.copy()
coords["class_name"] = coords["class_name"].map(
    lambda c: i18n.class_name(da.CLASS_NAMES.index(c)) if c in da.CLASS_NAMES else c
)
color_map = dict(zip([i18n.class_name(i) for i in range(3)], da.CLASS_COLORS_PX))

# ------------------------------------------------------------------ scatter
fig = px.scatter(
    coords, x="x", y="y", color="class_name",
    color_discrete_map=color_map,
    hover_data={"sample_id": True, "x": False, "y": False},
    title=i18n.t("features.scatter_title", model=MODELS[model], kind=kind),
    labels={"x": f"{kind} 1", "y": f"{kind} 2",
            "class_name": i18n.t("features.true_class")},
)
fig.update_traces(marker=dict(size=7, opacity=0.8))
fig.update_layout(height=520, legend_title_text=i18n.t("dataset.class_col"))
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ stats
st.markdown(f"### {i18n.t('features.stats_title')}")
c1, c2, c3, c4 = st.columns(4)
if summary:
    c1.metric(i18n.t("features.dims"), f"{summary.get('n_features', '—'):,}")
    c2.metric(i18n.t("features.samples"), f"{summary.get('n_samples', '—'):,}")
    c3.metric(i18n.t("features.pc1"), f"{summary.get('variance_pc1', 0) * 100:.1f}%")
    c4.metric(i18n.t("features.pc2"), f"{summary.get('variance_pc2', 0) * 100:.1f}%")
    if summary.get("silhouette_pca10") is not None:
        st.caption(i18n.t("features.silhouette",
                          v=f"{summary['silhouette_pca10']:.3f}"))

st.markdown(f"### {i18n.t('features.cross_title')}")
fsc = da.feature_space_comparison()
fsc_display = fsc.rename(columns={
    "model": "Model", "n_features": i18n.t("features.dims"),
    "pc1_variance": "PC1 var.", "pc2_variance": "PC2 var.",
    "first10_variance": "First-10 var.", "silhouette_pca10": "Silhouette (PCA-10)",
})
fsc_display["Model"] = fsc_display["Model"].map(MODELS).fillna(fsc_display["Model"])
for col in ("PC1 var.", "PC2 var.", "First-10 var.", "Silhouette (PCA-10)"):
    fsc_display[col] = (fsc_display[col] * 100).round(2) if "var." in col else fsc_display[col].round(3)
st.dataframe(fsc_display, use_container_width=True, hide_index=True)

fig = px.bar(
    fsc.assign(Model=fsc["model"].map(MODELS)),
    x="Model", y="silhouette_pca10",
    color="Model",
    color_discrete_map={"ResNet50": "#2563eb", "SimCLR": "#7c3aed", "SVM + LBP": "#92400e"},
    text=fsc["silhouette_pca10"].round(3),
    title=i18n.t("features.sep_title"),
    labels={"silhouette_pca10": i18n.t("features.sep_axis")},
)
fig.update_traces(textposition="outside")
fig.update_layout(height=380, showlegend=False)
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ scree plot
if pca_ev is not None and not pca_ev.empty:
    st.markdown(f"### {i18n.t('features.scree_title')}")
    st.caption(i18n.t("features.scree_caption"))
    fig = px.line(
        pca_ev.head(30), x="component", y="explained_variance_ratio",
        markers=True,
        title=i18n.t("features.scree_title"),
        labels={"component": "Component", "explained_variance_ratio": "% variance"},
    )
    fig.add_scatter(
        x=pca_ev.head(30)["component"],
        y=pca_ev.head(30)["cumulative_explained_variance_ratio"],
        mode="lines+markers", name="Cumulative",
        yaxis="y2",
    )
    fig.update_layout(
        height=380, yaxis=dict(title="Explained variance ratio", tickformat=".1%"),
        yaxis2=dict(title="Cumulative", overlaying="y", side="right", tickformat=".0%"),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ explanations
st.markdown(f"### {i18n.t('features.explain_title')}")
suffixes = ["q", "h", "o", "l"] if proj_key == "pca" else ["q", "h", "l"]
for suffix in suffixes:
    txt = i18n.t(f"features.explain_{proj_key}_{suffix}")
    head, _, body = txt.partition(":")
    st.markdown(f"- **{head.strip()}:** {body.strip()}")
st.caption(i18n.t("features.silhouette_note"))

st.caption(i18n.t("features.caption"))

ui.disclaimer()

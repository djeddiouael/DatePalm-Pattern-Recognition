"""Page — Dataset Explorer: real split statistics and distributions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src import data_access as da, dataset_match, i18n, ui

ui.page_setup(i18n.t("dataset.title"), i18n.t("dataset.subtitle"))

report = da.dataset_report()
counts = da.split_counts()

try:
    didx = st.cache_resource(dataset_match.DatasetIndex)()
except dataset_match.DatasetIndexUnavailableError:
    didx = None

# class-name mapping for localized charts
def localized_classes(df: pd.DataFrame, col: str = "class") -> pd.DataFrame:
    df = df.copy()
    df[col] = df[col].map(lambda c: i18n.class_name(da.CLASS_NAMES.index(c))
                          if c in da.CLASS_NAMES else c)
    return df

SPLIT_AR = {"Train": i18n.t("dataset.train"), "Validation": i18n.t("dataset.val"),
            "Test": i18n.t("dataset.test")}

# ---------------------------------------------------------------- stats cards
st.markdown(f"### {i18n.t('dataset.overview')}")
c1, c2, c3, c4 = st.columns(4)
c1.metric(i18n.t("dataset.total_clean"), f"{report.get('final_total_images', '—'):,}")
c2.metric(i18n.t("dataset.raw"), f"{report.get('total_images_raw', '—'):,}")
c3.metric(i18n.t("dataset.classes"), "3")
c4.metric(i18n.t("dataset.dupes"), str(report.get("duplicate_analysis", {}).get("extra_copies", "—")))

st.markdown(f"**{i18n.t('dataset.source')}:** " + report.get("source", "—") +
            f" · **{i18n.t('dataset.license')}:** {i18n.t('dataset.academic')}")

st.markdown(f"### {i18n.t('dataset.per_split')}")

# pivot for charts
pivot = counts.pivot(index="class", columns="split", values="count").reindex(da.CLASS_NAMES)
st.dataframe(
    pivot.style.format("{:,.0f}").background_gradient(cmap="Greens", axis=None),
    use_container_width=True,
)

col1, col2 = st.columns(2)
with col1:
    fig = px.bar(
        localized_classes(counts), x="split", y="count", color="class",
        color_discrete_map=dict(zip([i18n.class_name(i) for i in range(3)], da.CLASS_COLORS_PX)),
        barmode="group", text="count",
        title=i18n.t("dataset.chart1"),
        labels={"count": i18n.t("dataset.images"), "split": i18n.t("dataset.split"),
                "class": i18n.t("dataset.class_col")},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=380, legend_title_text=i18n.t("dataset.class_col"))
    st.plotly_chart(fig, use_container_width=True)
with col2:
    totals = counts.groupby("class")["count"].sum().reindex(da.CLASS_NAMES)
    fig = px.pie(
        totals.reset_index(), names="class", values="count",
        color="class",
        color_discrete_map=dict(zip(da.CLASS_NAMES, da.CLASS_COLORS_PX)),
        hole=0.55,
        title=i18n.t("dataset.chart2"),
    )
    fig.update_traces(textinfo="percent+label")
    st.plotly_chart(fig, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    fig = px.bar(
        localized_classes(counts), x="class", y="count", color="split",
        color_discrete_sequence=px.colors.sequential.Emrld,
        barmode="stack", text="count",
        title=i18n.t("dataset.chart3"),
        labels={"count": i18n.t("dataset.images"), "class": i18n.t("dataset.class_col"),
                "split": i18n.t("dataset.split")},
    )
    fig.update_traces(textposition="inside")
    st.plotly_chart(fig, use_container_width=True)
with col4:
    # imbalance view
    test_counts = counts[counts["split"] == "Test"].set_index("class")["count"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[i18n.class_name(da.CLASS_NAMES.index(c)) for c in test_counts.index],
        y=test_counts.values,
        marker_color=[da.CLASS_COLORS_PX[da.CLASS_NAMES.index(c)] for c in test_counts.index],
        text=test_counts.values, textposition="outside",
    ))
    fig.add_hline(y=test_counts.mean(), line_dash="dash", line_color="#9ca3af",
                  annotation_text=f"{i18n.t('dataset.mean_line')} = {test_counts.mean():.0f}")
    fig.update_layout(title=i18n.t("dataset.chart4"), height=380,
                      yaxis_title=i18n.t("dataset.images"), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

st.markdown(f"### {i18n.t('dataset.cleaning')}")
notes = report.get("cleaning_decisions", {})
if notes:
    for k, v in notes.items():
        st.markdown(f"- **{k.replace('_', ' ').title()}:** {v}")
imb = report.get("imbalance_note")
if imb:
    st.info(imb)

st.markdown(f"### {i18n.t('dataset.split_summary')}")
st.dataframe(
    counts.groupby("split")["count"].sum().rename("images").reset_index()
    .assign(pct=lambda d: (d["images"] / d["images"].sum() * 100).round(2).astype(str) + "%"),
    use_container_width=True, hide_index=True,
)

# ------------------------------------------------------------- interactive filter
st.markdown(f"### {i18n.t('dataset.filter')}")
fc1, fc2 = st.columns(2)
cls_filter = fc1.selectbox(
    i18n.t("dataset.filter_class"),
    [i18n.t("dataset.filter_all")] + [i18n.class_name(i) for i in range(3)],
)
split_filter = fc2.selectbox(
    i18n.t("dataset.filter_split"),
    [i18n.t("dataset.filter_all"), i18n.t("dataset.train"),
     i18n.t("dataset.val"), i18n.t("dataset.test")],
)
mask = pd.Series(True, index=counts.index)
if cls_filter != i18n.t("dataset.filter_all"):
    mask &= counts["class"].map(
        lambda c: i18n.class_name(da.CLASS_NAMES.index(c)) if c in da.CLASS_NAMES else c
    ) == cls_filter
if split_filter != i18n.t("dataset.filter_all"):
    rev = {v: k for k, v in SPLIT_AR.items()}
    mask &= counts["split"].isin([rev.get(split_filter, split_filter)])
sub = counts[mask]
st.caption(i18n.t("dataset.filter_result",
                   cls=cls_filter, split=split_filter, n=int(sub["count"].sum())))
st.dataframe(
    sub.pivot_table(index="class", columns="split", values="count",
                    aggfunc="sum", fill_value=0).reset_index(),
    use_container_width=True, hide_index=True,
)

# ------------------------------------------------------------- integrity & formats
st.markdown(f"### {i18n.t('dataset.integrity')}")
ext = report.get("file_extensions", {})
corrupt = report.get("corrupted_images", {})
ext_items = " · ".join(f"{k}: {v:,}" for k, v in ext.items()) or "—"
n_corrupt = corrupt.get("count", 0) if isinstance(corrupt, dict) else corrupt
st.markdown(
    f'<div class="dpr-card" style="padding:1.1rem 1.4rem;">'
    f'<div class="dpr-kv"><span class="k">{i18n.t("dataset.formats")}</span>'
    f'<span class="v" style="font-weight:500;font-size:.85rem;">{ext_items}</span></div>'
    f'<div class="dpr-kv"><span class="k">{i18n.t("dataset.color_modes")}</span>'
    f'<span class="v">{report.get("color_modes", "—")}</span></div>'
    f'<div class="dpr-kv"><span class="k">{i18n.t("dataset.corrupted")}</span>'
    f'<span class="v">{n_corrupt}</span></div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------- dimensions
if didx is not None:
    st.markdown(f"### {i18n.t('dataset.dims_title')}")
    dims = didx.dataset_dimensions()
    st.caption(i18n.t("dataset.dims_note", n=dims["n"]))
    st.markdown(
        f'<div class="dpr-card" style="padding:1.1rem 1.4rem;">'
        f'<div class="dpr-kv"><span class="k">Width</span>'
        f'<span class="v">{dims["width_min"]}–{dims["width_max"]} px (μ {dims["width_mean"]})</span></div>'
        f'<div class="dpr-kv"><span class="k">Height</span>'
        f'<span class="v">{dims["height_min"]}–{dims["height_max"]} px (μ {dims["height_mean"]})</span></div>'
        f'<div class="dpr-kv"><span class="k">Median</span>'
        f'<span class="v">{dims["width_median"]:.0f}×{dims["height_median"]:.0f}</span></div>'
        f'<div class="dpr-kv"><span class="k">Indexed</span>'
        f'<span class="v">{dims["n"]:,}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption(i18n.t("dataset.index_note",
                      n=dims["n"], d=report.get("duplicate_analysis", {}).get("extra_copies", "?"),
                      c=report.get("final_total_images", "?")))

# ------------------------------------------------------------- gallery
st.markdown(f"### {i18n.t('dataset.gallery')}")
st.caption(i18n.t("dataset.gallery_note"))
samples_dir = Path(__file__).resolve().parents[1] / "assets" / "samples"
sample_files = sorted(samples_dir.glob("*.jpg")) + sorted(samples_dir.glob("*.jpeg")) + sorted(samples_dir.glob("*.png"))
if sample_files:
    import base64

    def _cls_of(name: str) -> int:
        if name.startswith("brown"):
            return 0
        if name.startswith("healthy"):
            return 1
        return 2

    by_class: dict[int, list] = {0: [], 1: [], 2: []}
    for f in sample_files:
        by_class[_cls_of(f.name)].append(f)

    rows_html = ""
    for cls_idx in (0, 1, 2):
        files = by_class[cls_idx]
        if not files:
            continue
        cells = ""
        for f in files:
            b64 = base64.b64encode(f.read_bytes()).decode("ascii")
            cells += (
                f'<td style="padding:.4rem .5rem;text-align:center;">'
                f'<img src="data:image/jpeg;base64,{b64}" '
                f'style="width:100%;max-width:180px;border-radius:10px;'
                f'border:1px solid #e6e9ee;display:block;margin:0 auto;"/>'
                f'<div style="font-size:.72rem;color:#6b7280;margin-top:.3rem;">'
                f'{f.name}</div></td>'
            )
        rows_html += (
            f'<tr>'
            f'<td style="padding:.5rem .8rem;vertical-align:middle;white-space:nowrap;">'
            f'<span class="dpr-dot" style="display:inline-block;width:11px;height:11px;'
            f'border-radius:50%;background:{ui.CLASS_COLORS[cls_idx]};margin-inline-end:.45rem;"></span>'
            f'<b>{i18n.class_name(cls_idx)}</b><br/>'
            f'<span style="font-size:.74rem;color:#9ca3af;font-style:italic;">'
            f'{i18n.t(f"class.{cls_idx}.sci")}</span></td>'
            f'{cells}</tr>'
        )
    st.markdown(
        f'<div class="dpr-card" style="padding:.8rem 1rem;overflow-x:auto;">'
        f'<table style="border-collapse:collapse;width:100%;">{rows_html}</table>'
        f'</div>',
        unsafe_allow_html=True,
    )
else:
    st.info(i18n.t("dataset.gallery_note"))

st.caption(i18n.t("dataset.caption"))

ui.disclaimer()

"""Page — persistent analysis history (SQLite)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from src import history, i18n, ui

ui.page_setup(i18n.t("hist.title"), i18n.t("hist.subtitle"))

rows = history.recent(limit=500)

if not rows:
    st.info(i18n.t("hist.empty"))
    ui.disclaimer()
    st.stop()

st.caption(i18n.t("hist.count", n=len(rows)))

GATE_LABEL = {
    "ACCEPTED": "mon.accepted", "UNCERTAIN": "mon.uncertain", "REJECTED": "mon.rejected",
}
MATCH_LABEL = {
    "exact": "match.st_exact", "near_dup": "match.st_near_dup",
    "similar": "match.st_similar", "external": "match.st_external",
    "unavailable": "match.st_unavailable", None: "—",
}
REASON_CODES = {"invalid_image", "unsupported_type", "too_small", "blank",
                "ood_reject", "uncertainty_high", "domain_edge"}

def _reasons_text(reasons) -> str:
    out = []
    for r in reasons or []:
        code = r.get("code") if isinstance(r, dict) else r
        if code in REASON_CODES:
            params = r.get("params", {}) if isinstance(r, dict) else {}
            out.append(i18n.t(f"reason.{code}", **params))
        else:
            out.append(str(code)[:80])
    return "; ".join(out)

df = pd.DataFrame([{
    i18n.t("hist.col_ts"): r["ts"].replace("T", " ")[:19],
    i18n.t("hist.col_file"): r["filename"] or "—",
    i18n.t("hist.col_model"): r["model"] or "—",
    i18n.t("hist.col_gate"): i18n.t(GATE_LABEL.get(r["gate_status"], "mon.rejected")),
    i18n.t("hist.col_pred"): r["prediction"] or "—",
    i18n.t("hist.col_match"): i18n.t(MATCH_LABEL.get(r["match_status"], "match.st_unavailable")),
    i18n.t("hist.col_time"): r["latency_ms"] if r["latency_ms"] is not None else "—",
    i18n.t("hist.col_source"): i18n.t({"batch": "hist.src_batch",
                                      "comparison": "hist.src_comparison"}.get(
                                          r["source"], "hist.src_single")),
    i18n.t("hist.col_reasons"): _reasons_text(r["reasons"]),
} for r in rows])
# Row index = database id so selections map directly to deletable rows.
df.index = pd.Index([r["id"] for r in rows], name="id")

st.caption(i18n.t("hist.select_hint"))
event = st.dataframe(
    df, use_container_width=True, hide_index=True, height=420,
    on_select="rerun", selection_mode="multi-row", key="hist_table",
)
selected_ids = list(event.selection.rows) if event and event.selection else []
# selection.rows gives positional indices -> map back to db ids
selected_db_ids = [int(df.index[i]) for i in selected_ids]

b1, b2, b3 = st.columns([1, 1, 2])
with b1:
    if st.button(i18n.t("hist.delete_selected"), disabled=not selected_db_ids,
                 type="secondary", use_container_width=True):
        n = history.delete(selected_db_ids)
        st.toast(i18n.t("hist.deleted", n=n), icon="🗑️")
        st.rerun()
with b2:
    if st.button(i18n.t("hist.clear_all"), type="secondary",
                 use_container_width=True):
        n = history.clear_all()
        st.toast(i18n.t("hist.cleared", n=n), icon="🧹")
        st.rerun()
with b3:
    st.download_button(
        i18n.t("common.download_csv"),
        df.reset_index(drop=True).to_csv(index=False).encode("utf-8"),
        "analysis_history.csv", "text/csv",
        use_container_width=True,
    )

ui.disclaimer()

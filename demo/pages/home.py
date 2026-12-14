"""Page 1 — Home: real-time system monitoring dashboard (card grid)."""

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st
from src import abstention, activity, data_access as da, i18n, model_loader, ui

ui.inject_css()

status = model_loader.model_status()
n_available = sum(1 for v in status.values() if v["available"])

ui.hero_banner()

st.caption(i18n.t("mon.live_note"))


def _card(title: str, body: str) -> str:
    return f'<div class="dpr-card"><h3>{title}</h3>{body}</div>'


def _kpi(value: str, label: str, cls: str = "") -> str:
    return (f'<div class="dpr-card dpr-stat-card">'
            f'<div class="dpr-mini {cls}">{value}</div>'
            f'<div class="lbl">{label}</div></div>')


def _kv(k: str, v: str) -> str:
    return f'<div class="dpr-kv"><span class="k">{k}</span><span class="v">{v}</span></div>'


def _pill(ok: bool, text: str = "OK") -> str:
    return f'<span class="dpr-pill {"ok" if ok else "off"}">{text}</span>'


@st.fragment(run_every=timedelta(seconds=5))
def monitor() -> None:
    """Live system monitor — every info in its own card, refreshed every 5 s."""
    act = activity.snapshot()

    calib_ok = abstention.CALIBRATION_PATH.is_file()
    if n_available == 3 and calib_ok:
        sys_state, sys_cls = i18n.t("mon.operational"), "ok"
    elif n_available >= 1:
        sys_state, sys_cls = i18n.t("mon.degraded"), "warn"
    else:
        sys_state, sys_cls = i18n.t("mon.down"), "bad"

    # ---------------- real data ----------------
    try:
        comp = da.test_model_comparison().set_index("model")
    except Exception:
        comp = pd.DataFrame()

    gate = None
    if calib_ok:
        try:
            gate = st.cache_resource(abstention.AbstentionGate)()
        except Exception:
            gate = None

    emb_n = sum(
        1 for m in ("resnet50", "simclr", "svm_lbp")
        if (da.OUT_FEATURES / m / "pca_2d.csv").is_file()
    )

    # =================================================  KPI row (4 cards)
    kpis = "".join([
        _kpi(sys_state, i18n.t("mon.system_status"), sys_cls),
        _kpi(f"{n_available} / 3", i18n.t("mon.models_online")),
        _kpi(str(act["analyses"]), i18n.t("mon.session_analyses")),
        _kpi("99.75%", i18n.t("mon.best_acc")),
    ])

    # =================================================  model cards (3)
    model_cards = []
    for key, info in status.items():
        ok = info["available"]
        body = (
            f'<div style="margin-bottom:.5rem;">{_pill(ok, i18n.t("status.ready" if ok else "status.missing"))}'
            f' <span class="dpr-muted" style="font-size:.78rem;">'
            f'{i18n.t("mon.ckpt")}: {i18n.t("mon.present" if info["checkpoint_present"] else "mon.absent")}</span></div>'
            f'<div class="dpr-muted" style="font-size:.8rem;margin-bottom:.4rem;">{info["architecture"]}</div>'
        )
        if key in comp.index:
            r = comp.loc[key]
            body += (_kv(i18n.t("mon.test_acc"), f'{r.get("accuracy", 0) * 100:.2f}%')
                     + _kv(i18n.t("mon.test_f1"), f'{r.get("f1_macro", 0) * 100:.2f}%'))
        else:
            body += f'<div class="dpr-muted" style="font-size:.8rem;">{i18n.t("mon.model_metrics_pending")}</div>'
        if act["last"] and act["last"]["model"] == info["display"] and act["last"].get("latency_ms"):
            body += _kv(i18n.t("mon.latency"), f'{act["last"]["latency_ms"]} ms')
        model_cards.append(_card(info["display"], body))

    # =================================================  pipeline card
    def _check(label: str, ok: bool, detail: str = "") -> str:
        det = f' <span class="dpr-muted" style="font-size:.75rem;">{detail}</span>' if detail else ""
        return _kv(label, _pill(ok) + det)

    checks = [
        _check("SVM + LBP", model_loader.SVM_LBP_PATH.is_file(),
               f'{model_loader.SVM_LBP_PATH.stat().st_size / 1e6:.0f} MB'
               if model_loader.SVM_LBP_PATH.is_file() else ""),
        _check("ResNet50 .pth", model_loader.RESNET50_PATH.is_file()),
        _check("SimCLR .pth", model_loader.SIMCLR_PATH.is_file()),
        _check(i18n.t("mon.calib"), calib_ok and gate is not None,
               f"n={gate.n_val}" if gate else ""),
        _check(i18n.t("mon.split_file"), da.SPLIT_PATH.is_file()),
        _check(i18n.t("mon.test_outputs"), da.OUT_TEST.is_dir()),
        _check(i18n.t("mon.embeddings"), emb_n == 3,
               i18n.t("mon.emb_count", n=emb_n)),
    ]
    pipeline_card = _card(i18n.t("mon.pipeline_title"), "".join(checks))

    # =================================================  thresholds card
    if gate is not None:
        thr = gate.thresholds
        thr_body = (
            _kv("OOD reject", f'>{thr.get("ood_reject_distance", "—"):.1f}')
            + _kv("OOD uncertain", f'>{thr.get("ood_uncertain_distance", "—"):.1f}')
            + _kv("Margin reject", f'<{thr.get("margin_reject", "—"):.2f}')
            + _kv(i18n.t("mon.ref_set"),
                  f'{i18n.t("mon.ref_set_val", n=gate.n_val)} · val acc {gate.val_accuracy * 100:.1f}%')
        )
    else:
        thr_body = f'<div class="dpr-muted" style="font-size:.85rem;">{i18n.t("mon.alert_missing_calib")}</div>'
    thr_card = _card(i18n.t("mon.thresholds"), thr_body)

    # =================================================  activity card
    act_body = (
        _kv(i18n.t("mon.accepted"), f'<span style="color:#15803d;font-weight:700;">{act["accepted"]}</span>')
        + _kv(i18n.t("mon.uncertain"), f'<span style="color:#b45309;font-weight:700;">{act["uncertain"]}</span>')
        + _kv(i18n.t("mon.rejected"), f'<span style="color:#b91c1c;font-weight:700;">{act["rejected"]}</span>')
        + _kv(i18n.t("mon.session_analyses"), str(act["analyses"]))
    )
    activity_card = _card(i18n.t("mon.activity_title"), act_body)

    # =================================================  last prediction card
    last = act["last"]
    if last:
        last_body = (
            f'<div class="dpr-big" style="color:{ui.CLASS_COLORS.get(last["class_idx"], "#374151")}">'
            f'{i18n.class_name(last["class_idx"])}</div>'
            + _kv("Model", last["model"])
            + _kv("Gate", last["gate"])
            + (_kv(i18n.t("mon.latency"), f'{last["latency_ms"]} ms')
               if last.get("latency_ms") else "")
        )
    else:
        last_body = f'<div class="dpr-muted" style="font-size:.88rem;">{i18n.t("mon.none_yet")}</div>'
    last_card = _card(i18n.t("mon.last_prediction"), last_body)

    # =================================================  alerts card
    alerts = []
    if not model_loader.RESNET50_PATH.is_file() or not model_loader.SIMCLR_PATH.is_file():
        alerts.append(i18n.t("mon.alert_missing_ckpt"))
    if gate is None:
        alerts.append(i18n.t("mon.alert_missing_calib"))
    if not alerts:
        alerts.append(f'<span style="color:#15803d;">{i18n.t("mon.all_ok")}</span>')
    alerts_card = _card(i18n.t("mon.alerts_title"),
                        "".join(f'<div style="font-size:.85rem;padding:.3rem 0;">• {a}</div>' for a in alerts))

    # =================================================  render grid
    st.markdown(f'<div class="dpr-grid-4">{kpis}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="dpr-grid">{"".join(model_cards)}{pipeline_card}{thr_card}'
        f'{activity_card}{last_card}{alerts_card}</div>',
        unsafe_allow_html=True,
    )

    # =================================================  class distribution chart
    preds = act["predictions"]
    if sum(preds.values()) > 0:
        df = pd.DataFrame({
            "class": [i18n.class_name(i) for i in range(3)],
            "count": [preds[i] for i in range(3)],
        })
        fig = px.bar(df, x="class", y="count", color="class",
                     color_discrete_map=dict(zip(
                         [i18n.class_name(i) for i in range(3)],
                         da.CLASS_COLORS_PX)),
                     title=i18n.t("mon.class_dist"),
                     labels={"class": "", "count": ""})
        fig.update_layout(height=280, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


monitor()

st.markdown("---")
col_btn, col_note = st.columns([1, 2])
with col_btn:
    st.page_link("pages/detection.py", label=i18n.t("home.cta"))
with col_note:
    st.caption(i18n.t("home.cta_note"))

ui.disclaimer()

"""Shared UI helpers: stylesheet injection, hero, class legend, result card."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from . import i18n, model_loader

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"

# Applies the `dark` class on the PARENT document's <html>: persisted choice in
# localStorage wins, otherwise the OS/browser prefers-color-scheme decides.
# A floating button toggles it without a Streamlit rerun. Runs inside a
# same-origin components iframe because <script> tags in st.markdown do not
# execute.
DARK_MODE_JS = """
<script>
(function () {
  var p;
  try { p = window.parent; if (!p.document) throw 0; p.document.documentElement; }
  catch (e) { p = window; }  // cross-origin fallback: theme stays light
  function applyTheme() {
    try {
      var saved = p.localStorage.getItem('dpr-theme');
      var dark = saved ? saved === 'dark'
          : (p.matchMedia && p.matchMedia('(prefers-color-scheme: dark)').matches);
      p.document.documentElement.classList.toggle('dark', dark);
    } catch (e) {}
  }
  function mount() {
    applyTheme();
    if (p.document.getElementById('dpr-theme-btn')) return;
    var b = p.document.createElement('button');
    b.id = 'dpr-theme-btn';
    b.type = 'button';
    b.textContent = '\\u25D0';
    b.title = 'Toggle dark mode';
    b.setAttribute('aria-label', 'Toggle dark mode');
    b.style.cssText = 'position:fixed;bottom:18px;right:18px;z-index:9999;'
      + 'width:42px;height:42px;border-radius:50%;cursor:pointer;font-size:1.15rem;'
      + 'border:1px solid #2c3d55;background:#131e2c;color:#dbe4ef;'
      + 'box-shadow:0 2px 10px rgba(0,0,0,.45);';
    b.addEventListener('click', function () {
      var dark = !p.document.documentElement.classList.contains('dark');
      p.document.documentElement.classList.toggle('dark', dark);
      p.localStorage.setItem('dpr-theme', dark ? 'dark' : 'light');
    });
    p.document.body.appendChild(b);
  }
  try {
    if (p.document.body) { mount(); }
    else { p.addEventListener('DOMContentLoaded', mount); }
  } catch (e) {}
})();
</script>
"""

# Scientific class colors: brown/red, green, amber/orange
CLASS_COLORS = {0: "#92400e", 1: "#15803d", 2: "#d97706"}

APP_VERSION = "1.0.0"

# Applied only in Arabic mode: right-to-left layout for text containers.
RTL_CSS = """
section.main, [data-testid="stMain"], .block-container {
    direction: rtl;
    text-align: right;
}
.dpr-kv .k { text-align: right; }
"""


def inject_css() -> None:
    """Inject the shared stylesheet. Safe to call on every page."""
    css = STYLES_PATH.read_text(encoding="utf-8") if STYLES_PATH.is_file() else ""
    if i18n.is_rtl():
        css += RTL_CSS
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    components.html(DARK_MODE_JS, height=0, width=0)


def page_setup(title: str, subtitle: str | None = None, hero: bool = False) -> None:
    """Common page chrome: CSS + optional hero banner."""
    inject_css()
    if hero:
        st.markdown(
            '<div class="dpr-hero"><h1>DatePalm AI</h1>'
            f'<p>{i18n.t("app.subtitle")}</p>'
            f'<span class="tag">{i18n.t("home.tag")}</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="dpr-pagehead">'
            f'<h1>{title}</h1>'
            + (f'<p>{subtitle}</p>' if subtitle else "")
            + "</div>",
            unsafe_allow_html=True,
        )


def hero_banner(stats: dict[str, str] | None = None) -> None:
    import base64

    stats_html = ""
    if stats:
        stats_html = '<div class="hero-stats">' + "".join(
            f'<div class="hero-stat"><div class="num">{v}</div>'
            f'<div class="lbl">{k}</div></div>'
            for k, v in stats.items()
        ) + "</div>"

    img_html = ""
    hero_img = ASSETS_DIR / "hero_leaf.jpg"
    if hero_img.is_file():
        b64 = base64.b64encode(hero_img.read_bytes()).decode("ascii")
        img_html = (
            '<figure class="hero-fig">'
            f'<img src="data:image/jpeg;base64,{b64}" alt="dataset sample">'
            f'<figcaption>{i18n.t("home.hero_img")}</figcaption>'
            '</figure>'
        )

    st.markdown(
        '<div class="dpr-hero">'
        '<div class="hero-text">'
        '<h1>DatePalm AI</h1>'
        f'<p>{i18n.t("app.subtitle")}</p>'
        f'<span class="tag">{i18n.t("home.tag")}</span>'
        f"{stats_html}"
        '</div>'
        f"{img_html}"
        '</div>',
        unsafe_allow_html=True,
    )


def class_legend_card() -> None:
    rows = "".join(
        f'<div class="dpr-class">'
        f'<span class="dpr-dot" style="background:{CLASS_COLORS[i]}"></span>'
        f'<div><div class="name">{i18n.class_name(i)}</div>'
        f'<div class="sci">{i18n.t(f"class.{i}.sci")}</div></div>'
        f"</div>"
        for i in range(3)
    )
    st.markdown(
        f'<div class="dpr-card" style="padding:.5rem 1.2rem;">{rows}</div>',
        unsafe_allow_html=True,
    )


def model_status_card() -> None:
    status = model_loader.model_status()
    rows = ""
    for info in status.values():
        ok = info["available"]
        pill_cls = "ok" if ok else "off"
        state = i18n.t("status.ready" if ok else "status.missing")
        rows += (
            f'<div class="dpr-class">'
            f'<span class="dpr-dot" style="background:{"#16a34a" if ok else "#d1d5db"}"></span>'
            f'<div class="name" style="font-weight:500;">{info["display"]}</div>'
            f'<div><span class="dpr-pill {pill_cls}">{state}</span></div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="dpr-card" style="padding:.5rem 1.2rem;">{rows}</div>',
        unsafe_allow_html=True,
    )


def render_result(res: dict) -> None:
    """Render one prediction result as a professional card."""
    cls = res["class_idx"]
    color = CLASS_COLORS.get(cls, "#374151")
    probs_html = ""
    if res.get("probabilities"):
        rows = ""
        for idx in sorted(res["probabilities"]):
            pct = res["probabilities"][idx] * 100
            rows += (
                f'<div class="prob-row"><span class="k">{i18n.class_name(idx)}</span>'
                f'<span class="prob-bar"><i style="width:{pct:.1f}%"></i></span>'
                f'<span class="v">{pct:.1f}%</span></div>'
            )
        probs_html = (
            f'<div class="prob-head">{i18n.t("result.probabilities")}</div>{rows}'
        )
    else:
        probs_html = (
            "<div class='dpr-muted' style='margin-top:.6rem;'>"
            f"{i18n.t('result.no_probs')}</div>"
        )
    st.markdown(
        f"""
        <div class="dpr-result c{cls}">
            <div class="label">{i18n.t('result.prediction')}</div>
            <div class="pred" style="color:{color}">{i18n.class_name(cls)}</div>
            <div class="meta">
                <span class="chip">{res["model_display"]}</span>
                &nbsp;{i18n.t('result.time')}: <b>{res["inference_time_ms"]} ms</b>
            </div>
            <div class="desc">{i18n.class_desc(cls)}</div>
            {probs_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _reason_text(reason) -> str:
    """Translate a gate reason (dict {code, params} or legacy string)."""
    if isinstance(reason, str):
        return reason
    return i18n.t(f"reason.{reason.get('code', 'invalid_image')}",
                  **(reason.get("params") or {}))


def render_gate(report: dict) -> None:
    """Render the abstention gate outcome (ACCEPTED / UNCERTAIN / REJECTED)."""
    status = report.get("status", "REJECTED")
    title_key = {
        "ACCEPTED": "gate.accepted",
        "UNCERTAIN": "gate.uncertain",
        "REJECTED": "gate.rejected",
    }.get(status, "gate.rejected")
    reasons = "".join(f"<li>{_reason_text(r)}</li>" for r in report.get("reasons", []))
    checks = report.get("checks", {})
    check_labels = {
        "ood_distance": "gate.check.ood_distance",
        "ood_reject_threshold": "gate.check.ood_reject_threshold",
        "ood_uncertain_threshold": "gate.check.ood_uncertain_threshold",
        "matches_reference_sample": "gate.check.matches_reference_sample",
        "decision_margin": "gate.check.decision_margin",
        "margin_reject_threshold": "gate.check.margin_reject_threshold",
        "margin_uncertain_threshold": "gate.check.margin_uncertain_threshold",
    }
    checks_html = ""
    if checks:
        rows = ""
        for k, v in checks.items():
            label_key = check_labels.get(k)
            if label_key is None:
                continue
            label = i18n.t(label_key)
            if k == "matches_reference_sample":
                v = i18n.t("comparison.yes" if v else "comparison.no")
            rows += f'<div class="dpr-kv"><span class="k">{label}</span><span class="v">{v}</span></div>'
        checks_html = (
            f'<div class="b-card"><b>{i18n.t("gate.metrics")}</b>{rows}</div>'
        )
    st.markdown(
        f"""
        <div class="dpr-banner g-{status.lower()}">
            <div class="b-title">{i18n.t(title_key)}</div>
            {f'<ul>{reasons}</ul>' if reasons else ''}
            {checks_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_match(m: dict | None) -> None:
    """Render the dataset-identity match result (informational only)."""
    if not m:
        return
    status = m.get("status", "unavailable")
    title = i18n.t(f"match.{status}")
    rows = ""
    if status in ("exact", "near_dup", "similar"):
        rows += f'<div class="dpr-kv"><span class="k">{i18n.t("match.split_label")}</span>' \
                f'<span class="v">{i18n.t("dataset." + str(m.get("split", "test")))}</span></div>'
        ci = m.get("class_idx")
        if ci is not None:
            rows += f'<div class="dpr-kv"><span class="k">{i18n.t("match.class_label")}</span>' \
                    f'<span class="v">{i18n.class_name(int(ci))}</span></div>'
        rows += f'<div class="dpr-kv"><span class="k">{i18n.t("match.file_label")}</span>' \
                f'<span class="v" style="font-size:.78rem;">{m.get("filename", "")}</span></div>'
        if m.get("via") == "md5":
            rows += f'<div class="dpr-kv"><span class="k">{i18n.t("match.dist_label")}</span>' \
                    f'<span class="v">{i18n.t("match.via_md5")}</span></div>'
        elif m.get("distance_bits") is not None:
            rows += f'<div class="dpr-kv"><span class="k">{i18n.t("match.dist_label")}</span>' \
                    f'<span class="v">{m["distance_bits"]} bits</span></div>'
    else:
        rows += f'<div class="dpr-muted" style="font-size:.85rem;">{i18n.t("match.external_note")}</div>'
        if m.get("distance_bits") is not None:
            rows += f'<div class="dpr-kv"><span class="k">{i18n.t("match.dist_label")}</span>' \
                    f'<span class="v">{m["distance_bits"]} bits</span></div>'
    st.markdown(
        f"""
        <div class="dpr-banner m-{status}">
            <div class="b-title">{title}</div>
            <div class="b-card">{rows}</div>
            <div class="b-note">{i18n.t("match.note")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


FOOTER = ("Master 2 — Intelligence Artificielle Appliquée | "
          "Computer Vision & Pattern Recognition")


def disclaimer() -> None:
    st.markdown(
        f'<p class="dpr-disclaimer">{i18n.t("common.disclaimer")}</p>'
        f'<p class="dpr-footer">{FOOTER}</p>',
        unsafe_allow_html=True,
    )

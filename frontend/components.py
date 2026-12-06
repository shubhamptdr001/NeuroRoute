"""Reusable UI building blocks for the NeuroRoute Streamlit frontend."""

from contextlib import contextmanager
from html import escape
from typing import Iterator, Literal

import streamlit as st

_PATH_STYLES: dict[str, tuple[str, str, str]] = {
    # path_id_prefix -> (bg_color, text_color, default_label)
    "PATH_A": ("#F3E8FF", "#581C87", "PATH A · Simple"),
    "PATH_B": ("#EDE9FE", "#4C1D95", "PATH B · Vector RAG"),
    "PATH_C": ("#FAF5FF", "#6B21A8", "PATH C · Complex"),
    "PATH_D": ("#FEF3C7", "#92400E", "PATH D · Tool"),
    "VISION": ("#FCE7F3", "#9D174D", "VISION · Multimodal"),
}

_DOT_COLORS: dict[str, str] = {
    "green": "#22A55A",
    "amber": "#F59E0B",
    "red": "#EF4444",
}


@contextmanager
def tile(title: str, icon: str = "", height: str | int | None = None) -> Iterator[None]:
    """Render a rounded card container with a consistent heading."""
    kwargs: dict = {"border": True}
    if height is not None:
        kwargs["height"] = height
    with st.container(**kwargs):
        if title:
            prefix = f"<span>{escape(icon)}</span>" if icon else ""
            st.markdown(
                f'<div class="nr-tile-heading">{prefix}<span>{escape(title)}</span></div>',
                unsafe_allow_html=True,
            )
        yield


def metric_tile(
    label: str,
    value: str,
    delta: str | None = None,
    delta_tone: Literal["pos", "neg", "neutral"] = "neutral",
) -> None:
    """Render a compact stat/metric tile with an optional pill delta badge."""
    tone_cls = {
        "pos": "nr-delta-pos",
        "neg": "nr-delta-neg",
        "neutral": "nr-delta-neutral",
    }.get(delta_tone, "nr-delta-neutral")

    delta_html = (
        f'<div class="nr-stat-delta {tone_cls}">{escape(delta)}</div>'
        if delta
        else ""
    )
    st.markdown(
        f"""
        <div class="nr-stat-tile">
            <div class="nr-stat-label">{escape(label)}</div>
            <div class="nr-stat-value">{escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def path_badge(path_id: str, label: str | None = None) -> str:
    """Return HTML for a soft pastel badge corresponding to a NeuroRoute path."""
    upper = (path_id or "").upper()
    bg, fg, default_label = ("#F3F4F6", "#374151", path_id or "UNKNOWN")
    for prefix, style in _PATH_STYLES.items():
        if prefix in upper:
            bg, fg, default_label = style
            break
    text = label or default_label
    return (
        f'<span class="nr-badge" style="background-color:{bg};color:{fg};'
        f'border:1px solid {fg}22;">{escape(text)}</span>'
    )


def status_dot(state: Literal["green", "amber", "red"], label: str = "") -> str:
    """Return HTML for a colored status dot with an optional label."""
    color = _DOT_COLORS.get(state, "#6B7280")
    label_html = f"<span>{escape(label)}</span>" if label else ""
    return (
        f'<span class="nr-dot-wrap">'
        f'<span class="nr-dot" style="background-color:{color};"></span>'
        f"{label_html}</span>"
    )


def confidence_meter(confidence: float, threshold: float = 0.72) -> None:
    """Render a green progress bar meter for confidence vs threshold."""
    pct = max(0.0, min(1.0, float(confidence))) * 100.0
    thresh_pct = max(0.0, min(1.0, float(threshold))) * 100.0
    st.markdown(
        f"""
        <div style="margin-top:0.5rem;">
            <div style="display:flex;justify-content:space-between;font-size:0.84rem;font-weight:600;color:#111827;">
                <span>Confidence</span>
                <span style="color:#581C87;">{pct:.0f}% <span style="color:#6B7280;font-weight:500;">(threshold {thresh_pct:.0f}%)</span></span>
            </div>
            <div class="nr-meter-track">
                <div class="nr-meter-fill" style="width:{pct:.1f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

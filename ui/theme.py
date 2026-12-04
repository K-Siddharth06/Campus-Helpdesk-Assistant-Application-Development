"""Yellow-and-black CAMPUSOS theme CSS and UI badge helpers."""

from __future__ import annotations

import streamlit as st


CAMPUSOS_CSS = """
<style>
  :root {
    --campus-yellow: #FFD600;
    --campus-yellow-dim: #EAB308;
    --campus-black: #0A0A0A;
    --campus-panel: #141414;
    --campus-border: #2B2B2B;
    --campus-text: #F5F5F5;
  }

  .stApp {
    background-color: #0A0A0A;
    color: #F5F5F5;
  }

  section[data-testid="stSidebar"] {
    background-color: #101010;
    border-right: 2px solid #FFD600;
  }

  .campus-header {
    background: linear-gradient(90deg, #141414 0%, #1C1907 100%);
    border: 1px solid #FFD600;
    border-left: 6px solid #FFD600;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 16px;
  }
  .campus-header h1 {
    margin: 0;
    color: #FFD600 !important;
    font-size: 1.55rem;
    letter-spacing: 0.04em;
  }
  .campus-header p {
    margin: 4px 0 0 0;
    color: #D4D4D8;
    font-size: 0.9rem;
  }

  .campus-kpi {
    background-color: #141414;
    border: 1px solid #2B2B2B;
    border-top: 3px solid #FFD600;
    border-radius: 8px;
    padding: 14px;
  }
  .campus-kpi-label {
    color: #A1A1AA;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .campus-kpi-value {
    color: #FFD600;
    font-size: 1.65rem;
    font-weight: 800;
    margin-top: 4px;
  }

  .badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-right: 6px;
  }
  .badge-supported { background: #064E3B; color: #6EE7B7; border: 1px solid #10B981; }
  .badge-partial   { background: #422006; color: #FDE047; border: 1px solid #EAB308; }
  .badge-unsupported { background: #450A0A; color: #FCA5A5; border: 1px solid #EF4444; }
  .badge-yellow { background: #FFD600; color: #0A0A0A; }
  .badge-dark   { background: #1F2937; color: #F9FAFB; border: 1px solid #374151; }

  div.stButton > button[kind="primary"] {
    background-color: #FFD600 !important;
    color: #0A0A0A !important;
    font-weight: 700 !important;
    border: none !important;
  }
  div.stButton > button[kind="primary"]:hover {
    background-color: #FACC15 !important;
    color: #000000 !important;
  }
</style>
"""


def inject_campusos_theme() -> None:
    st.markdown(CAMPUSOS_CSS, unsafe_allow_html=True)


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="campus-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_kpi(col, label: str, value: str | int) -> None:
    col.markdown(
        f'<div class="campus-kpi"><div class="campus-kpi-label">{label}</div>'
        f'<div class="campus-kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def claim_badge(status: str) -> str:
    s = status.upper()
    if s == "SUPPORTED":
        return '<span class="badge badge-supported">SUPPORTED</span>'
    if s == "PARTIAL":
        return '<span class="badge badge-partial">PARTIAL</span>'
    return '<span class="badge badge-unsupported">UNSUPPORTED</span>'

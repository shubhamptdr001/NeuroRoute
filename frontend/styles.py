"""Centralized CSS styling for the NeuroRoute light-green tile UI."""

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ---- Global Typography & Pure White Surface ---- */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #111827;
}

/* Streamlit internal app/sidebar container selectors */
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
[data-testid="stSidebar"],
[data-testid="stSidebarContent"] {
    background-color: #FFFFFF !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #E5E7EB;
}

.block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3rem !important;
    max-width: 1320px;
}

/* ---- Hero Header ---- */
.nr-hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #111827;
    margin: 0 0 0.25rem 0;
    line-height: 1.15;
}

.nr-hero-subtitle {
    font-size: 1rem;
    font-weight: 400;
    color: #4B5563;
    margin: 0 0 1.25rem 0;
}

/* ---- Tile / Card Layout ---- */
/* Targets st.container(border=True) wrapper via Streamlit's data-testid */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 16px !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05) !important;
    padding: 20px 22px !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease !important;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(17, 24, 39, 0.08) !important;
    border-color: #D1FAE5 !important;
}

/* Sidebar tiles slightly tighter */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    padding: 14px 16px !important;
    margin-bottom: 0.75rem !important;
}

.nr-tile-heading {
    font-size: 1.15rem;
    font-weight: 700;
    color: #111827;
    margin: 0 0 0.75rem 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

.nr-sidebar-heading {
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #14532D;
    margin: 0 0 0.5rem 0;
}

/* ---- Stat & Metric Tiles ---- */
.nr-stat-tile {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
    padding: 14px 18px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    height: 100%;
}

.nr-stat-tile:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(17, 24, 39, 0.07);
}

.nr-stat-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #6B7280;
    margin-bottom: 0.3rem;
}

.nr-stat-value {
    font-size: 1.2rem;
    font-weight: 700;
    color: #111827;
    line-height: 1.25;
    word-break: break-word;
}

.nr-stat-delta {
    display: inline-block;
    margin-top: 0.35rem;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
}

.nr-delta-pos {
    background-color: #ECFDF3;
    color: #14532D;
}

.nr-delta-neg {
    background-color: #FEF2F2;
    color: #991B1B;
}

.nr-delta-neutral {
    background-color: #F3F4F6;
    color: #4B5563;
}

/* ---- Pill-Style Tabs ---- */
/* Targets Streamlit's st.tabs tablist & tab buttons */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.5rem;
    background-color: #F6FBF8;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 6px;
    margin-bottom: 1.25rem;
    flex-wrap: wrap;
}

[data-testid="stTabs"] [role="tab"] {
    border-radius: 10px !important;
    padding: 0.45rem 1rem !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    color: #4B5563 !important;
    background-color: transparent !important;
    border: none !important;
    transition: all 0.2s ease !important;
}

[data-testid="stTabs"] [role="tab"]:hover {
    color: #14532D !important;
    background-color: #ECFDF3 !important;
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background-color: #A7E3B5 !important;
    color: #14532D !important;
    box-shadow: 0 1px 4px rgba(20, 83, 45, 0.12) !important;
}

/* Hide default Streamlit red/colored tab underline bar */
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* ---- Light-Green Buttons ---- */
/* Primary buttons */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"] {
    background-color: #A7E3B5 !important;
    color: #14532D !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.15rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 6px rgba(34, 165, 90, 0.14) !important;
}

.stButton > button[kind="primary"]:hover:not(:disabled),
.stButton > button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
.stDownloadButton > button[kind="primary"]:hover:not(:disabled) {
    background-color: #86D99B !important;
    color: #14532D !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(34, 165, 90, 0.22) !important;
}

/* Secondary / outline buttons & download buttons */
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stDownloadButton > button {
    background-color: #FFFFFF !important;
    color: #14532D !important;
    border: 1px solid #A7E3B5 !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}

.stButton > button[kind="secondary"]:hover:not(:disabled),
.stButton > button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
.stDownloadButton > button:hover:not(:disabled) {
    background-color: #ECFDF3 !important;
    border-color: #22A55A !important;
    transform: translateY(-1px);
    box-shadow: 0 3px 10px rgba(34, 165, 90, 0.12) !important;
}

.stButton > button:disabled,
.stDownloadButton > button:disabled {
    background-color: #E5F5EA !important;
    color: #6B7280 !important;
    border-color: #D1FAE5 !important;
    box-shadow: none !important;
    transform: none !important;
}

/* ---- File Uploader Dashed Drop Zone ---- */
[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #A7E3B5 !important;
    border-radius: 12px !important;
    background-color: #F9FEFB !important;
    transition: border-color 0.2s ease, background-color 0.2s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #22A55A !important;
    background-color: #ECFDF3 !important;
}

/* ---- Badges, Status Dots & Confidence Meter ---- */
.nr-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.nr-dot-wrap {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-weight: 600;
    font-size: 0.9rem;
    color: #111827;
}

.nr-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

.nr-meter-track {
    width: 100%;
    height: 10px;
    background-color: #ECFDF3;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid #D1FAE5;
    margin: 6px 0 4px 0;
}

.nr-meter-fill {
    height: 100%;
    background: linear-gradient(90deg, #86D99B 0%, #22A55A 100%);
    border-radius: 999px;
    transition: width 0.3s ease;
}

/* ---- Responsive Stacking on Narrow Screens ---- */
@media (max-width: 768px) {
    .nr-hero-title {
        font-size: 1.7rem;
    }
    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.75rem !important;
    }
    [data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
    }
}
</style>
"""


def inject_styles() -> None:
    """Inject the global NeuroRoute CSS once into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

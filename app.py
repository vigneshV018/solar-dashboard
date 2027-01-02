"""Streamlit dashboard for Solar PV Anomaly Detection and Fault Localization."""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pipeline import (
    DEFAULT_GENERATION_PATH,
    DEFAULT_WEATHER_PATH,
    PipelineResult,
    run_method_comparison,
    run_pipeline,
)
from string_demo import (
    StringDemoResult,
    analyze_string_data,
    generate_sample_string_data,
    sample_string_csv_bytes,
)
from string_fault import (
    DEFAULT_TEST_PATH,
    DEFAULT_TRAIN_PATH,
    STRINGS as MODEL_STRINGS,
    StringFaultResult,
    run_string_fault_detection,
)

HERO_IMAGE_PATH = "background.jpg"

# Design palette — strictly Vanilla Custard, Misty Sage, Bloodstone, white, near-black & tints
VANILLA = "#FFF9EB"
CARD_BG = "#FFFDF7"
WHITE = "#FFFFFF"
SAGE = "#9FB2AC"
SAGE_DEEP = "#5E736D"
SAGE_PALE = "#E7EDE9"
SAGE_PALE_ALT = "#EEF2F0"
SAGE_BORDER = "rgba(159, 178, 172, 0.55)"
SAGE_GRID = "rgba(159, 178, 172, 0.35)"
BLOODSTONE = "#5D0D18"
BLOODSTONE_DARK = "#460912"
BLOODSTONE_TINT = "#F5ECEE"
BLOODSTONE_BORDER = "rgba(93, 13, 24, 0.25)"
TEXT_DARK = "#2B1A1C"
TEXT_MUTED = "#4E3538"
TEXT_ON_BLOODSTONE_SUB = "#F2E6D5"

PROJECT_TITLE = (
    "Isolation Forest Based Anomaly Detection and Fault Localization for Solar PV System"
)

st.set_page_config(
    page_title="Solar PV Anomaly Detection",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;1,500&display=swap');

        :root {{
            --vanilla: {VANILLA};
            --card-bg: {CARD_BG};
            --white: {WHITE};
            --sage: {SAGE};
            --sage-deep: {SAGE_DEEP};
            --sage-pale: {SAGE_PALE};
            --sage-border: {SAGE_BORDER};
            --bloodstone: {BLOODSTONE};
            --bloodstone-dark: {BLOODSTONE_DARK};
            --bloodstone-tint: {BLOODSTONE_TINT};
            --bloodstone-border: {BLOODSTONE_BORDER};
            --text-dark: {TEXT_DARK};
            --text-muted: {TEXT_MUTED};
            --shadow-soft: 0 6px 24px rgba(43, 26, 28, 0.06);
            --shadow-hover: 0 12px 30px rgba(93, 13, 24, 0.11);
        }}

        /* Subtle motion keyframes */
        @keyframes fadeSlideUp {{
            from {{
                opacity: 0;
                transform: translateY(14px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        @keyframes waveDrift {{
            0% {{
                transform: translateX(0);
            }}
            100% {{
                transform: translateX(-50%);
            }}
        }}

        @keyframes waveDriftSlow {{
            0% {{
                transform: translateX(-50%);
            }}
            100% {{
                transform: translateX(0);
            }}
        }}

        html, body, [class*="css"], .stApp {{
            font-family: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
            color: {TEXT_DARK};
        }}

        .stApp {{
            background-color: {VANILLA};
        }}

        /* Light top chrome */
        header[data-testid="stHeader"] {{
            background-color: rgba(255, 249, 235, 0.88);
            backdrop-filter: blur(6px);
        }}

        /* Sidebar: pale sage */
        section[data-testid="stSidebar"] {{
            background-color: {SAGE_PALE};
            border-right: 1px solid rgba(159, 178, 172, 0.65);
        }}
        section[data-testid="stSidebar"] > div {{
            background-color: {SAGE_PALE};
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div {{
            color: {TEXT_DARK};
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: rgba(159, 178, 172, 0.7);
            margin: 1rem 0;
        }}

        .sidebar-brand {{
            padding: 0.25rem 0 0.85rem 0;
            border-bottom: 1px solid rgba(159, 178, 172, 0.7);
            margin-bottom: 1rem;
        }}
        .sidebar-brand-title {{
            font-family: "Playfair Display", Georgia, serif;
            font-size: 1.25rem;
            font-weight: 700;
            color: {BLOODSTONE};
            letter-spacing: -0.01em;
            line-height: 1.25;
        }}
        .sidebar-brand-sub {{
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            margin-top: 0.2rem;
            font-weight: 500;
        }}
        .sidebar-section-label {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {BLOODSTONE};
            margin: 0.25rem 0 0.45rem 0;
        }}
        .sidebar-settings-card {{
            margin-top: 0.85rem;
            padding: 0.85rem 0.95rem;
            background: {CARD_BG};
            border: 1px solid {SAGE_BORDER};
            border-radius: 14px;
            box-shadow: 0 3px 12px rgba(43, 26, 28, 0.04);
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            line-height: 1.65;
        }}
        .sidebar-settings-card b {{
            color: {BLOODSTONE};
            font-family: "Playfair Display", Georgia, serif;
            font-size: 0.88rem;
        }}

        /* Rounded pill navigation buttons */
        section[data-testid="stSidebar"] div[data-testid="stRadio"] > label {{
            font-size: 0.76rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {BLOODSTONE} !important;
            margin-bottom: 0.5rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            background-color: {CARD_BG};
            border: 1px solid rgba(159, 178, 172, 0.85);
            border-radius: 999px;
            padding: 0.58rem 1.1rem;
            margin: 0 !important;
            width: 100%;
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(43, 26, 28, 0.04);
            transition: background-color 0.22s ease, border-color 0.22s ease,
                        transform 0.22s ease, box-shadow 0.22s ease, color 0.22s ease;
        }}
        /* Hide default radio circle cleanly */
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child,
        section[data-testid="stSidebar"] div[role="radiogroup"] label input[type="radio"] {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: {TEXT_DARK} !important;
            margin: 0 !important;
            line-height: 1.25 !important;
            transition: color 0.22s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: {BLOODSTONE_TINT};
            border-color: {BLOODSTONE};
            transform: translateX(2px);
            box-shadow: 0 4px 12px rgba(93, 13, 24, 0.09);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked),
        section[data-testid="stSidebar"] div[role="radiogroup"] label[aria-checked="true"] {{
            background-color: {BLOODSTONE} !important;
            border-color: {BLOODSTONE} !important;
            box-shadow: 0 6px 16px rgba(93, 13, 24, 0.22);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p,
        section[data-testid="stSidebar"] div[role="radiogroup"] label[aria-checked="true"] p {{
            color: {VANILLA} !important;
            font-weight: 600 !important;
        }}

        /* Main container spacing */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
            max-width: 1380px;
        }}

        /* Typography helpers */
        h1, h2, h3, .section-title, .hero-title {{
            font-family: "Playfair Display", Georgia, serif;
        }}

        /* Bloodstone Hero Banner with drifting sage wave */
        .app-header {{
            position: relative;
            overflow: hidden;
            background-color: {BLOODSTONE};
            border-radius: 18px;
            padding: 1.85rem 2.2rem 3.25rem 2.2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(93, 13, 24, 0.18);
            animation: fadeSlideUp 0.5s ease both;
        }}
        .app-header-inner {{
            position: relative;
            z-index: 2;
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 1.25rem;
            flex-wrap: wrap;
        }}
        .app-header-kicker {{
            font-family: "Inter", system-ui, sans-serif;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {TEXT_ON_BLOODSTONE_SUB};
            margin-bottom: 0.45rem;
            opacity: 0.9;
        }}
        .app-header h1 {{
            font-family: "Playfair Display", Georgia, serif;
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0;
            color: {VANILLA};
            line-height: 1.28;
            max-width: 820px;
            letter-spacing: -0.01em;
        }}
        .app-header-sub {{
            font-family: "Inter", system-ui, sans-serif;
            font-size: 0.88rem;
            color: {TEXT_ON_BLOODSTONE_SUB};
            margin-top: 0.5rem;
            line-height: 1.45;
        }}
        .source-pill {{
            background-color: {VANILLA};
            color: {BLOODSTONE};
            border: 1px solid rgba(255, 249, 235, 0.65);
            border-radius: 999px;
            padding: 0.36rem 0.95rem;
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
            box-shadow: 0 3px 10px rgba(43, 26, 28, 0.14);
        }}
        .header-wave-wrap {{
            position: absolute;
            left: 0;
            right: 0;
            bottom: -1px;
            height: 46px;
            overflow: hidden;
            z-index: 1;
            pointer-events: none;
        }}
        .header-wave-track {{
            display: flex;
            width: 200%;
            height: 100%;
            position: absolute;
            bottom: 0;
            left: 0;
        }}
        .header-wave-track.front {{
            animation: waveDrift 18s linear infinite;
            opacity: 0.30;
        }}
        .header-wave-track.back {{
            animation: waveDriftSlow 26s linear infinite;
            opacity: 0.18;
        }}
        .header-wave-track svg {{
            width: 50%;
            height: 100%;
            flex-shrink: 0;
            display: block;
        }}

        /* KPI grid & staggered cards */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1.15rem;
            margin-bottom: 1.35rem;
        }}
        .kpi-grid-5 {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.95rem;
            margin-bottom: 1.35rem;
        }}
        @media (max-width: 1080px) {{
            .kpi-grid-5 {{
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 980px) {{
            .kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
            .kpi-grid-5 {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .kpi-card {{
            background-color: {CARD_BG};
            border: 1px solid {SAGE_BORDER};
            border-top: 3px solid {SAGE};
            border-radius: 18px;
            padding: 1.2rem 1.35rem;
            box-shadow: var(--shadow-soft);
            transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease;
            animation: fadeSlideUp 0.55s ease both;
        }}
        .kpi-card.accent-bloodstone {{
            border-top-color: {BLOODSTONE};
        }}
        .kpi-card:nth-child(1) {{ animation-delay: 0.05s; }}
        .kpi-card:nth-child(2) {{ animation-delay: 0.11s; }}
        .kpi-card:nth-child(3) {{ animation-delay: 0.17s; }}
        .kpi-card:nth-child(4) {{ animation-delay: 0.23s; }}
        .kpi-card:hover {{
            transform: translateY(-3px);
            box-shadow: var(--shadow-hover);
            border-color: rgba(93, 13, 24, 0.35);
        }}
        .kpi-label {{
            font-family: "Inter", system-ui, sans-serif;
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {TEXT_MUTED};
            margin-bottom: 0.45rem;
        }}
        .kpi-value {{
            font-family: "Playfair Display", Georgia, serif;
            font-size: clamp(1.65rem, 2.05vw, 2.15rem);
            font-weight: 700;
            color: {TEXT_DARK};
            line-height: 1.1;
            white-space: nowrap;
        }}
        .kpi-value.bloodstone {{
            color: {BLOODSTONE};
        }}
        .kpi-sub {{
            font-size: 0.81rem;
            color: {TEXT_MUTED};
            margin-top: 0.45rem;
            line-height: 1.4;
        }}
        .kpi-sub b {{
            color: {BLOODSTONE};
            font-weight: 600;
        }}

        /* Section cards */
        .section-card {{
            background-color: {CARD_BG};
            border: 1px solid {SAGE_BORDER};
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.15rem;
            box-shadow: var(--shadow-soft);
            transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease;
            animation: fadeSlideUp 0.55s ease 0.18s both;
        }}
        .section-card:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-hover);
            border-color: rgba(93, 13, 24, 0.28);
        }}
        .section-card.delay-1 {{ animation-delay: 0.06s; }}
        .section-card.delay-2 {{ animation-delay: 0.14s; }}
        .section-card.delay-3 {{ animation-delay: 0.22s; }}
        .section-card.delay-4 {{ animation-delay: 0.28s; }}

        .section-title {{
            font-family: "Playfair Display", Georgia, serif;
            font-size: 1.2rem;
            font-weight: 700;
            color: {BLOODSTONE};
            margin: 0 0 0.4rem 0;
            line-height: 1.3;
        }}
        .section-desc {{
            font-size: 0.88rem;
            color: {TEXT_MUTED};
            margin: 0 0 0.9rem 0;
            line-height: 1.55;
        }}

        /* Banners */
        .note-banner {{
            background-color: {BLOODSTONE_TINT};
            border: 1px solid {BLOODSTONE_BORDER};
            border-left: 4px solid {BLOODSTONE};
            border-radius: 18px;
            padding: 0.95rem 1.25rem;
            font-size: 0.89rem;
            color: {TEXT_DARK};
            line-height: 1.5;
            margin-bottom: 1.25rem;
            box-shadow: 0 3px 12px rgba(93, 13, 24, 0.05);
            animation: fadeSlideUp 0.5s ease 0.05s both;
        }}
        .note-banner b {{
            color: {BLOODSTONE};
        }}
        .ok-banner {{
            background-color: {SAGE_PALE};
            border: 1px solid rgba(159, 178, 172, 0.85);
            border-left: 4px solid {SAGE_DEEP};
            border-radius: 18px;
            padding: 0.95rem 1.25rem;
            font-size: 0.9rem;
            color: {TEXT_DARK};
            box-shadow: 0 3px 12px rgba(43, 26, 28, 0.05);
            animation: fadeSlideUp 0.5s ease both;
        }}

        /* Mini stat cards on Inverter Explorer */
        .mini-stat {{
            background-color: {CARD_BG};
            border: 1px solid {SAGE_BORDER};
            border-top: 3px solid {SAGE};
            border-radius: 18px;
            padding: 0.95rem 1.05rem;
            text-align: center;
            box-shadow: var(--shadow-soft);
            transition: transform 0.24s ease, box-shadow 0.24s ease;
            animation: fadeSlideUp 0.5s ease 0.08s both;
            margin-bottom: 0.35rem;
        }}
        .mini-stat.accent-bloodstone {{
            border-top-color: {BLOODSTONE};
        }}
        .mini-stat:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-hover);
        }}
        .mini-stat-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_MUTED};
        }}
        .mini-stat-value {{
            font-family: "Playfair Display", Georgia, serif;
            font-size: 1.65rem;
            font-weight: 700;
            color: {TEXT_DARK};
            margin-top: 0.2rem;
            line-height: 1.15;
        }}
        .mini-stat-value.bloodstone {{
            color: {BLOODSTONE};
        }}

        /* Wrap Plotly charts as soft white-cream rounded cards */
        div[data-testid="stPlotlyChart"] {{
            background-color: {CARD_BG};
            border: 1px solid {SAGE_BORDER};
            border-radius: 18px;
            padding: 0.65rem 0.75rem 0.35rem 0.75rem;
            box-shadow: var(--shadow-soft);
            margin-bottom: 1.15rem;
            transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease;
            animation: fadeSlideUp 0.55s ease 0.16s both;
        }}
        div[data-testid="stPlotlyChart"]:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-hover);
            border-color: rgba(93, 13, 24, 0.28);
        }}

        /* Dataframe card styling */
        div[data-testid="stDataFrame"] {{
            background-color: {CARD_BG};
            border: 1px solid {SAGE_BORDER};
            border-radius: 18px;
            padding: 0.5rem;
            box-shadow: var(--shadow-soft);
            overflow: hidden;
            animation: fadeSlideUp 0.55s ease 0.2s both;
        }}

        /* Flow diagram on About page */
        .flow-wrap {{
            display: flex;
            align-items: stretch;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: nowrap;
            margin: 0.75rem 0 0.25rem 0;
        }}
        @media (max-width: 1080px) {{
            .flow-wrap {{
                flex-wrap: wrap;
            }}
        }}
        .flow-step {{
            flex: 1 1 0;
            min-width: 118px;
            background-color: {VANILLA};
            border: 1px solid rgba(159, 178, 172, 0.8);
            border-top: 3px solid {BLOODSTONE};
            border-radius: 16px;
            padding: 0.9rem 0.65rem;
            text-align: center;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }}
        .flow-step:hover {{
            transform: translateY(-3px);
            box-shadow: var(--shadow-hover);
            border-color: {BLOODSTONE};
        }}
        .flow-step-num {{
            font-size: 0.68rem;
            font-weight: 700;
            color: {BLOODSTONE};
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.3rem;
        }}
        .flow-step-title {{
            font-family: "Playfair Display", Georgia, serif;
            font-size: 0.98rem;
            font-weight: 700;
            color: {TEXT_DARK};
            margin-bottom: 0.35rem;
            line-height: 1.25;
        }}
        .flow-step-sub {{
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            line-height: 1.4;
        }}
        .flow-arrow {{
            display: flex;
            align-items: center;
            justify-content: center;
            color: {BLOODSTONE};
            font-size: 1.2rem;
            font-weight: 700;
            padding: 0 0.05rem;
            flex-shrink: 0;
        }}

        /* Selectboxes & inputs */
        div[data-baseweb="select"] > div {{
            background-color: {CARD_BG} !important;
            border-color: rgba(159, 178, 172, 0.9) !important;
            border-radius: 12px !important;
            color: {TEXT_DARK} !important;
            box-shadow: 0 2px 8px rgba(43, 26, 28, 0.04);
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        div[data-baseweb="select"] > div:hover {{
            border-color: {BLOODSTONE} !important;
        }}
        div[data-testid="stSelectbox"] label {{
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {BLOODSTONE} !important;
        }}

        /* File uploader */
        div[data-testid="stFileUploader"] section {{
            background-color: {CARD_BG};
            border: 1.5px dashed rgba(93, 13, 24, 0.32);
            border-radius: 14px;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }}
        div[data-testid="stFileUploader"] section:hover {{
            border-color: {BLOODSTONE};
            background-color: {BLOODSTONE_TINT};
        }}
        div[data-testid="stFileUploader"] label {{
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: {TEXT_DARK} !important;
        }}
        div[data-testid="stFileUploader"] small {{
            color: {TEXT_MUTED} !important;
        }}
        /* Keep Streamlit alerts (info/error) strictly inside the theme palette */
        div[data-testid="stAlert"] {{
            border-radius: 14px !important;
            background-color: {BLOODSTONE_TINT} !important;
            border: 1px solid {BLOODSTONE_BORDER} !important;
            border-left: 4px solid {BLOODSTONE} !important;
            color: {TEXT_DARK} !important;
        }}
        div[data-testid="stAlert"] * {{
            color: {TEXT_DARK} !important;
        }}
        div[data-testid="stFileUploader"] button {{
            background-color: {SAGE_PALE} !important;
            color: {BLOODSTONE} !important;
            border: 1px solid {SAGE_BORDER} !important;
            border-radius: 999px !important;
            font-weight: 600 !important;
            transition: background-color 0.2s ease, color 0.2s ease, border-color 0.2s ease !important;
        }}
        div[data-testid="stFileUploader"] button:hover {{
            background-color: {BLOODSTONE} !important;
            color: {VANILLA} !important;
            border-color: {BLOODSTONE} !important;
        }}

        /* Download & standard buttons */
        .stDownloadButton > button,
        .stButton > button {{
            background-color: {BLOODSTONE} !important;
            color: {VANILLA} !important;
            border: 1px solid {BLOODSTONE} !important;
            font-weight: 600 !important;
            border-radius: 999px !important;
            padding: 0.55rem 1.35rem !important;
            box-shadow: 0 4px 14px rgba(93, 13, 24, 0.16);
            transition: background-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease !important;
        }}
        .stDownloadButton > button:hover,
        .stButton > button:hover {{
            background-color: {BLOODSTONE_DARK} !important;
            color: {VANILLA} !important;
            border-color: {BLOODSTONE_DARK} !important;
            transform: translateY(-2px);
            box-shadow: 0 7px 20px rgba(93, 13, 24, 0.24);
        }}

        /* Inline code badges */
        code {{
            background-color: {BLOODSTONE_TINT};
            color: {BLOODSTONE};
            border: 1px solid rgba(93, 13, 24, 0.14);
            border-radius: 6px;
            padding: 0.08rem 0.36rem;
            font-size: 0.84em;
        }}

        .limit-list {{
            margin: 0.35rem 0 0 1.15rem;
            padding: 0;
            color: {TEXT_DARK};
            font-size: 0.9rem;
            line-height: 1.7;
        }}
        .limit-list b {{
            color: {BLOODSTONE};
        }}
        .meta-line {{
            font-size: 0.9rem;
            color: {TEXT_DARK};
            line-height: 1.65;
            margin: 0;
        }}
        .meta-line b {{
            color: {BLOODSTONE};
        }}
        .muted {{
            color: {TEXT_MUTED};
        }}

        /* Make equal-height About cards align cleanly */
        .about-card {{
            height: 100%;
            min-height: 225px;
        }}

        /* Hero image (Overview page only) with CSS scroll-driven fade */
        @keyframes heroScrollFade {{
            from {{
                opacity: 1;
                transform: translateY(0);
            }}
            to {{
                opacity: 0;
                transform: translateY(-28px);
            }}
        }}
        .hero-image-wrap {{
            position: relative;
            width: 100%;
            height: 60vh;
            max-height: 480px;
            border-radius: 18px;
            overflow: hidden;
            margin-bottom: 1.15rem;
            box-shadow: var(--shadow-soft);
            pointer-events: none;
            background-color: {SAGE_PALE};
        }}
        .hero-image-wrap img {{
            width: 100%;
            height: 100%;
            object-fit: cover;
            object-position: center 45%;
            display: block;
            pointer-events: none;
        }}
        .hero-image-fade {{
            position: absolute;
            left: 0;
            right: 0;
            bottom: 0;
            height: 42%;
            background: linear-gradient(
                to bottom,
                rgba(255, 249, 235, 0) 0%,
                rgba(255, 249, 235, 0.72) 68%,
                {VANILLA} 100%
            );
            pointer-events: none;
        }}
        @supports (animation-timeline: view()) {{
            .hero-image-wrap {{
                animation: heroScrollFade linear both;
                animation-timeline: view();
                animation-range: exit 0% exit 100%;
            }}
        }}

        /* Phone responsive layout (under 640px) */
        @media (max-width: 640px) {{
            html, body, .stApp {{
                overflow-x: clip !important;
                max-width: 100vw !important;
            }}
            .block-container {{
                padding-top: 0.9rem !important;
                padding-bottom: 1.75rem !important;
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
                max-width: 100vw !important;
                overflow-x: clip !important;
            }}
            .hero-image-wrap {{
                height: 220px !important;
                max-height: 220px !important;
                border-radius: 14px !important;
                margin-bottom: 0.85rem !important;
            }}
            .app-header {{
                padding: 1.25rem 1.15rem 2.7rem 1.15rem !important;
                border-radius: 16px !important;
                margin-bottom: 1.05rem !important;
            }}
            .app-header h1 {{
                font-size: 1.22rem !important;
                line-height: 1.3 !important;
            }}
            .app-header-sub {{
                font-size: 0.79rem !important;
            }}
            .source-pill {{
                font-size: 0.72rem !important;
                padding: 0.28rem 0.72rem !important;
            }}
            .kpi-grid,
            .kpi-grid-5 {{
                grid-template-columns: 1fr !important;
                gap: 0.8rem !important;
                margin-bottom: 1rem !important;
            }}
            .kpi-card {{
                padding: 1rem 1.1rem !important;
                border-radius: 16px !important;
            }}
            .kpi-value {{
                font-size: 1.75rem !important;
            }}
            .mini-stat {{
                margin-bottom: 0.5rem !important;
                padding: 0.8rem 0.95rem !important;
            }}
            .section-card {{
                padding: 1rem 1.05rem !important;
                border-radius: 16px !important;
            }}
            .section-title {{
                font-size: 1.08rem !important;
            }}
            .flow-wrap {{
                flex-direction: column !important;
                gap: 0.4rem !important;
            }}
            .flow-step {{
                min-width: 0 !important;
                width: 100% !important;
            }}
            .flow-arrow {{
                transform: rotate(90deg);
                font-size: 1rem !important;
                line-height: 1 !important;
                padding: 0 !important;
            }}
            div[data-testid="stPlotlyChart"] {{
                padding: 0.4rem 0.25rem 0.2rem 0.25rem !important;
                border-radius: 16px !important;
                overflow-x: hidden !important;
            }}
            div[data-testid="stDataFrame"] {{
                border-radius: 16px !important;
                max-width: 100% !important;
            }}
        }}

        /* Respect user motion preferences */
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation: none !important;
                transition: none !important;
            }}
            .hero-image-wrap {{
                opacity: 1 !important;
                transform: none !important;
            }}
            .kpi-card:hover,
            .section-card:hover,
            .mini-stat:hover,
            .flow-step:hover,
            div[data-testid="stPlotlyChart"]:hover,
            .stDownloadButton > button:hover,
            .stButton > button:hover,
            section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
                transform: none !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def plotly_base_layout(height: int = 440) -> dict:
    return dict(
        height=height,
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(
            family="Inter, system-ui, Segoe UI, sans-serif",
            color=TEXT_DARK,
            size=12,
        ),
        margin=dict(l=20, r=24, t=54, b=42),
        hoverlabel=dict(
            bgcolor=CARD_BG,
            bordercolor=BLOODSTONE,
            font=dict(color=TEXT_DARK, size=12, family="Inter, system-ui, sans-serif"),
        ),
    )


@st.cache_data(show_spinner="Running anomaly detection pipeline...")
def load_default_pipeline() -> PipelineResult:
    return run_pipeline(
        gen_source=DEFAULT_GENERATION_PATH,
        wea_source=DEFAULT_WEATHER_PATH,
        gen_name=DEFAULT_GENERATION_PATH,
        wea_name=DEFAULT_WEATHER_PATH,
    )


@st.cache_data(show_spinner="Running simulated fault comparison...")
def load_comparison(
    _result_key: tuple[str, str, int, int, float],
    _df: pd.DataFrame,
    _model,
):
    return run_method_comparison(_df, _model)


@st.cache_data(show_spinner=False)
def load_hero_image_uri(image_path: str = HERO_IMAGE_PATH) -> str | None:
    """Read relative hero image as base64 data URI; return None cleanly if missing."""
    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except OSError:
        return None


@st.cache_data(show_spinner="Running string-level anomaly detection...")
def load_sample_string_result() -> StringDemoResult:
    return analyze_string_data(
        generate_sample_string_data(),
        source_name="Simulated Sample (INV-01)",
    )


@st.cache_resource(show_spinner=False)
def load_string_fault_result() -> StringFaultResult:
    return run_string_fault_detection(
        train_source=DEFAULT_TRAIN_PATH,
        test_source=DEFAULT_TEST_PATH,
        train_name=DEFAULT_TRAIN_PATH,
        test_name=DEFAULT_TEST_PATH,
    )


@st.cache_resource(show_spinner=False)
def load_string_fault_uploaded(
    cache_hash: str,
    _train_bytes: bytes | None,
    _test_bytes: bytes | None,
    train_name: str,
    test_name: str,
) -> StringFaultResult:
    _ = cache_hash
    train_src: str | io.BytesIO = (
        io.BytesIO(_train_bytes) if _train_bytes is not None else DEFAULT_TRAIN_PATH
    )
    test_src: str | io.BytesIO = (
        io.BytesIO(_test_bytes) if _test_bytes is not None else DEFAULT_TEST_PATH
    )
    return run_string_fault_detection(
        train_source=train_src,
        test_source=test_src,
        train_name=train_name,
        test_name=test_name,
    )


def render_hero_image() -> None:
    data_uri = load_hero_image_uri(HERO_IMAGE_PATH)
    if data_uri is None:
        return
    st.markdown(
        f"""
        <div class="hero-image-wrap" aria-hidden="true">
            <img src="{data_uri}" alt="Solar PV array at sunrise" />
            <div class="hero-image-fade"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header(result: PipelineResult | None, pill_override: str | None = None) -> None:
    if pill_override is not None:
        pill = pill_override
    elif result is None:
        pill = "Awaiting valid CSV data"
    else:
        using_default = (
            result.source_info["generation"] == DEFAULT_GENERATION_PATH
            and result.source_info["weather"] == DEFAULT_WEATHER_PATH
        )
        pill = "Default: Plant 1 Data" if using_default else "Custom Uploaded Data"

    wave_svg_front = (
        '<svg viewBox="0 0 1200 60" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M0,32 C150,58 300,6 450,32 C600,58 750,6 900,32 C1050,58 1125,18 1200,32 L1200,60 L0,60 Z" '
        f'fill="{SAGE}"/>'
        "</svg>"
    )
    wave_svg_back = (
        '<svg viewBox="0 0 1200 60" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M0,24 C200,2 400,54 600,24 C800,2 1000,54 1200,24 L1200,60 L0,60 Z" '
        f'fill="{SAGE}"/>'
        "</svg>"
    )

    st.markdown(
        f"""
        <div class="app-header">
            <div class="app-header-inner">
                <div>
                    <div class="app-header-kicker">Solar PV Energy Monitoring Dashboard</div>
                    <h1>{PROJECT_TITLE}</h1>
                    <div class="app-header-sub">
                        Daytime energy monitoring &middot; Weather-aware residual + peer comparison &middot; Isolation Forest
                    </div>
                </div>
                <div class="source-pill">{pill}</div>
            </div>
            <div class="header-wave-wrap" aria-hidden="true">
                <div class="header-wave-track back">{wave_svg_back}{wave_svg_back}</div>
                <div class="header-wave-track front">{wave_svg_front}{wave_svg_front}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_string_fault_detection(preloaded_default: StringFaultResult | None = None) -> None:
    col_up1, col_up2 = st.columns(2)
    with col_up1:
        train_upload = st.file_uploader(
            "Normal (training) data",
            type=["csv"],
            key="sfd_train_upload",
            help=(
                "Optional. Leave empty to use train.csv from the folder. "
                "Required columns: timestamp, S1_A–S4_A, S1_V–S4_V, SolRad, T_o. "
                "If anomaly_class is present, only rows with anomaly_class == 0 are used."
            ),
        )
    with col_up2:
        test_upload = st.file_uploader(
            "Test data",
            type=["csv"],
            key="sfd_test_upload",
            help=(
                "Optional. Leave empty to use test.csv from the folder. "
                "Required columns: timestamp, S1_A–S4_A, S1_V–S4_V, SolRad, T_o. "
                "anomaly_class is optional (evaluation metrics are hidden if missing)."
            ),
        )

    using_default_train = train_upload is None
    using_default_test = test_upload is None
    train_name = DEFAULT_TRAIN_PATH if using_default_train else train_upload.name
    test_name = DEFAULT_TEST_PATH if using_default_test else test_upload.name

    loading_slot = st.empty()
    try:
        if using_default_train and using_default_test:
            if preloaded_default is not None:
                result = preloaded_default
            else:
                loading_slot.markdown(
                    '<div class="section-card" style="padding:1.25rem 1.4rem;">'
                    '<div class="section-title" style="margin-bottom:0.25rem;">Loading String Fault Detection…</div>'
                    '<p class="meta-line muted">Preparing cached Isolation Forest model for train.csv and test.csv.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                result = load_string_fault_result()
                loading_slot.empty()
        else:
            tr_bytes = train_upload.getvalue() if not using_default_train else None
            te_bytes = test_upload.getvalue() if not using_default_test else None
            h = hashlib.sha256()
            h.update(tr_bytes if tr_bytes is not None else b"__DEFAULT_TRAIN__")
            h.update(b"|")
            h.update(te_bytes if te_bytes is not None else b"__DEFAULT_TEST__")
            loading_slot.markdown(
                '<div class="section-card" style="padding:1.25rem 1.4rem;">'
                '<div class="section-title" style="margin-bottom:0.25rem;">Refitting String Fault Model…</div>'
                '<p class="meta-line muted">Training Isolation Forest on the selected normal data and scoring the test file.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
            result = load_string_fault_uploaded(
                cache_hash=h.hexdigest(),
                _train_bytes=tr_bytes,
                _test_bytes=te_bytes,
                train_name=train_name,
                test_name=test_name,
            )
            loading_slot.empty()
    except ValueError as exc:
        loading_slot.empty()
        st.error(f"**Dataset loading error:** {exc}")
        return
    except Exception as exc:
        loading_slot.empty()
        st.error(f"**Unexpected error running string fault model:** {exc}")
        return

    s = result.summary
    train_tag = f"{train_name} (default)" if using_default_train else f"{train_name} (uploaded)"
    test_tag = f"{test_name} (default)" if using_default_test else f"{test_name} (uploaded)"
    excl_note = (
        f" &mdash; filtered to {s['n_train']:,} rows with <code>anomaly_class == 0</code> "
        f"(excluded {s['n_train_excluded']:,} non-zero row(s))"
        if s["n_train_excluded"] > 0
        else f" ({s['n_train']:,} rows)"
    )
    label_note = (
        "with <code>anomaly_class</code> labels (evaluation enabled)"
        if result.has_labels
        else "without <code>anomaly_class</code> labels (flagged readings &amp; suspected strings only)"
    )
    st.markdown(
        f"""
        <div class="note-banner" style="margin-top:0.25rem; margin-bottom:1.15rem;">
            <b>Data in use:</b><br>
            &bull; <b>Training:</b> <code>{train_tag}</code>{excl_note}<br>
            &bull; <b>Test:</b> <code>{test_tag}</code> ({s['n_test']:,} rows), {label_note}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.has_labels:
        st.markdown(
            f"""
            <div class="kpi-grid-5">
                <div class="kpi-card">
                    <div class="kpi-label">Total Test Readings</div>
                    <div class="kpi-value" style="font-size:clamp(1.45rem,1.8vw,1.95rem);">{s['n_test']:,}</div>
                    <div class="kpi-sub">Labeled faults: <b>{s['n_faults']:,}</b></div>
                </div>
                <div class="kpi-card accent-bloodstone">
                    <div class="kpi-label">Flagged Readings</div>
                    <div class="kpi-value bloodstone" style="font-size:clamp(1.45rem,1.8vw,1.95rem);">{s['n_flagged']:,}</div>
                    <div class="kpi-sub">False alarm rate: <b>{s['false_alarm_rate']:.3f}</b></div>
                </div>
                <div class="kpi-card accent-bloodstone">
                    <div class="kpi-label">Precision</div>
                    <div class="kpi-value bloodstone" style="font-size:clamp(1.45rem,1.8vw,1.95rem);">{s['precision']:.2f}</div>
                    <div class="kpi-sub">Share of flags that are faults</div>
                </div>
                <div class="kpi-card accent-bloodstone">
                    <div class="kpi-label">Recall</div>
                    <div class="kpi-value bloodstone" style="font-size:clamp(1.45rem,1.8vw,1.95rem);">{s['recall']:.2f}</div>
                    <div class="kpi-sub">Share of faults detected</div>
                </div>
                <div class="kpi-card accent-bloodstone">
                    <div class="kpi-label">F1 Score</div>
                    <div class="kpi-value bloodstone" style="font-size:clamp(1.45rem,1.8vw,1.95rem);">{s['f1']:.2f}</div>
                    <div class="kpi-sub">Balance of precision &amp; recall</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="kpi-grid" style="grid-template-columns: repeat(2, minmax(0, 1fr));">
                <div class="kpi-card">
                    <div class="kpi-label">Total Test Readings</div>
                    <div class="kpi-value">{s['n_test']:,}</div>
                    <div class="kpi-sub">No <code>anomaly_class</code> column provided</div>
                </div>
                <div class="kpi-card accent-bloodstone">
                    <div class="kpi-label">Flagged Readings</div>
                    <div class="kpi-value bloodstone">{s['n_flagged']:,}</div>
                    <div class="kpi-sub">Scores below training 1st-percentile threshold (<code>{s['threshold']:.4f}</code>)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="section-card delay-1" style="padding: 1rem 1.3rem;">
            <div class="section-title" style="margin-bottom:0.45rem;">How to use</div>
            <div class="flow-wrap" style="margin:0.25rem 0 0 0;">
                <div class="flow-step">
                    <div class="flow-step-num">Step 1</div>
                    <div class="flow-step-title">Upload or Use Default</div>
                    <div class="flow-step-sub">Use train.csv and test.csv, or upload your own normal and test CSV files above.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 2</div>
                    <div class="flow-step-title">Check Summary</div>
                    <div class="flow-step-sub">Review test readings, flagged count, and metrics (when labels are included).</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 3</div>
                    <div class="flow-step-title">Pick a Date</div>
                    <div class="flow-step-sub">Select a test date below to inspect string currents and flagged times.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 4</div>
                    <div class="flow-step-title">Read Suspected String</div>
                    <div class="flow-step-sub">Check the lowest-score string in the table (not verified by labels).</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="note-banner" style="margin-bottom:1.15rem;">
            <b>Training Protocol:</b> Refit on <code>{train_name}</code> ({s['n_train']:,} normal rows)
            using weather-adjusted residuals and peer differences for <code>S1</code>&ndash;<code>S4</code>
            (<code>A</code> and <code>V</code>) with <code>IsolationForest(n_estimators=200, random_state=42)</code>
            and threshold at the 1st percentile of training scores (<code>{s['threshold']:.4f}</code>).
            The <code>anomaly_class</code> column is <b>never used for training</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Section 1: Detection rate for each anomaly class (only when test file has labels)
    if result.has_labels and result.class_df is not None and not result.class_df.empty:
        cdf = result.class_df.copy()
        cdf["class_label"] = cdf["anomaly_class"].apply(lambda c: f"Class {c}")

        fig_cls = go.Figure(
            go.Bar(
                x=cdf["class_label"],
                y=cdf["detection_pct"],
                marker=dict(
                    color=BLOODSTONE,
                    line=dict(color=CARD_BG, width=0.8),
                ),
                text=[f"{v:.1f}%" for v in cdf["detection_pct"]],
                textposition="outside",
                textfont=dict(color=TEXT_DARK, size=11, family="Inter, system-ui, sans-serif"),
                customdata=cdf[["count", "detected"]].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Detection rate: <b>%{y:.2f}%</b><br>"
                    "Detected: %{customdata[1]:,} / %{customdata[0]:,}"
                    "<extra></extra>"
                ),
            )
        )
        layout_cls = plotly_base_layout(height=360)
        layout_cls.update(
            title=dict(
                text="Detection Rate by Anomaly Class",
                font=dict(
                    size=16,
                    color=BLOODSTONE,
                    family="Playfair Display, Georgia, serif",
                ),
                x=0.01,
                y=0.96,
            ),
            margin=dict(l=58, r=24, t=56, b=48),
            xaxis=dict(
                title=dict(text="Anomaly Class", font=dict(color=TEXT_DARK, size=12)),
                tickfont=dict(color=TEXT_DARK, size=11),
            ),
            yaxis=dict(
                title=dict(text="Detection Rate (%)", font=dict(color=TEXT_DARK, size=12)),
                tickfont=dict(color=TEXT_DARK, size=11),
                range=[0, 114],
                gridcolor=SAGE_GRID,
                zerolinecolor=SAGE,
            ),
            showlegend=False,
        )
        fig_cls.update_layout(**layout_cls)

        col_c1, col_c2 = st.columns([1.45, 1.0])
        with col_c1:
            st.plotly_chart(fig_cls, width="stretch", config={"displayModeBar": False})
            st.markdown(
                '<p class="meta-line muted" style="font-size:0.86rem; margin:-0.45rem 0 1rem 0.25rem;">'
                'Each bar shows what percentage of labelled fault readings in that anomaly class the model '
                'successfully flagged.</p>',
                unsafe_allow_html=True,
            )
        with col_c2:
            st.markdown(
                "<div class='section-title' style='margin:0.15rem 0 0.5rem 0;'>Per-Class Evaluation Table</div>",
                unsafe_allow_html=True,
            )
            cls_table = pd.DataFrame(
                {
                    "Anomaly Class": cdf["anomaly_class"],
                    "Readings": cdf["count"],
                    "Detected": cdf["detected"],
                    "Detection Rate": cdf["detection_pct"].map(lambda v: f"{v:.1f}%"),
                }
            )
            st.dataframe(cls_table, width="stretch", hide_index=True, height=345)
    elif result.has_labels and result.class_df is not None and result.class_df.empty:
        st.markdown(
            """
            <div class="ok-banner" style="margin-bottom:1rem;">
                The test file includes <code>anomaly_class</code>, and all rows are labelled normal (0).
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="note-banner" style="margin-bottom:1rem;">
                <b>Unlabelled Test File:</b> Precision, recall, F1, and per-class detection rates are hidden
                because <code>anomaly_class</code> is not present in the test file.
                Flagged readings and suspected strings are shown below.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Section 2: String currents for a chosen date with flagged times marked
    date_stats = result.date_stats
    date_options = date_stats["date"].tolist()
    flagged_map = dict(zip(date_stats["date"], date_stats["flagged_count"]))
    default_date_idx = 0
    for idx, d in enumerate(date_options):
        if flagged_map[d] > 0:
            default_date_idx = idx
            break

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    col_d1, col_d2 = st.columns([1.0, 1.6])
    with col_d1:
        selected_date = st.selectbox(
            "Select Date",
            options=date_options,
            index=default_date_idx,
            key="string_fault_date_select",
            format_func=lambda d: (
                f"{d.strftime('%Y-%m-%d')}  ({flagged_map[d]:,} flagged)"
                if flagged_map[d] > 0
                else f"{d.strftime('%Y-%m-%d')}  (0 flagged)"
            ),
        )

    day_df = result.test_df[result.test_df["date"] == selected_date].sort_values("timestamp").copy()
    flagged_day = day_df[day_df["flagged"]].copy()

    n_day = len(day_df)
    n_day_flagged = int(len(flagged_day))
    if n_day_flagged > 0:
        top_sus = flagged_day["suspected_string"].value_counts()
        top_sus_str = f"{top_sus.index[0]} ({int(top_sus.iloc[0])})"
    else:
        top_sus_str = "None"

    with col_d2:
        if result.has_labels:
            n_day_faults = int((day_df["anomaly_class"] != 0).sum())
            stat_items = [
                ("Readings", f"{n_day:,}", False),
                ("Flagged Times", f"{n_day_flagged:,}", n_day_flagged > 0),
                ("Labelled Faults", f"{n_day_faults:,}", n_day_faults > 0),
                ("Most Flagged String*", top_sus_str, n_day_flagged > 0),
            ]
        else:
            stat_items = [
                ("Readings", f"{n_day:,}", False),
                ("Flagged Times", f"{n_day_flagged:,}", n_day_flagged > 0),
                ("Most Flagged String*", top_sus_str, n_day_flagged > 0),
            ]
        cols = st.columns(len(stat_items))
        for col, (lbl, val, is_acc) in zip(cols, stat_items):
            cls = "accent-bloodstone" if is_acc else ""
            vcls = "bloodstone" if is_acc else ""
            with col:
                st.markdown(
                    f"""
                    <div class="mini-stat {cls}" style="padding:0.65rem 0.6rem;">
                        <div class="mini-stat-label" style="font-size:0.66rem;">{lbl}</div>
                        <div class="mini-stat-value {vcls}" style="font-size:1.25rem;">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Plot S1_A..S4_A with flagged times marked at the suspected string's current
    sage_shades = ["#9FB2AC", "#7D948D", "#B7C6C1", "#5E736D"]
    fig_ts = go.Figure()
    for idx, s_id in enumerate(MODEL_STRINGS):
        fig_ts.add_trace(
            go.Scatter(
                x=day_df["timestamp"],
                y=day_df[f"{s_id}_A"],
                mode="lines",
                name=f"{s_id} Current (A)",
                line=dict(color=sage_shades[idx % len(sage_shades)], width=1.9),
                hovertemplate=f"<b>{s_id}</b>: %{{y:.2f}} A<extra></extra>",
            )
        )

    if not flagged_day.empty:
        flagged_y = [
            float(row[f"{row['suspected_string']}_A"])
            for _, row in flagged_day.iterrows()
        ]
        if result.has_labels:
            customdata = flagged_day[
                ["suspected_string", "min_score", "anomaly_class"]
            ].to_numpy()
            hover_tpl = (
                "<b>Flagged Reading</b><br>"
                "Time: %{x|%Y-%m-%d %H:%M:%S}<br>"
                "Suspected string (not verified): <b>%{customdata[0]}</b><br>"
                "Current: %{y:.2f} A<br>"
                "Lowest score: %{customdata[1]:.4f}<br>"
                "Labelled class: %{customdata[2]}"
                "<extra></extra>"
            )
        else:
            customdata = flagged_day[["suspected_string", "min_score"]].to_numpy()
            hover_tpl = (
                "<b>Flagged Reading</b><br>"
                "Time: %{x|%Y-%m-%d %H:%M:%S}<br>"
                "Suspected string (not verified): <b>%{customdata[0]}</b><br>"
                "Current: %{y:.2f} A<br>"
                "Lowest score: %{customdata[1]:.4f}"
                "<extra></extra>"
            )

        fig_ts.add_trace(
            go.Scatter(
                x=flagged_day["timestamp"],
                y=flagged_y,
                mode="markers",
                name="Flagged Time (at suspected string)",
                marker=dict(
                    color=BLOODSTONE,
                    size=7.5,
                    symbol="circle",
                    line=dict(color=VANILLA, width=1.0),
                ),
                customdata=customdata,
                hovertemplate=hover_tpl,
            )
        )

    layout_ts = plotly_base_layout(height=420)
    layout_ts.update(
        title=dict(
            text=f"String Currents (S1–S4) — {selected_date.strftime('%Y-%m-%d')}",
            font=dict(
                size=16,
                color=BLOODSTONE,
                family="Playfair Display, Georgia, serif",
            ),
            x=0.01,
            y=0.96,
        ),
        margin=dict(l=60, r=24, t=56, b=88),
        xaxis=dict(
            title=dict(text="Time", font=dict(color=TEXT_DARK, size=12), standoff=10),
            tickformat="%H:%M",
            tickfont=dict(color=TEXT_DARK, size=11),
            gridcolor=SAGE_GRID,
        ),
        yaxis=dict(
            title=dict(text="Current (A)", font=dict(color=TEXT_DARK, size=12)),
            tickfont=dict(color=TEXT_DARK, size=11),
            gridcolor=SAGE_GRID,
            zerolinecolor=SAGE,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=TEXT_DARK),
        ),
    )
    fig_ts.update_layout(**layout_ts)

    st.plotly_chart(fig_ts, width="stretch", config={"displayModeBar": False})
    st.markdown(
        '<p class="meta-line muted" style="font-size:0.86rem; margin:-0.45rem 0 1rem 0.25rem;">'
        'The lines show current for strings S1 through S4 on the selected date, and dark red dots mark '
        'each flagged time on whichever string had the lowest anomaly score.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="note-banner" style="margin-bottom:0.9rem;">
            <b>*Unverified String Selection:</b> For each flagged time, the <b>suspected string</b>
            is chosen as the string with the lowest Isolation Forest score among <code>S1</code>&ndash;<code>S4</code>.
            This string choice is <b>not verified</b> because the dataset labels do not name a string.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if flagged_day.empty:
        st.markdown(
            f"""
            <div class="ok-banner">
                No flagged times were detected on <b>{selected_date.strftime('%Y-%m-%d')}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='section-title' style='margin:0.2rem 0 0.45rem 0;'>"
            f"Flagged Times &amp; Suspected String — {selected_date.strftime('%Y-%m-%d')}</div>",
            unsafe_allow_html=True,
        )
        tbl_cols: dict[str, Any] = {
            "Time": flagged_day["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Suspected String (unverified)": flagged_day["suspected_string"],
            "Lowest Score": flagged_day["min_score"].round(4),
            "S1 (A)": flagged_day["S1_A"].round(2),
            "S2 (A)": flagged_day["S2_A"].round(2),
            "S3 (A)": flagged_day["S3_A"].round(2),
            "S4 (A)": flagged_day["S4_A"].round(2),
        }
        if result.has_labels:
            tbl_cols["Anomaly Class"] = flagged_day["anomaly_class"].astype(int)
        flagged_table = pd.DataFrame(tbl_cols).reset_index(drop=True)

        st.dataframe(flagged_table, width="stretch", hide_index=True)

        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download Flagged Times (CSV)",
            data=flagged_table.to_csv(index=False).encode("utf-8"),
            file_name=f"string_faults_{selected_date.strftime('%Y-%m-%d')}.csv",
            mime="text/csv",
        )


def render_overview(result: PipelineResult) -> None:
    s = result.summary
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Inverters</div>
                <div class="kpi-value">{s['n_inverters']:,}</div>
                <div class="kpi-sub">Active units in Plant dataset</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Readings Analysed</div>
                <div class="kpi-value">{s['n_readings']:,}</div>
                <div class="kpi-sub">Daytime (IRRADIATION &gt; 0.05)</div>
            </div>
            <div class="kpi-card accent-bloodstone">
                <div class="kpi-label">Total Anomalies</div>
                <div class="kpi-value bloodstone">{s['total_anomalies']:,}</div>
                <div class="kpi-sub">Isolation Forest flagged readings</div>
            </div>
            <div class="kpi-card accent-bloodstone">
                <div class="kpi-label">Low-Output Anomalies</div>
                <div class="kpi-value bloodstone">{s['low_output']:,}</div>
                <div class="kpi-sub">Zero output: <b>{s['zero_output']:,}</b> &nbsp;&middot;&nbsp; Partial drop: <b>{s['partial_drop']:,}</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    per_inv = result.per_inverter.copy()
    top_two_labels = set(per_inv.head(2)["INVERTER_LABEL"].tolist())
    plot_df = per_inv.iloc[::-1].reset_index(drop=True)

    bar_colors = [
        BLOODSTONE if lbl in top_two_labels else SAGE
        for lbl in plot_df["INVERTER_LABEL"]
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_df["low_output"],
            y=plot_df["INVERTER_LABEL"],
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color=CARD_BG, width=0.8),
            ),
            text=plot_df["low_output"],
            textposition="outside",
            textfont=dict(color=TEXT_DARK, size=11, family="Inter, system-ui, sans-serif"),
            customdata=plot_df[["SOURCE_KEY", "zero_output", "partial_drop"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "SOURCE_KEY: %{customdata[0]}<br>"
                "Low-output anomalies: <b>%{x}</b><br>"
                "Zero output: %{customdata[1]}<br>"
                "Partial drop: %{customdata[2]}"
                "<extra></extra>"
            ),
        )
    )

    max_val = int(plot_df["low_output"].max()) if not plot_df.empty else 1
    layout = plotly_base_layout(height=490)
    layout.update(
        title=dict(
            text="Suspected Low-Output Anomalies per Inverter (Top 2 Highlighted in Red)",
            font=dict(
                size=17,
                color=BLOODSTONE,
                family="Playfair Display, Georgia, serif",
            ),
            x=0.01,
            y=0.96,
        ),
        margin=dict(l=76, r=46, t=58, b=48),
        xaxis=dict(
            title=dict(
                text="Count of Suspected Low-Output Anomalies",
                font=dict(color=TEXT_DARK, size=12),
            ),
            tickfont=dict(color=TEXT_DARK, size=11),
            gridcolor=SAGE_GRID,
            zerolinecolor=SAGE,
            range=[0, max(max_val * 1.15, 5)],
        ),
        yaxis=dict(
            title="",
            tickfont=dict(size=11, color=TEXT_DARK),
            gridcolor="rgba(0,0,0,0)",
        ),
        showlegend=False,
    )
    fig.update_layout(**layout)

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(
        '<p class="meta-line muted" style="font-size:0.86rem; margin:-0.45rem 0 1rem 0.25rem;">'
        'Each bar counts how many times an inverter produced unusually less power than the others, '
        'and the top two bars highlighted in dark red are the first ones to check.</p>',
        unsafe_allow_html=True,
    )

    top2_rows = per_inv.head(2)
    if not top2_rows.empty:
        top2_text = " &nbsp;|&nbsp; ".join(
            f"<b>{r.INVERTER_LABEL}</b> (<code>{r.SOURCE_KEY}</code>): {r.low_output} cases "
            f"({r.zero_output} zero, {r.partial_drop} partial)"
            for r in top2_rows.itertuples()
        )
        st.markdown(
            f"""
            <div class="section-card delay-4" style="padding: 1rem 1.3rem;">
                <span style="color:{BLOODSTONE}; font-weight:700;">&#9632; Priority Inspection (Top 2):</span>
                &nbsp;{top2_text}
                <br>
                <span class="muted" style="font-size:0.82rem; display:inline-block; margin-top:0.35rem; line-height:1.5;">
                    Inverters are labelled INV-01, INV-02, ... in sorted SOURCE_KEY order.
                    Hover over any bar to view its original SOURCE_KEY and zero/partial breakdown.
                    All counts represent suspected underperformance for inspection, not confirmed faults.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


    st.markdown(
        """
        <div class="section-card delay-4" style="padding: 1rem 1.3rem;">
            <div class="section-title" style="margin-bottom:0.45rem;">How to use</div>
            <div class="flow-wrap" style="margin:0.25rem 0 0 0;">
                <div class="flow-step">
                    <div class="flow-step-num">Step 1</div>
                    <div class="flow-step-title">Spot Top Inverters</div>
                    <div class="flow-step-sub">Check the totals above and note the top two dark red bars with the most suspected low-output readings.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 2</div>
                    <div class="flow-step-title">Inspect a Day</div>
                    <div class="flow-step-sub">Open Inverter Explorer, pick an inverter and date to view suspected drops, and download the CSV table.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 3</div>
                    <div class="flow-step-title">Compare or Upload</div>
                    <div class="flow-step-sub">Check Method Comparison for simulated drop results, or upload your own CSV files in the sidebar.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_inverter_explorer(result: PipelineResult) -> None:
    df = result.df
    label_to_key = result.label_to_key
    sorted_labels = sorted(label_to_key.keys())

    default_label = result.per_inverter.iloc[0]["INVERTER_LABEL"]
    default_inv_idx = (
        sorted_labels.index(default_label) if default_label in sorted_labels else 0
    )

    col_sel1, col_sel2 = st.columns([1.2, 1.0])
    with col_sel1:
        selected_label = st.selectbox(
            "Select Inverter",
            options=sorted_labels,
            index=default_inv_idx,
            format_func=lambda lbl: f"{lbl}  ({label_to_key[lbl]})",
        )
    selected_key = label_to_key[selected_label]
    inv_df = df[df["SOURCE_KEY"].astype(str) == selected_key].copy()

    date_counts = (
        inv_df.groupby("DATE")["low_output"].sum().astype(int).to_dict()
    )
    available_dates = sorted(date_counts.keys())

    default_date_idx = 0
    for idx, d in enumerate(available_dates):
        if date_counts[d] > 0:
            default_date_idx = idx
            break

    with col_sel2:
        selected_date = st.selectbox(
            "Select Date",
            options=available_dates,
            index=default_date_idx,
            format_func=lambda d: (
                f"{d.strftime('%Y-%m-%d')}  ({date_counts[d]} suspected)"
                if date_counts[d] > 0
                else d.strftime("%Y-%m-%d")
            ),
        )

    day_df = inv_df[inv_df["DATE"] == selected_date].sort_values("DATE_TIME").copy()
    suspected_df = day_df[day_df["low_output"]].copy()

    n_day = len(day_df)
    n_susp = int(day_df["low_output"].sum())
    n_zero = int(day_df["zero_output"].sum())
    n_part = int(day_df["partial_drop"].sum())

    m1, m2, m3, m4 = st.columns(4)
    for col, lbl, val, is_accent in [
        (m1, "Daytime Readings", f"{n_day:,}", False),
        (m2, "Suspected Low-Output", f"{n_susp:,}", n_susp > 0),
        (m3, "Zero Output", f"{n_zero:,}", n_zero > 0),
        (m4, "Partial Drop", f"{n_part:,}", n_part > 0),
    ]:
        cls = "accent-bloodstone" if is_accent else ""
        vcls = "bloodstone" if is_accent else ""
        with col:
            st.markdown(
                f"""
                <div class="mini-stat {cls}">
                    <div class="mini-stat-label">{lbl}</div>
                    <div class="mini-stat-value {vcls}">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=day_df["DATE_TIME"],
            y=day_df["peer_median"],
            mode="lines",
            name="Median of All Inverters",
            line=dict(color=SAGE, width=2.4, dash="dash"),
            hovertemplate="Median: %{y:,.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=day_df["DATE_TIME"],
            y=day_df["DC_POWER"],
            mode="lines+markers",
            name=f"{selected_label} DC Power",
            line=dict(color=SAGE_DEEP, width=2.6),
            marker=dict(size=5, color=SAGE_DEEP),
            hovertemplate=f"{selected_label}: %{{y:,.1f}}<extra></extra>",
        )
    )
    if not suspected_df.empty:
        fig.add_trace(
            go.Scatter(
                x=suspected_df["DATE_TIME"],
                y=suspected_df["DC_POWER"],
                mode="markers",
                name="Suspected Low-Output Problem",
                marker=dict(
                    color=BLOODSTONE,
                    size=11,
                    symbol="circle",
                    line=dict(color=VANILLA, width=1.6),
                ),
                customdata=suspected_df[["peer_median", "peer_ratio"]].to_numpy(),
                hovertemplate=(
                    "<b>Suspected Problem</b><br>"
                    "Time: %{x|%H:%M}<br>"
                    "DC Power: %{y:,.1f}<br>"
                    "Peer Median: %{customdata[0]:,.1f}<br>"
                    "Peer Ratio: %{customdata[1]:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    layout = plotly_base_layout(height=425)
    layout.update(
        title=dict(
            text=(
                f"{selected_label} ({selected_key}) vs Peer Median — "
                f"{selected_date.strftime('%Y-%m-%d')}"
            ),
            font=dict(
                size=16,
                color=BLOODSTONE,
                family="Playfair Display, Georgia, serif",
            ),
            x=0.01,
            y=0.96,
        ),
        margin=dict(l=66, r=26, t=58, b=82),
        xaxis=dict(
            title=dict(text="Time", font=dict(color=TEXT_DARK, size=12), standoff=10),
            tickformat="%H:%M",
            tickfont=dict(color=TEXT_DARK, size=11),
            gridcolor=SAGE_GRID,
        ),
        yaxis=dict(
            title=dict(text="DC Power", font=dict(color=TEXT_DARK, size=12)),
            tickfont=dict(color=TEXT_DARK, size=11),
            gridcolor=SAGE_GRID,
            zerolinecolor=SAGE,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=TEXT_DARK),
        ),
    )
    fig.update_layout(**layout)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(
        '<p class="meta-line muted" style="font-size:0.86rem; margin:-0.45rem 0 1rem 0.25rem;">'
        'The solid line shows your chosen inverter compared to the dashed middle line of all other '
        'inverters, while the dark red dots mark moments when its output dropped unusually low.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="section-card delay-3" style="padding: 1rem 1.3rem; margin-bottom: 0.85rem;">
            <div class="section-title" style="margin-bottom:0.25rem;">
                Suspected Low-Output Readings — {selected_label} ({selected_date.strftime('%Y-%m-%d')})
            </div>
            <div class="section-desc" style="margin-bottom:0;">
                These readings are flagged by Isolation Forest with peer ratio &lt; 0.9 and represent
                <b>suspected problems</b> requiring field inspection (never confirmed faults).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if suspected_df.empty:
        st.markdown(
            f"""
            <div class="ok-banner">
                No suspected low-output problems detected for <b>{selected_label}</b> on
                <b>{selected_date.strftime('%Y-%m-%d')}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        table_df = pd.DataFrame(
            {
                "Time": suspected_df["DATE_TIME"].dt.strftime("%Y-%m-%d %H:%M"),
                "DC power": suspected_df["DC_POWER"].round(2),
                "Median": suspected_df["peer_median"].round(2),
                "Peer ratio": suspected_df["peer_ratio"].round(4),
                "Category": suspected_df["DC_POWER"].apply(
                    lambda v: "Zero output" if v == 0 else "Partial drop"
                ),
            }
        ).reset_index(drop=True)

        st.dataframe(table_df, width="stretch", hide_index=True)

        csv_bytes = table_df.to_csv(index=False).encode("utf-8")
        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download Suspected Readings (CSV)",
            data=csv_bytes,
            file_name=f"{selected_label}_{selected_date.strftime('%Y-%m-%d')}_suspected_problems.csv",
            mime="text/csv",
        )


def render_method_comparison(result: PipelineResult) -> None:
    st.markdown(
        """
        <div class="note-banner">
            <b>Note on Simulated Faults:</b> The comparison below evaluates both models on
            <b>artificially injected (simulated) power drops</b>, not real labeled fault records.
            Results illustrate relative detection sensitivity under controlled partial-output drops.
        </div>
        """,
        unsafe_allow_html=True,
    )

    cache_key = (
        result.source_info["generation"],
        result.source_info["weather"],
        result.summary["n_readings"],
        result.summary["total_anomalies"],
        round(float(result.df["DC_POWER"].sum()), 2),
    )
    comp = load_comparison(cache_key, result.df, result.model)
    mdf = comp.metrics_df

    basic_row = mdf[mdf["Method"] == "Basic"].iloc[0]
    prop_row = mdf[mdf["Method"] == "Proposed"].iloc[0]

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Simulated Faults</div>
                <div class="kpi-value">{comp.n_simulated_faults:,}</div>
                <div class="kpi-sub">2% of {comp.n_rows:,} rows (peer_ratio &gt; 0.9)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Basic Recall</div>
                <div class="kpi-value">{basic_row['Recall']:.2f}</div>
                <div class="kpi-sub">DC_POWER, IRRADIATION</div>
            </div>
            <div class="kpi-card accent-bloodstone">
                <div class="kpi-label">Proposed Recall</div>
                <div class="kpi-value bloodstone">{prop_row['Recall']:.2f}</div>
                <div class="kpi-sub">residual, peer_ratio, IRRADIATION</div>
            </div>
            <div class="kpi-card accent-bloodstone">
                <div class="kpi-label">Proposed F1 Score</div>
                <div class="kpi-value bloodstone">{prop_row['F1 Score']:.2f}</div>
                <div class="kpi-sub">vs Basic F1: {basic_row['F1 Score']:.2f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = ["Precision", "Recall", "F1 Score"]
    basic_vals = [float(basic_row[m]) for m in metrics]
    prop_vals = [float(prop_row[m]) for m in metrics]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Basic (DC_POWER, IRRADIATION)",
            x=metrics,
            y=basic_vals,
            marker=dict(color=SAGE, line=dict(color=CARD_BG, width=0.8)),
            text=[f"{v:.3f}" for v in basic_vals],
            textposition="outside",
            textfont=dict(color=TEXT_DARK, size=12, family="Inter, system-ui, sans-serif"),
            hovertemplate="<b>Basic</b> — %{x}: <b>%{y:.4f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Proposed (residual, peer_ratio, IRRADIATION)",
            x=metrics,
            y=prop_vals,
            marker=dict(color=BLOODSTONE, line=dict(color=CARD_BG, width=0.8)),
            text=[f"{v:.3f}" for v in prop_vals],
            textposition="outside",
            textfont=dict(color=BLOODSTONE, size=12, family="Inter, system-ui, sans-serif"),
            hovertemplate="<b>Proposed</b> — %{x}: <b>%{y:.4f}</b><extra></extra>",
        )
    )

    layout = plotly_base_layout(height=400)
    layout.update(
        barmode="group",
        bargap=0.32,
        bargroupgap=0.14,
        title=dict(
            text="Basic vs Proposed Isolation Forest — Simulated Fault Detection Metrics",
            font=dict(
                size=16,
                color=BLOODSTONE,
                family="Playfair Display, Georgia, serif",
            ),
            x=0.01,
            y=0.96,
        ),
        margin=dict(l=60, r=26, t=58, b=76),
        yaxis=dict(
            title=dict(text="Score", font=dict(color=TEXT_DARK, size=12)),
            tickfont=dict(color=TEXT_DARK, size=11),
            range=[0, 1.15],
            gridcolor=SAGE_GRID,
            zerolinecolor=SAGE,
        ),
        xaxis=dict(
            title="",
            tickfont=dict(color=TEXT_DARK, size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=TEXT_DARK),
        ),
    )
    fig.update_layout(**layout)

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(
        '<p class="meta-line muted" style="font-size:0.86rem; margin:-0.45rem 0 1rem 0.25rem;">'
        'Taller bars mean better detection of the simulated power drops, showing that the Proposed '
        'method catches far more drops than the Basic method.</p>',
        unsafe_allow_html=True,
    )

    display_df = mdf.copy()
    for col in ("Precision", "Recall", "F1 Score"):
        display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")

    st.markdown(
        "<div class='section-title' style='margin:0.35rem 0 0.55rem 0;'>Metric Comparison Table</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.markdown(
        f"""
        <div class="section-card delay-4" style="padding: 1rem 1.3rem; margin-top: 1rem;">
            <p class="meta-line">
                <b>Simulation Protocol:</b> Copied {comp.n_rows:,} daytime rows &rarr; selected
                {comp.n_simulated_faults:,} rows without replacement (<code>default_rng(42)</code>) from
                {comp.n_eligible:,} rows with <code>peer_ratio &gt; 0.9</code> &rarr; multiplied their
                <code>DC_POWER</code> by <code>Uniform(0.3, 0.7)</code> &rarr; recomputed
                <code>residual</code> with the already fitted linear regression and recomputed
                <code>peer_ratio</code> &rarr; evaluated two <code>IsolationForest</code> models
                (<code>n_estimators=200</code>, <code>contamination=0.04</code>, <code>random_state=42</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_string_demo() -> None:
    st.markdown(
        """
        <div class="section-card delay-1">
            <div class="section-title">String Level Demo (SMU Current)</div>
            <p class="meta-line">
                The main pages find which inverter may have a problem. This page uses String Monitoring
                Unit (SMU) current readings to find the suspected string, so the maintainer can check
                about 20 panels instead of 100 (assuming 5 strings of 20 panels).
            </p>
        </div>

        <div class="section-card delay-2" style="padding: 1rem 1.3rem;">
            <div class="section-title" style="margin-bottom:0.45rem;">How to use</div>
            <div class="flow-wrap" style="margin:0.25rem 0 0 0;">
                <div class="flow-step">
                    <div class="flow-step-num">Step 1</div>
                    <div class="flow-step-title">Find Inverter</div>
                    <div class="flow-step-sub">Identify the problem inverter on Overview or Inverter Explorer.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 2</div>
                    <div class="flow-step-title">Get String CSV</div>
                    <div class="flow-step-sub">Export its string data as CSV or download the simulated sample below.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 3</div>
                    <div class="flow-step-title">Upload CSV</div>
                    <div class="flow-step-sub">Upload the file using the uploader below to run detection.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 4</div>
                    <div class="flow-step-title">Read String</div>
                    <div class="flow-step-sub">Check the suspected string card, chart dots, and table.</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 5</div>
                    <div class="flow-step-title">Inspect Panels</div>
                    <div class="flow-step-sub">Visually inspect that string's panels on site.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_up, col_fmt = st.columns([1.15, 1.0])
    with col_up:
        string_upload = st.file_uploader(
            "Upload String Current CSV",
            type=["csv"],
            key="string_demo_uploader",
            help="Required columns: DATE_TIME, INVERTER_ID, STRING_ID, CURRENT",
        )
        st.download_button(
            label="Download Sample CSV (Simulated — INV-01)",
            data=sample_string_csv_bytes(),
            file_name="sample_string_data_simulated.csv",
            mime="text/csv",
            help="Simulated 1-day 15-minute data for INV-01 (5 strings; S3 reduced 30–50% for a few hours).",
        )
    with col_fmt:
        st.markdown(
            """
            <div class="section-card" style="padding:0.9rem 1.15rem; margin-bottom:0.6rem;">
                <div class="section-title" style="font-size:1rem; margin-bottom:0.35rem;">CSV Format Example</div>
                <p class="meta-line muted" style="font-size:0.8rem; margin-bottom:0.45rem;">
                    Required columns: <code>DATE_TIME</code>, <code>INVERTER_ID</code>,
                    <code>STRING_ID</code>, <code>CURRENT</code> (at least 3 strings per inverter).
                </p>
                <div style="font-family:monospace; font-size:0.78rem; background:#FFF9EB; border:1px solid rgba(159,178,172,0.7); border-radius:10px; padding:0.55rem 0.7rem; color:#2B1A1C; overflow-x:auto; white-space:pre;">DATE_TIME,INVERTER_ID,STRING_ID,CURRENT
2020-05-15 10:00,INV-01,S1,7.82
2020-05-15 10:00,INV-01,S2,7.91
2020-05-15 10:00,INV-01,S3,4.55</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Analyze uploaded CSV, or display the simulated sample by default
    try:
        if string_upload is not None:
            result = analyze_string_data(string_upload, source_name=string_upload.name)
            st.markdown(
                f"""
                <div class="note-banner" style="margin-top:0.4rem;">
                    <b>Analysing uploaded file:</b> <code>{string_upload.name}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            result = load_sample_string_result()
            st.markdown(
                """
                <div class="note-banner" style="margin-top:0.4rem;">
                    <b>Showing Simulated Sample Data:</b> <code>INV-01</code>, 5 strings (S1–S5),
                    one day at 15-minute intervals, with <b>S3 reduced by 30–50%</b> for a few hours.
                    Upload your own SMU CSV above to analyse real readings.
                </div>
                """,
                unsafe_allow_html=True,
            )
    except ValueError as exc:
        st.error(f"**String CSV error:** {exc}")
        return
    except Exception as exc:
        st.error(f"**Unexpected error processing string CSV:** {exc}")
        return

    s = result.summary
    top_label = (
        f"{s['top_string']} ({s['top_string_count']})"
        if s["top_string"] != "None"
        else "None"
    )
    top_accent = "accent-bloodstone" if s["n_suspected"] > 0 else ""
    top_val_cls = "bloodstone" if s["n_suspected"] > 0 else ""

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Strings Analysed</div>
                <div class="kpi-value">{s['n_strings']:,}</div>
                <div class="kpi-sub">Across {s['n_inverters']:,} inverter(s)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Active Readings</div>
                <div class="kpi-value">{s['n_readings_active']:,}</div>
                <div class="kpi-sub">Skipped near-zero medians: {s['n_skipped_near_zero']:,}</div>
            </div>
            <div class="kpi-card {top_accent}">
                <div class="kpi-label">Suspected Readings</div>
                <div class="kpi-value {top_val_cls}">{s['n_suspected']:,}</div>
                <div class="kpi-sub">Flagged &amp; ratio &lt; 0.9</div>
            </div>
            <div class="kpi-card {top_accent}">
                <div class="kpi-label">Top Suspected String</div>
                <div class="kpi-value {top_val_cls}">{top_label}</div>
                <div class="kpi-sub">Most suspected low-current points</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Inverter selector when CSV has multiple inverters
    inv_options = sorted(result.active_df["INVERTER_ID"].unique().tolist())
    if len(inv_options) > 1:
        chosen_inv = st.selectbox("Select Inverter", options=inv_options, index=0)
    else:
        chosen_inv = inv_options[0]

    inv_active = result.active_df[result.active_df["INVERTER_ID"] == chosen_inv].sort_values(
        ["DATE_TIME", "STRING_ID"]
    )
    inv_suspected = result.suspected_df[result.suspected_df["INVERTER_ID"] == chosen_inv].copy()

    # Palette shades strictly from Misty Sage and Bloodstone
    sage_shades = ["#9FB2AC", "#7D948D", "#B7C6C1", "#687E77", "#8EA39D", "#A9BBB5"]
    string_ids = sorted(inv_active["STRING_ID"].unique().tolist())
    suspected_strings = set(inv_suspected["STRING_ID"].unique().tolist())

    fig = go.Figure()
    for idx, s_id in enumerate(string_ids):
        sub = inv_active[inv_active["STRING_ID"] == s_id].sort_values("DATE_TIME")
        is_susp_string = s_id in suspected_strings
        line_color = SAGE_DEEP if is_susp_string else sage_shades[idx % len(sage_shades)]
        fig.add_trace(
            go.Scatter(
                x=sub["DATE_TIME"],
                y=sub["CURRENT"],
                mode="lines",
                name=f"{s_id} (suspected)" if is_susp_string else s_id,
                line=dict(
                    color=line_color,
                    width=2.6 if is_susp_string else 1.9,
                    dash="solid" if is_susp_string else "dot",
                ),
                hovertemplate=f"<b>{s_id}</b>: %{{y:.2f}} A<extra></extra>",
            )
        )

    if not inv_suspected.empty:
        fig.add_trace(
            go.Scatter(
                x=inv_suspected["DATE_TIME"],
                y=inv_suspected["CURRENT"],
                mode="markers",
                name="Suspected Low-Current Point",
                marker=dict(
                    color=BLOODSTONE,
                    size=10,
                    symbol="circle",
                    line=dict(color=VANILLA, width=1.4),
                ),
                customdata=inv_suspected[["STRING_ID", "string_median", "ratio"]].to_numpy(),
                hovertemplate=(
                    "<b>Suspected: %{customdata[0]}</b><br>"
                    "Time: %{x|%Y-%m-%d %H:%M}<br>"
                    "Current: %{y:.2f} A<br>"
                    "Median: %{customdata[1]:.2f} A<br>"
                    "Ratio: %{customdata[2]:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    layout = plotly_base_layout(height=410)
    layout.update(
        title=dict(
            text=f"String Current Readings — {chosen_inv}",
            font=dict(
                size=16,
                color=BLOODSTONE,
                family="Playfair Display, Georgia, serif",
            ),
            x=0.01,
            y=0.96,
        ),
        margin=dict(l=58, r=24, t=56, b=88),
        xaxis=dict(
            title=dict(text="Time", font=dict(color=TEXT_DARK, size=12), standoff=10),
            tickformat="%H:%M",
            tickfont=dict(color=TEXT_DARK, size=11),
            gridcolor=SAGE_GRID,
        ),
        yaxis=dict(
            title=dict(text="Current (A)", font=dict(color=TEXT_DARK, size=12)),
            tickfont=dict(color=TEXT_DARK, size=11),
            gridcolor=SAGE_GRID,
            zerolinecolor=SAGE,
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=TEXT_DARK),
        ),
    )
    fig.update_layout(**layout)

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(
        '<p class="meta-line muted" style="font-size:0.86rem; margin:-0.45rem 0 1rem 0.25rem;">'
        'Each line tracks one string\'s electrical current over the day, and dark red dots mark '
        'moments when a string dropped noticeably below the middle reading of its peers.</p>',
        unsafe_allow_html=True,
    )

    if inv_suspected.empty:
        st.markdown(
            f"""
            <div class="ok-banner">
                No suspected low-current strings were detected for <b>{chosen_inv}</b>.
                All active string readings stayed consistent with their peer median.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='section-title' style='margin:0.35rem 0 0.45rem 0;'>"
            f"Suspected String Readings — {chosen_inv}</div>",
            unsafe_allow_html=True,
        )
        out_df = pd.DataFrame(
            {
                "Time": inv_suspected["DATE_TIME"].dt.strftime("%Y-%m-%d %H:%M"),
                "Inverter": inv_suspected["INVERTER_ID"],
                "String": inv_suspected["STRING_ID"],
                "Current (A)": inv_suspected["CURRENT"].round(3),
                "Median (A)": inv_suspected["string_median"].round(3),
                "Ratio": inv_suspected["ratio"].round(4),
            }
        ).reset_index(drop=True)

        st.dataframe(out_df, width="stretch", hide_index=True)

        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download Suspected String Readings (CSV)",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{chosen_inv}_suspected_strings.csv",
            mime="text/csv",
        )

    st.markdown(
        """
        <div class="note-banner" style="margin-top:1.1rem; margin-bottom:0;">
            <b>Important Note:</b> Tested with simulated data only. Finds a suspected string, not a single panel, and does not confirm the cause.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_about() -> None:
    st.markdown(
        """
        <div class="section-card delay-1">
            <div class="section-title">The Problem</div>
            <p class="meta-line">
                Utility-scale solar PV plants monitor dozens of inverters simultaneously, yet sudden
                weather swings (passing clouds, irradiation drops, module heating) cause power fluctuations
                that look similar to genuine equipment underperformance. Because real-world generation logs
                rarely include labeled fault records, this mini project applies an unsupervised
                <b>Isolation Forest</b> combined with weather-aware residuals and peer-inverter comparison
                to flag abnormal daytime readings and localize suspected low-output inverters.
            </p>
        </div>

        <div class="section-card delay-2">
            <div class="section-title">Pipeline Flow Diagram</div>
            <div class="flow-wrap">
                <div class="flow-step">
                    <div class="flow-step-num">Step 1</div>
                    <div class="flow-step-title">Data</div>
                    <div class="flow-step-sub">Merge generation &amp; weather CSVs; filter daytime (IRRADIATION &gt; 0.05)</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 2</div>
                    <div class="flow-step-title">Weather-Aware Features</div>
                    <div class="flow-step-sub">Fit LinearRegression on IRRADIATION &amp; MODULE_TEMPERATURE; compute residual</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 3</div>
                    <div class="flow-step-title">Peer Comparison</div>
                    <div class="flow-step-sub">Compute peer_ratio = DC_POWER / (timestamp median + 1)</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 4</div>
                    <div class="flow-step-title">Isolation Forest</div>
                    <div class="flow-step-sub">200 trees, contamination 0.02 on residual, peer_ratio &amp; IRRADIATION</div>
                </div>
                <div class="flow-arrow">&#8594;</div>
                <div class="flow-step">
                    <div class="flow-step-num">Step 5</div>
                    <div class="flow-step-title">Localization</div>
                    <div class="flow-step-sub">Rank inverters by anomalies with peer_ratio &lt; 0.9 (zero vs partial)</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="section-card about-card delay-3">
                <div class="section-title">Limitations</div>
                <ul class="limit-list">
                    <li><b>Inverter-level only:</b> Localizes suspected underperformance to an inverter, not to individual strings, panels, wiring, or connectors.</li>
                    <li><b>No real fault labels:</b> The dataset does not provide verified maintenance or failure logs, so flagged readings represent suspected issues rather than confirmed faults.</li>
                    <li><b>Simulated test faults:</b> The Method Comparison page injects artificial power drops (0.3&times;&ndash;0.7&times; of DC power) to benchmark detection models.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="section-card about-card delay-4">
                <div class="section-title">References &amp; Data Source</div>
                <p class="meta-line" style="margin-bottom:0.8rem;">
                    <b>Base Paper:</b><br>
                    Kabir, Shufian and Zishan, <i>ICREST 2023</i>
                </p>
                <p class="meta-line" style="margin-bottom:0.8rem;">
                    <b>Data Source Credit:</b><br>
                    "Solar Power Generation Data" by Ani Kannal, Kaggle
                </p>
                <p class="meta-line muted" style="font-size:0.82rem;">
                    Core logic mirrors <code>pv_anomaly.py</code> with
                    <code>LinearRegression</code>, <code>IsolationForest(n_estimators=200, contamination=0.02, random_state=42)</code>,
                    and <code>peer_ratio &lt; 0.9</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_styles()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">&#9728; Solar PV Monitor</div>
                <div class="sidebar-brand-sub">Mini Project Dashboard</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Overview",
                "String Fault Detection",
                "Inverter Explorer",
                "Method Comparison",
                "String Level Demo",
                "About",
            ],
            index=0,
        )

        st.markdown("---")
        st.markdown(
            "<div class='sidebar-section-label'>Upload Data (Optional)</div>",
            unsafe_allow_html=True,
        )
        gen_upload = st.file_uploader(
            "Generation CSV",
            type=["csv"],
            help="Leave empty to use Plant_1_Generation_Data.csv. DATE_TIME parsed with dayfirst=True.",
        )
        wea_upload = st.file_uploader(
            "Weather CSV",
            type=["csv"],
            help="Leave empty to use Plant_1_Weather_Sensor_Data.csv. DATE_TIME parsed normally.",
        )

        st.markdown(
            """
            <div class="sidebar-settings-card">
                <b>Model Settings</b><br>
                Daytime: IRRADIATION &gt; 0.05<br>
                Forest: 200 trees, contam. 0.02<br>
                Seed: random_state = 42<br>
                Localization: peer_ratio &lt; 0.9
            </div>
            """,
            unsafe_allow_html=True,
        )

    page_slot = st.empty()

    if page == "String Fault Detection":
        has_custom = (
            st.session_state.get("sfd_train_upload") is not None
            or st.session_state.get("sfd_test_upload") is not None
        )
        pill = "Data: Custom Upload" if has_custom else "Data: train.csv & test.csv"
        preloaded_default: StringFaultResult | None = None
        if not has_custom:
            # Clear the previous page immediately before the first model fit
            with page_slot.container():
                render_header(None, pill_override=pill)
                st.markdown(
                    """
                    <div class="section-card" style="padding:1.4rem 1.6rem;">
                        <div class="section-title" style="margin-bottom:0.35rem;">Loading String Fault Detection&hellip;</div>
                        <p class="meta-line muted">
                            Training the cached Isolation Forest model on <code>train.csv</code> and scoring
                            <code>test.csv</code>. This runs once and is cached for future clicks.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            try:
                preloaded_default = load_string_fault_result()
            except ValueError as exc:
                with page_slot.container():
                    render_header(None, pill_override=pill)
                    st.error(f"**Dataset loading error:** {exc}")
                return
            except Exception as exc:
                with page_slot.container():
                    render_header(None, pill_override=pill)
                    st.error(f"**Unexpected error running string fault model:** {exc}")
                return

        with page_slot.container():
            render_header(None, pill_override=pill)
            render_string_fault_detection(preloaded_default=preloaded_default)
        return

    if page == "String Level Demo":
        with page_slot.container():
            render_header(None, pill_override="String Level Demo (SMU)")
            render_string_demo()
        return

    if page == "About":
        with page_slot.container():
            render_header(None, pill_override="Project Overview & Credits")
            render_about()
        return

    result: PipelineResult | None = None
    error_message: str | None = None

    try:
        if gen_upload is not None or wea_upload is not None:
            gen_src = gen_upload if gen_upload is not None else DEFAULT_GENERATION_PATH
            wea_src = wea_upload if wea_upload is not None else DEFAULT_WEATHER_PATH
            gen_name = gen_upload.name if gen_upload is not None else DEFAULT_GENERATION_PATH
            wea_name = wea_upload.name if wea_upload is not None else DEFAULT_WEATHER_PATH
            result = run_pipeline(
                gen_source=gen_src,
                wea_source=wea_src,
                gen_name=gen_name,
                wea_name=wea_name,
            )
        else:
            result = load_default_pipeline()
    except ValueError as exc:
        error_message = str(exc)
    except Exception as exc:
        error_message = f"Unexpected error while processing data: {exc}"

    with page_slot.container():
        if page == "Overview":
            render_hero_image()

        render_header(result)

        if error_message is not None or result is None:
            st.error(
                f"**Data loading error:** {error_message}\n\n"
                "Please upload valid generation and weather CSV files in the sidebar, "
                "or remove the uploaded file(s) to revert to the default Plant 1 dataset."
            )
            return

        if gen_upload is not None and wea_upload is None:
            st.info(
                "Using uploaded **generation CSV** paired with default **Plant_1_Weather_Sensor_Data.csv**."
            )
        elif wea_upload is not None and gen_upload is None:
            st.info(
                "Using default **Plant_1_Generation_Data.csv** paired with uploaded **weather CSV**."
            )

        if page == "Overview":
            render_overview(result)
        elif page == "Inverter Explorer":
            render_inverter_explorer(result)
        elif page == "Method Comparison":
            render_method_comparison(result)


if __name__ == "__main__":
    main()

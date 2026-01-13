"""
Professional Forecasting Dashboard
Clean, user-friendly interface with modern design
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Import custom modules
import etl
import forecasting
import evaluation
import utils

# Page configuration - MUST BE FIRST
st.set_page_config(
    page_title="Professional Forecasting Dashboard | Time Series Analytics",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': "Professional Forecasting Dashboard v2.0"
    }
)

# Initialize session state
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'
if 'data' not in st.session_state:
    st.session_state.data = None
if 'metadata' not in st.session_state:
    st.session_state.metadata = None
if 'datetime_col' not in st.session_state:
    st.session_state.datetime_col = None
if 'target_col' not in st.session_state:
    st.session_state.target_col = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = None
if 'forecasts' not in st.session_state:
    st.session_state.forecasts = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'Project Overview'

# ==================== HELPER FUNCTIONS ====================

# Lazy-loaded chart export (performance optimization)
def export_chart_to_image(fig, format="png", width=1200, height=600):
    """
    Export Plotly chart to image format.
    Lazy loads kaleido only when needed for performance.
    
    Args:
        fig: Plotly figure object
        format: Image format ('png' or 'jpg')
        width: Image width in pixels
        height: Image height in pixels
    
    Returns:
        bytes: Image data or None if export fails
    """
    try:
        # This lazy loads kaleido only when actually downloading
        return fig.to_image(format=format, width=width, height=height)
    except Exception as e:
        st.error(f"Chart export error: {str(e)}")
        return None

# ==================== PROFESSIONAL GREEN THEME COLORS ====================
if st.session_state.theme == 'light':
    # Fresh Green Professional Light Theme
    PRIMARY_COLOR = "#047857"      # Emerald Green - Professional, growth
    SECONDARY_COLOR = "#10B981"    # Fresh Green - Success, vitality
    ACCENT_PRIMARY = "#8B5CF6"     # Violet - Creative accent
    ACCENT_SECONDARY = "#F59E0B"   # Amber - Warm accent
    BACKGROUND_COLOR = "#F9FAFB"   # Very light gray
    SURFACE_COLOR = "#FFFFFF"      # Pure white
    TEXT_COLOR = "#1F2937"         # Dark gray (NOT navy - better readability!)
    TEXT_SECONDARY = "#6B7280"     # Medium gray
    TEXT_TERTIARY = "#9CA3AF"      # Light gray
    BORDER_COLOR = "#E5E7EB"       # Soft gray border
    SIDEBAR_BG = "#FFFFFF"         # Clean white
    SIDEBAR_TEXT = "#1F2937"       # Dark gray
    SUCCESS_COLOR = "#10B981"      # Fresh green
    WARNING_COLOR = "#F59E0B"      # Amber
    ERROR_COLOR = "#EF4444"        # Red
    # Chart colors for light theme
    CHART_LINE_COLOR = "#047857"   # Emerald green - visible!
    CHART_BG_COLOR = "#FFFFFF"     # White background
else:
    # Modern Green Dark Theme  
    PRIMARY_COLOR = "#10B981"      # Fresh Green (bright for dark)
    SECONDARY_COLOR = "#34D399"    # Light green
    ACCENT_PRIMARY = "#A78BFA"     # Light violet
    ACCENT_SECONDARY = "#FBBF24"   # Light amber
    BACKGROUND_COLOR = "#111827"   # Very dark gray
    SURFACE_COLOR = "#1F2937"      # Dark gray surface
    TEXT_COLOR = "#F9FAFB"         # Very light gray
    TEXT_SECONDARY = "#D1D5DB"     # Light gray
    TEXT_TERTIARY = "#9CA3AF"      # Medium gray
    BORDER_COLOR = "#374151"       # Dark border
    SIDEBAR_BG = "#1F2937"         # Dark gray
    SIDEBAR_TEXT = "#F9FAFB"       # Very light gray
    SUCCESS_COLOR = "#10B981"      # Fresh green
    WARNING_COLOR = "#F59E0B"      # Amber
    ERROR_COLOR = "#EF4444"        # Red
    # Chart colors for dark theme
    CHART_LINE_COLOR = "#10B981"   # Bright green - visible!
    CHART_BG_COLOR = "#1F2937"     # Dark background

# ==================== COMPREHENSIVE LIGHT THEME FIX ====================
# Force ALL Streamlit components to have proper light theme styling

LIGHT_THEME_CSS = """
/* ========== FORCE LIGHT BACKGROUNDS ON ALL INPUTS ========== */

/* Text Inputs - White background, dark text */
.stTextInput input, .stTextInput textarea {
    background-color: white !important;
    color: #1F2937 !important;
    border: 1px solid #E5E7EB !important;
}

/* Number Inputs - White background, dark text */
.stNumberInput input {
    background-color: white !important;
    color: #1F2937 !important;
    border: 1px solid #E5E7EB !important;
}

/* Select boxes - White background, dark text */
.stSelectbox select, [data-baseweb="select"] {
    background-color: white !important;
    color: #1F2937 !important;
}

[data-baseweb="select"] * {
    background-color: white !important;
    color: #1F2937 !important;
}

/* File Uploader - Fix Browse button */
.stFileUploader button {
    background-color: #047857 !important;
    color: white !important;
    border: none !important;
}

.stFileUploader section {
    background-color: white !important;
    border: 2px dashed #047857 !important;
}

.stFileUploader section * {
    color: #1F2937 !important;
}

/* Download Buttons - ALWAYS white text on green */
.stDownloadButton button {
    background-color: #047857 !important;
    color: white !important;
    border: none !important;
}

.stDownloadButton button:hover {
    background-color: #065f46 !important;
    color: white !important;
}

/* ========== EXPANDERS - WHITE TEXT ON DARK BACKGROUND ========== */
.streamlit-expanderHeader {
    background-color: #1F2937 !important;
    color: white !important;
}

.streamlit-expanderHeader:hover {
    background-color: #374151 !important;
}

.streamlit-expanderHeader * {
    color: white !important;
}

.streamlit-expanderContent {
    background-color: white !important;
    padding: 1rem !important;
}

/* ========== CHECKBOXES - DARK TEXT ON WHITE ========== */
.stCheckbox {
    color: #1F2937 !important;
    background-color: transparent !important;
}

.stCheckbox label {
    color: #1F2937 !important;
}

.stCheckbox span {
    color: #1F2937 !important;
}

.stCheckbox div {
    color: #1F2937 !important;
}

/* ========== WARNING/INFO BOXES - PROPER TEXT COLOR ========== */
.stWarning {
    background-color: #FEF3C7 !important;
    border-left: 4px solid #F59E0B !important;
    color: #92400E !important;
}

.stWarning * {
    color: #92400E !important;
}

.stInfo {
    background-color: #DBEAFE !important;
    border-left: 4px solid #3B82F6 !important;
    color: #1E40AF !important;
}

.stInfo * {
    color: #1E40AF !important;
}

.stSuccess {
    background-color: #D1FAE5 !important;
    border-left: 4px solid #10B981 !important;
    color: #065F46 !important;
}

.stSuccess * {
    color: #065F46 !important;
}

.stError {
    background-color: #FEE2E2 !important;
    border-left: 4px solid #EF4444 !important;
    color: #991B1B !important;
}

.stError * {
    color: #991B1B !important;
}

/* ========== TABS - WHITE TEXT ON GREEN ACTIVE TAB ========== */
.stTabs [data-baseweb="tab-list"] {
    background-color: transparent !important;
}

.stTabs [data-baseweb="tab"] {
    color: #1F2937 !important;
    background-color: transparent !important;
}

.stTabs [aria-selected="true"] {
    background-color: #047857 !important;
    color: white !important;
    border-bottom-color: #047857 !important;
}

.stTabs [aria-selected="true"] * {
    color: white !important;
}

/* ========== DARK CARDS/SECTIONS - WHITE TEXT ========== */
div[style*="background: linear-gradient(135deg, #1F2937"] * {
    color: white !important;
}

div[style*="background-color: #1F2937"] * {
    color: white !important;
}

div[style*="background: #1F2937"] * {
    color: white !important;
}

/* Radio buttons - Dark text */
.stRadio label {
    color: #1F2937 !important;
}

.stRadio div {
    color: #1F2937 !important;
}

/* Multiselect - White background */
.stMultiSelect {
    background-color: white !important;
}

.stMultiSelect * {
    background-color: white !important;
    color: #1F2937 !important;
}

/* Placeholder text - Visible gray */
input::placeholder, textarea::placeholder {
    color: #9CA3AF !important;
    opacity: 1 !important;
}

/* Labels - Always dark in light theme */
label {
    color: #1F2937 !important;
}

/* All form elements */
.stForm {
    background-color: white !important;
}

.stForm * {
    color: #1F2937 !important;
}

/* Ensure ALL text in main content is dark BY DEFAULT */
.main * {
    color: #1F2937;
}

/* But keep white text in buttons and specific elements */
button, .stButton button {
    color: white !important;
}

/* Green primary buttons */
.stButton > button[kind="primary"] {
    background-color: #047857 !important;
    color: white !important;
    border: none !important;
}

.stButton > button[kind="secondary"] {
    background-color: white !important;
    color: #047857 !important;
    border: 2px solid #047857 !important;
}
""" if st.session_state.theme == 'light' else ""

# Professional CSS
st.markdown(f"""
<style>
    /* Import Professional Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* ========== LIGHT THEME COMPREHENSIVE FIX ========== */
    {LIGHT_THEME_CSS}
    
    /* Global Styles */
    * {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    
    /* Main App Styling */
    .stApp {{
        background-color: {BACKGROUND_COLOR};
        color: {TEXT_COLOR};
        font-family: 'Inter', sans-serif;
    }}
    
    /* Ensure all text is visible in light theme */
    .main label {{
        color: {TEXT_COLOR} !important;
    }}
    
    .main p {{
        color: {TEXT_COLOR} !important;
    }}
    
    .main span {{
        color: {TEXT_COLOR} !important;
    }}
    
    .main div:not(.kpi-card):not([class*='stButton']) {{
        color: {TEXT_COLOR};
    }}
    
    /* Force text color for form elements and their children */
    [data-testid="stForm"] * {{
        color: {TEXT_COLOR} !important;
    }}
    
    /* Markdown and text elements */
    [data-testid="stMarkdown"], [data-testid="stMarkdown"] * {{
        color: {TEXT_COLOR} !important;
    }}
    
    /* Selectbox and input labels */
    [data-baseweb="select"] *,
    [data-testid="stSelectbox"] *,
    [data-testid="stTextInput"] *,
    [data-testid="stNumberInput"] * {{
        color: {TEXT_COLOR} !important;
    }}
    /* Hide Streamlit Branding */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {{
        background-color: {SIDEBAR_BG};
        border-right: 1px solid {BORDER_COLOR};
        padding-top: 2rem;
    }}
    
    [data-testid="stSidebar"] * {{
        color: {SIDEBAR_TEXT} !important;
    }}
    
    /* Navigation Header */
    .nav-header {{
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: {TEXT_SECONDARY};
        padding: 1rem 1rem 0.5rem 1rem;
        margin-top: 1.5rem;
    }}
    
    /* Navigation Items */
    .nav-item {{
        display: flex;
        align-items: center;
        padding: 0.75rem 1rem;
        margin: 0.25rem 0.5rem;
        border-radius: 8px;
        cursor: pointer;
        transition: all 0.2s ease;
        color: {TEXT_COLOR};
        text-decoration: none;
        font-size: 0.95rem;
        font-weight: 500;
        border-left: 3px solid transparent;
    }}
    
    .nav-item:hover {{
        background-color: {PRIMARY_COLOR}15;
        border-left-color: {PRIMARY_COLOR};
    }}
    
    .nav-item.active {{
        background-color: {PRIMARY_COLOR}25;
        border-left-color: {PRIMARY_COLOR};
        color: {PRIMARY_COLOR};
        font-weight: 600;
    }}
    
    .nav-icon {{
        width: 20px;
        height: 20px;
        margin-right: 12px;
        opacity: 0.8;
    }}
    
    /* Theme Toggle */
    .theme-toggle {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.75rem 1rem;
        margin: 0.5rem;
        background-color: {BACKGROUND_COLOR};
        border-radius: 8px;
        border: 1px solid {BORDER_COLOR};
    }}
    
    .theme-option {{
        padding: 0.5rem 1rem;
        border-radius: 6px;
        cursor: pointer;
        transition: all 0.2s ease;
        font-size: 0.85rem;
        font-weight: 500;
    }}
    
    .theme-option.active {{
        background-color: {PRIMARY_COLOR};
        color: white;
    }}
    
    /* Page Header */
    .page-header {{
        padding: 2rem 0 1rem 0;
        border-bottom: 2px solid {BORDER_COLOR};
        margin-bottom: 2rem;
    }}
    
    .page-title {{
        font-size: 2rem;
        font-weight: 700;
        color: {TEXT_COLOR};
        margin-bottom: 0.5rem;
    }}
    
    .page-subtitle {{
        font-size: 1rem;
        color: {TEXT_SECONDARY};
        font-weight: 400;
    }}
    
    /* Cards */
    .card {{
        background-color: {SURFACE_COLOR};
        border: 1px solid {BORDER_COLOR};
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }}
    
    .card-header {{
        font-size: 1.1rem;
        font-weight: 600;
        color: {TEXT_COLOR};
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid {BORDER_COLOR};
    }}
    
    /* Buttons */
    .stButton > button {{
        background-color: {PRIMARY_COLOR};
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.2s ease;
        box-shadow: 0 2px 8px {PRIMARY_COLOR}40;
    }}
    
    .stButton > button:hover {{
        background-color: {SECONDARY_COLOR};
        box-shadow: 0 4px 12px {PRIMARY_COLOR}60;
        transform: translateY(-1px);
    }}
    
    /* Secondary Button */
    .stButton > button[kind="secondary"] {{
        background-color: transparent;
        color: {PRIMARY_COLOR};
        border: 2px solid {PRIMARY_COLOR};
        box-shadow: none;
    }}
    
    .stButton > button[kind="secondary"]:hover {{
        background-color: {PRIMARY_COLOR}10;
    }}
    
    /* File Uploader */
    [data-testid="stFileUploader"] {{
        background-color: {SURFACE_COLOR};
        border: 2px dashed {BORDER_COLOR};
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
    }}
    
    [data-testid="stFileUploader"]:hover {{
        border-color: {PRIMARY_COLOR};
        background-color: {PRIMARY_COLOR}05;
    }}
    
    /* Metrics */
    [data-testid="stMetricValue"] {{
        font-size: 1.8rem;
        font-weight: 700;
        color: {PRIMARY_COLOR};
    }}
    
    [data-testid="stMetricLabel"] {{
        font-size: 0.9rem;
        font-weight: 500;
        color: {TEXT_SECONDARY};
    }}
    
    /* Selectbox */
    .stSelectbox > div > div {{
        background-color: {SURFACE_COLOR};
        border: 1px solid {BORDER_COLOR};
        border-radius: 8px;
    }}
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.5rem;
        background-color: {SURFACE_COLOR};
        padding: 0.5rem;
        border-radius: 8px;
    }}
    
    .stTabs [data-baseweb="tab"] {{
        background-color: transparent;
        border-radius: 6px;
        padding: 0.75rem 1.5rem;
        color: {TEXT_SECONDARY};
        font-weight: 500;
        border: none;
    }}
    
    .stTabs [aria-selected="true"] {{
        background-color: {PRIMARY_COLOR};
        color: white;
    }}
    
    /* DataFrames */
    .dataframe {{
        border: 1px solid {BORDER_COLOR};
        border-radius: 8px;
    }}
    
    /* Success/Info/Warning Messages */
    .stSuccess {{
        background-color: #4CAF5015;
        border-left: 4px solid #4CAF50;
        border-radius: 8px;
        padding: 1rem;
        color: #2E7D32 !important;
    }}
    
    .stSuccess * {{
        color: #2E7D32 !important;
    }}
    
    .stInfo {{
        background-color: {PRIMARY_COLOR}15;
        border-left: 4px solid {PRIMARY_COLOR};
        border-radius: 8px;
        padding: 1rem;
        color: #0D47A1 !important;
    }}
    
    .stInfo * {{
        color: #0D47A1 !important;
    }}
    
    .stWarning {{
        background-color: #FF980015;
        border-left: 4px solid #FF9800;
        border-radius: 8px;
        padding: 1rem;
        color: #E65100 !important;
    }}
    
    .stWarning * {{
        color: #E65100 !important;
    }}
    
    .stError {{
        background-color: #F4433615;
        border-left: 4px solid #F44336;
        border-radius: 8px;
        padding: 1rem;
        color: #C62828 !important;
    }}
    
    /* Progress Bar */
    .stProgress > div > div {{
        background-color: {PRIMARY_COLOR};
    }}
    
    /* Divider */
    hr {{
        border: none;
        border-top: 1px solid {BORDER_COLOR};
        margin: 2rem 0;
    }}
    
    /* Colorful KPI Cards */
    .kpi-card {{
        background: linear-gradient(135deg, {{color1}} 0%, {{color2}} 100%);
        border-radius: 12px;
        padding: 1.5rem;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }}
    
    .kpi-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    }}
    
    .kpi-value {{
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }}
    
    .kpi-label {{
        font-size: 0.9rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    
    /* Smooth Animations */
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(20px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    
    .fade-in {{
        animation: fadeIn 0.6s ease-out;
    }}
    
    @keyframes slideIn {{
        from {{ transform: translateX(-20px); opacity: 0; }}
        to {{ transform: translateX(0); opacity: 1; }}
    }}
    
    .slide-in {{
        animation: slideIn 0.5s ease-out;
    }}
    
    /* Pulse Animation for Important Elements */
    @keyframes pulse {{
        0%, 100% {{ transform: scale(1); }}
        50% {{ transform: scale(1.05); }}
    }}
    
    .pulse {{
        animation: pulse 2s infinite;
    }}
    
    /* ========== ADVANCED ANIMATIONS ========== */
    
    /* Bounce Animation */
    @keyframes bounce {{
        0%, 20%, 50%, 80%, 100% {{ transform: translateY(0); }}
        40% {{ transform: translateY(-10px); }}
        60% {{ transform: translateY(-5px); }}
    }}
    
    .bounce {{
        animation: bounce 1s ease;
    }}
    
    /* Shake Animation for Errors */
    @keyframes shake {{
        0%, 100% {{ transform: translateX(0); }}
        10%, 30%, 50%, 70%, 90% {{ transform: translateX(-5px); }}
        20%, 40%, 60%, 80% {{ transform: translateX(5px); }}
    }}
    
    .shake {{
        animation: shake 0.5s ease;
    }}
    
    /* Zoom In Animation */
    @keyframes zoomIn {{
        from {{ transform: scale(0.8); opacity: 0; }}
        to {{ transform: scale(1); opacity: 1; }}
    }}
    
    .zoom-in {{
        animation: zoomIn 0.5s ease-out;
    }}
    
    /* Rotate In Animation */
    @keyframes rotateIn {{
        from {{ transform: rotate(-200deg); opacity: 0; }}
        to {{ transform: rotate(0); opacity: 1; }}
    }}
    
    .rotate-in {{
        animation: rotateIn 0.6s ease-out;
    }}
    
    /* Flip Animation */
    @keyframes flip {{
        0% {{ transform: perspective(400px) rotateY(0); }}
        100% {{ transform: perspective(400px) rotateY(360deg); }}
    }}
    
    .flip {{
        animation: flip 0.6s ease;
    }}
    
    /* Glow Animation */
    @keyframes glow {{
        0%, 100% {{ box-shadow: 0 0 5px {PRIMARY_COLOR}40; }}
        50% {{ box-shadow: 0 0 20px {PRIMARY_COLOR}80, 0 0 30px {PRIMARY_COLOR}60; }}
    }}
    
    .glow {{
        animation: glow 2s infinite;
    }}
    
    /* Shimmer Loading Effect */
    @keyframes shimmer {{
        0% {{ background-position: -1000px 0; }}
        100% {{ background-position: 1000px 0; }}
    }}
    
    .shimmer {{
        background: linear-gradient(90deg, {SURFACE_COLOR} 0%, {PRIMARY_COLOR}20 50%, {SURFACE_COLOR} 100%);
        background-size: 1000px 100%;
        animation: shimmer 2s infinite;
    }}
    
    /* Progress Bar Animation */
    @keyframes progress {{
        0% {{ width: 0%; }}
        100% {{ width: 100%; }}
    }}
    
    .progress-bar {{
        height: 4px;
        background: {PRIMARY_COLOR};
        animation: progress 2s ease-out;
    }}
    
    /* Spinner Animation */
    @keyframes spin {{
        0% {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}
    
    .spinner {{
        border: 3px solid {SURFACE_COLOR};
        border-top: 3px solid {PRIMARY_COLOR};
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
        margin: 20px auto;
    }}
    
    /* Number Counter Animation */
    @keyframes countUp {{
        from {{ opacity: 0; transform: translateY(20px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    
    .count-up {{
        animation: countUp 0.8s ease-out;
    }}
    
    /* Success Checkmark Animation */
    @keyframes checkmark {{
        0% {{ stroke-dashoffset: 100; }}
        100% {{ stroke-dashoffset: 0; }}
    }}
    
    /* Button Ripple Effect */
    .btn-ripple {{
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease;
    }}
    
    .btn-ripple:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.15);
    }}
    
    .btn-ripple:active {{
        transform: translateY(0);
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }}
    
    /* Enhanced Card Hover */
    .card-enhanced {{
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        cursor: pointer;
    }}
    
    .card-enhanced:hover {{
        transform: translateY(-10px) scale(1.02);
        box-shadow: 0 20px 40px rgba(0,0,0,0.2);
    }}
    
    /* Loading Overlay */
    .loading-overlay {{
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0,0,0,0.7);
        display: flex;
        align-items: center;
        justify-content: center;
        z-index: 9999;
        animation: fadeIn 0.3s ease;
    }}
    
    /* Tooltip Animation */
    .tooltip {{
        position: relative;
        display: inline-block;
    }}
    
    .tooltip .tooltiptext {{
        visibility: hidden;
        background-color: {TEXT_COLOR};
        color: {BACKGROUND_COLOR};
        text-align: center;
        border-radius: 6px;
        padding: 8px 12px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        transform: translateX(-50%);
        opacity: 0;
        transition: opacity 0.3s, transform 0.3s;
        font-size: 0.85rem;
        white-space: nowrap;
    }}
    
    .tooltip:hover .tooltiptext {{
        visibility: visible;
        opacity: 1;
        transform: translateX(-50%) translateY(-5px);
    }}
    
    /* Gradient Animation */
    @keyframes gradientShift {{
        0% {{ background-position: 0% 50%; }}  
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    
    .gradient-animate {{
        background-size: 200% 200%;
        animation: gradientShift 3s ease infinite;
    }}

</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    # Professional Logo/Header
    st.markdown(f"""
        <div style='text-align: center; padding: 1.5rem 0 2rem 0; border-bottom: 2px solid {BORDER_COLOR};'>
            <div style='font-size: 3.5rem; margin-bottom: 0.5rem; animation: pulse 2s infinite;'>📈</div>
            <h2 style='color: {PRIMARY_COLOR}; margin: 0; font-weight: 700; font-size: 1.4rem;'>Forecasting</h2>
            <p style='color: {TEXT_SECONDARY}; font-size: 0.8rem; margin-top: 0.3rem; font-weight: 500;'>Professional Analytics Platform</p>
        </div>
        <style>
        @keyframes pulse {{
            0%, 100% {{ transform: scale(1); }}
            50% {{ transform: scale(1.05); }}
        }}
        </style>
    """, unsafe_allow_html=True)
    
    # Workflow Progress Indicator
    workflow_pages = ["Upload Data", "Data Preview", "Data Preparation", "Model Training", "Results Dashboard", "Export & Report"]
    
    # Calculate progress based on session state
    progress = 0
    if st.session_state.data is not None:
        progress = 1
    if st.session_state.metadata is not None:
        progress = 2
    if st.session_state.processed_data is not None:
        progress = 3
    if st.session_state.trained_models is not None:
        progress = 4
    if st.session_state.forecasts is not None:
        progress = 5
        
    progress_pct = (progress / 6) * 100
    
    st.markdown(f"""
    <div style='padding: 1rem; background: {SURFACE_COLOR}; border-radius: 12px; margin: 1rem 0; border: 1px solid {BORDER_COLOR};'>
        <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;'>
            <span style='font-size: 0.75rem; font-weight: 600; color: {TEXT_SECONDARY}; text-transform: uppercase; letter-spacing: 0.5px;'>Workflow Progress</span>
            <span style='font-size: 0.75rem; font-weight: 700; color: {PRIMARY_COLOR};'>{progress}/6</span>
        </div>
        <div style='background: {BACKGROUND_COLOR}; height: 10px; border-radius: 5px; overflow: hidden; box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);'>
            <div style='
                width: {progress_pct:.0f}%; 
                height: 100%; 
                background: linear-gradient(90deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});  
                transition: width 0.5s cubic-bezier(0.4, 0, 0.2, 1);
                box-shadow: 0 0 10px {PRIMARY_COLOR}60;
            '></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Theme Toggle with Icons
    st.markdown(f"<div class='nav-header' style='margin-top: 1rem;'>⚙️ APPEARANCE</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        theme_button_style = "primary" if st.session_state.theme == 'light' else "secondary"
        if st.button("☀️ Light", key="light_theme", use_container_width=True, type=theme_button_style):
            st.session_state.theme = 'light'
            st.rerun()
    with col2:
        theme_button_style = "primary" if st.session_state.theme == 'dark' else "secondary"
        if st.button("🌙 Dark", key="dark_theme", use_container_width=True, type=theme_button_style):
            st.session_state.theme = 'dark'
            st.rerun()
    
    # Navigation with Icons
    st.markdown(f"<div class='nav-header'>🧭 NAVIGATION</div>", unsafe_allow_html=True)
    
    pages_with_icons = {
        "Project Overview": "🏠",
        "Upload Data": "📁",
        "Data Preview": "👁️",
        "Data Preparation": "🔧",
        "Exploratory Analysis": "📊",
        "Model Training": "🤖",
        "Results Dashboard": "📈",
        "Export & Report": "📥",
        "About": "ℹ️",
        "Contact": "📧"
    }
    
    pages = list(pages_with_icons.keys())
    
    # Create navigation with icons - using custom HTML buttons
    for page in pages:
        icon = pages_with_icons[page]
        is_active = page == st.session_state.current_page
        
        button_style = f"""
            background: {'linear-gradient(135deg, ' + PRIMARY_COLOR + ' 0%, ' + SECONDARY_COLOR + ' 100%)' if is_active else 'transparent'};
            color: {'white' if is_active else TEXT_COLOR};
            border: {'none' if is_active else '1px solid ' + BORDER_COLOR};
            border-left: {'4px solid ' + PRIMARY_COLOR if is_active else '4px solid transparent'};
            font-weight: {600 if is_active else 500};
            box-shadow: {('0 4px 12px ' + PRIMARY_COLOR + '40') if is_active else 'none'};
        """
        
        if st.button(f"{icon}  {page}", key=f"nav_{page}", use_container_width=True):
            st.session_state.current_page = page
            st.rerun()
    
    # Fixed Footer with Copyright
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
    <div style='text-align: center; padding: 1rem 0; color: {TEXT_SECONDARY}; font-size: 0.85rem; line-height: 1.6;'>
        <div style='font-weight: 600; color: {PRIMARY_COLOR}; margin-bottom: 0.5rem;'>v2.0.0 | Professional Edition</div>
        <div style='margin-bottom: 0.3rem;'>&copy; 2025 Syed Tasawar Abbas</div>
        <div style='font-size: 0.8rem;'>All Rights Reserved</div>
        <div style='margin-top: 0.5rem;'>Made with &hearts; for Analytics Excellence</div>
    </div>
    """, unsafe_allow_html=True)

# Main Content Area
current_page = st.session_state.current_page

# ==================== PROJECT OVERVIEW ====================
if current_page == "Project Overview":
    # Premium Hero Section (Digital Lab Style)
    st.markdown(f"""
    <div class='fade-in' style='
        background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);
        padding: 4rem 2rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin-bottom: 3rem;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
    '>
        <h1 style='
            font-size: 3rem; 
            font-weight: 700; 
            margin-bottom: 1rem;
            animation: slideIn 0.8s ease-out;
            text-shadow: 0 2px 10px rgba(0,0,0,0.2);
        '>
            Transform Data into Strategic Insights
        </h1>
        <h2 style='
            font-size: 1.5rem; 
            font-weight: 300; 
            opacity: 0.95; 
            letter-spacing: 4px; 
            margin-bottom: 2rem;
            animation: slideIn 1s ease-out;
        '>
            PRECISION FORECASTING EXCELLENCE
        </h2>
        <p style='
            font-size: 1.2rem; 
            max-width: 700px; 
            margin: 0 auto 2rem auto; 
            line-height: 1.8;
            animation: fadeIn 1.2s ease-out;
            opacity: 0.95;
        '>
            Enterprise-grade forecasting platform combining advanced AI with intuitive design. 
            Trusted by data scientists for strategic decision-making excellence.
        </p>
        <div class='progress-bar' style='max-width: 200px; margin: 0 auto;'></div>
    </div>
    """, unsafe_allow_html=True)
    
    # Value Proposition
    st.markdown(f"""
    <div class='zoom-in' style='text-align: center; margin: 3rem 0;'>
        <h2 style='color: {PRIMARY_COLOR}; font-size: 2rem; margin-bottom: 1rem;'>Why Choose Our Platform?</h2>
        <p style='color: {TEXT_SECONDARY}; font-size: 1.1rem; max-width: 800px; margin: 0 auto;'>
            Every prediction, every insight, every visualization is crafted to elevate your analytics 
            and drive data-driven excellence.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Premium Service Cards (Digital Lab Style)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class='card card-enhanced zoom-in' style='
            animation-delay: 0.2s;
            border-left: 4px solid {PRIMARY_COLOR};
            background: linear-gradient(135deg, {PRIMARY_COLOR}05 0%, transparent 100%);
        '>
            <div style='font-size: 3.5rem; margin-bottom: 1.5rem; text-align: center;'>🎯</div>
            <h3 style='color: {PRIMARY_COLOR}; text-align: center; margin-bottom: 1rem;'>Intelligent Data Pipeline</h3>
            <p style='color: {TEXT_SECONDARY}; line-height: 1.8; text-align: center;'>
                Automated data processing with smart detection, cleaning, and transformation. 
                Your data, optimized for forecasting excellence.
            </p>
            <ul style='color: {TEXT_SECONDARY}; line-height: 1.8; margin-top: 1rem;'>
                <li>CSV/Excel import</li>
                <li>Automatic detection</li>
                <li>Smart cleaning</li>
                <li>Data transformation</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='card card-enhanced zoom-in' style='
            animation-delay: 0.4s;
            border-left: 4px solid {ERROR_COLOR};
            background: linear-gradient(135deg, {ACCENT_SECONDARY}05 0%, transparent 100%);
        '>
            <div style='font-size: 3.5rem; margin-bottom: 1.5rem; text-align: center;'>🤖</div>
            <h3 style='color: {ERROR_COLOR}; text-align: center; margin-bottom: 1rem;'>Advanced AI Forecasting</h3>
            <p style='color: {TEXT_SECONDARY}; line-height: 1.8; text-align: center;'>
                14+ state-of-the-art algorithms from classical to deep learning. 
                Precision forecasting for strategic decisions.
            </p>
            <ul style='color: {TEXT_SECONDARY}; line-height: 1.8; margin-top: 1rem;'>
                <li>14+ algorithms</li>
                <li>Classical methods</li>
                <li>Machine learning</li>
                <li>Advanced models</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class='card card-enhanced zoom-in' style='
            animation-delay: 0.6s;
            border-left: 4px solid {ACCENT_PRIMARY};
            background: linear-gradient(135deg, {SECONDARY_COLOR}05 0%, transparent 100%);
        '>
            <div style='font-size: 3.5rem; margin-bottom: 1.5rem; text-align: center;'>📊</div>
            <h3 style='color: {ACCENT_PRIMARY}; text-align: center; margin-bottom: 1rem;'>Strategic Insights Delivery</h3>
            <p style='color: {TEXT_SECONDARY}; line-height: 1.8; text-align: center;'>
                Interactive visualizations and professional reports for immediate action. 
                Export-ready insights at your fingertips.
            </p>
            <ul style='color: {TEXT_SECONDARY}; line-height: 1.8; margin-top: 1rem;'>
                <li>Interactive charts</li>
                <li>Model comparison</li>
                <li>Performance metrics</li>
                <li>PDF & CSV export</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Quality Badges (Digital Lab Inspired)
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='slide-in'>
        <h2 style='text-align: center; color: {PRIMARY_COLOR}; margin-bottom: 2rem;'>
            The Qualities That Make Us Excellence
        </h2>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    qualities = [
        ("⚡", "Lightning Fast", "Optimized algorithms deliver results in seconds"),
        ("🎯", "Precision Accuracy", "Industry-leading forecasting accuracy"),
        ("🔮", "Future-Proof", "Scalable solutions that grow with you"),
        ("💎", "Premium Quality", "Every detail crafted for excellence"),
        ("🤝", "Partnership", "Your success is our mission")
    ]
    
    for idx, (col, (icon, title, desc)) in enumerate(zip([col1, col2, col3, col4, col5], qualities)):
        with col:
            st.markdown(f"""
            <div class='fade-in' style='
                text-align: center; 
                padding: 1.5rem 0.5rem;
                animation-delay: {0.2 + idx * 0.1}s;
            '>
                <div style='font-size: 2.5rem; margin-bottom: 0.5rem;'>{icon}</div>
                <h4 style='color: {PRIMARY_COLOR}; margin-bottom: 0.5rem; font-size: 1rem;'>{title}</h4>
                <p style='color: {TEXT_SECONDARY}; font-size: 0.85rem; line-height: 1.4;'>{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Strategic Process - SIMPLE VERSION THAT RENDERS
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"<h2 style='text-align: center; color: {PRIMARY_COLOR}; margin-bottom: 2rem;'>Our Clear and Strategic Process</h2>", unsafe_allow_html=True)
    
    process_steps = [
        ("01", "Import", "Strategic data ingestion", PRIMARY_COLOR),
        ("02", "Assess", "Quality evaluation", ACCENT_SECONDARY),
        ("03", "Optimize", "Data enhancement", SECONDARY_COLOR),
        ("04", "Discover", "Pattern analysis", SECONDARY_COLOR),
        ("05", "Deploy", "Model training", ACCENT_SECONDARY),
        ("06", "Generate", "Insight creation", PRIMARY_COLOR),
        ("07", "Deliver", "Export results", ERROR_COLOR)
    ]
    
    # Use Streamlit columns
    col1, col2 = st.columns(2)
    
    for idx, (num, title, desc, color) in enumerate(process_steps):
        current_col = col1 if idx % 2 == 0 else col2
        
        with current_col:
            # Use simple HTML that DEFINITELY works
            st.markdown(f"""
<div style="background: linear-gradient(135deg, {color}20, {color}10); border-left: 4px solid {color}; border-radius: 12px; padding: 1.5rem; margin-bottom: 1rem;">
    <div style="background: {color}; color: white; font-size: 1.2rem; font-weight: bold; width: 45px; height: 45px; border-radius: 10px; display: inline-block; text-align: center; line-height: 45px; margin-bottom: 0.8rem;">{num}</div>
    <h3 style="color: {color}; margin: 0.5rem 0; font-size: 1.2rem;">{title}</h3>
    <p style="color: {TEXT_SECONDARY}; margin: 0; font-size: 0.9rem;">{desc}</p>
</div>
            """, unsafe_allow_html=True)
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Premium CTA Button
    col_space1, col_cta, col_space2 = st.columns([1, 2, 1])
    with col_cta:
        if st.button("🚀 Get Started Now", type="primary", use_container_width=True, key="premium_cta"):
            st.session_state.current_page = "Upload Data"
            st.rerun()

# ==================== UPLOAD DATA ====================
elif current_page == "Upload Data":
    # Premium Header
    st.markdown(f"""
    <div class='fade-in' style='
        background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {ACCENT_PRIMARY} 100%);
        padding: 3rem 2rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 15px 40px rgba(79, 172, 254, 0.3);
    '>
        <h1 style='font-size: 2.5rem; font-weight: 700; margin-bottom: 0.8rem; animation: slideIn 0.6s ease-out;'>
           Import Strategic Data
        </h1>
        <p style='font-size: 1.1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
            Upload your CSV or Excel files, or launch instantly with sample data
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Upload Options
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"""
        <div class='card card-enhanced zoom-in' style='animation-delay: 0.2s;'>
            <h3 style='color: {PRIMARY_COLOR}; margin-bottom: 1rem;'>📁 Upload Your Dataset</h3>
            <p style='color: {TEXT_SECONDARY}; margin-bottom: 1.5rem;'>Select a CSV or Excel file containing your time series data</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'xls'],
            help="Upload a CSV or Excel file with time series data",
            label_visibility="collapsed"
        )
    
    with col2:
        st.markdown(f"""
        <div class='card card-enhanced zoom-in glow' style='animation-delay: 0.4s; border: 2px solid {PRIMARY_COLOR};'>
            <h3 style='color: {PRIMARY_COLOR}; margin-bottom: 1rem;'>⚡ Quick Launch</h3>
            <p style='color: {TEXT_SECONDARY}; margin-bottom: 1.5rem;'>Start immediately with pre-loaded sample data</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 Load Sample Data", use_container_width=True, type="primary"):
            # Load sample data
            sample_path = "sample_sales_data.csv"
            if os.path.exists(sample_path):
                df = pd.read_csv(sample_path)
                st.session_state.data = df
                st.success("Sample data loaded successfully!")
                st.session_state.current_page = "Data Preview"
                st.rerun()
            else:
                st.error("Sample data file not found. Please upload your own data.")
    
    # Process uploaded file
    if uploaded_file is not None:
        df, message = etl.load_data(uploaded_file)
        
        if df is not None:
            st.success(message)
            st.session_state.data = df
            
            # Quick preview
            st.markdown("### Quick Preview")
            st.dataframe(df.head(5), use_container_width=True)
            
            # Next step button
            if st.button("Continue to Data Preview", type="primary"):
                st.session_state.current_page = "Data Preview"
                st.rerun()
        else:
            st.error(message)
    
    # File format help - PURE STREAMLIT COMPONENTS
    with st.expander("📋 Supported File Formats"):
        st.markdown("#### 📄 CSV Files (.csv)")
        st.write("• Comma-separated values")
        st.write("• UTF-8 or Latin-1 encoding")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("#### 📊 Excel Files (.xlsx, .xls)")
        st.write("• Microsoft Excel format")
        st.write("• First sheet will be imported")
        st.write("• All standard Excel formats supported")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("#### ✅ Data Requirements:")
        st.write("• At least **one date/time column** for temporal analysis")
        st.write("• At least **one numeric column** for forecasting target")
        st.write("• Minimum **10 rows** recommended (more is better)")
        st.write("• Clean, consistent date formats preferred")

# ==================== DATA PREVIEW ====================
elif current_page == "Data Preview":
    if st.session_state.data is None:
        st.warning("Please upload data first!")
        if st.button("Go to Upload"):
            st.session_state.current_page = "Upload Data"
            st.rerun()
    else:
        # Premium Header
        st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {ACCENT_SECONDARY} 0%, {ERROR_COLOR} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(240, 147, 251, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                Assess Data Quality
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Comprehensive overview of dataset structure, quality metrics, and statistical insights
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        df = st.session_state.data
        
        # Extract metadata
        metadata = etl.extract_metadata(df)
        st.session_state.metadata = metadata
        
        # Overview Metrics - Colorful KPI Cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class='kpi-card' style='background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%); min-height: 140px;'>
                <div class='kpi-label'>Total Rows</div>
                <div class='kpi-value'>{utils.format_number(metadata['rows'])}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class='kpi-card' style='background: linear-gradient(135deg, {ACCENT_SECONDARY} 0%, {ERROR_COLOR} 100%); min-height: 140px;'>
                <div class='kpi-label'>Total Columns</div>
                <div class='kpi-value'>{metadata['columns']}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class='kpi-card' style='background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {ACCENT_PRIMARY} 100%); min-height: 140px; display: flex; flex-direction: column; justify-content: center;'>
                <div class='kpi-label'>Memory Usage</div>
                <div class='kpi-value' style='font-size: 2rem;'>{metadata['memory_usage']}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            missing_pct = sum(metadata['missing_percentage'].values()) / len(metadata['missing_percentage'])
            st.markdown(f"""
            <div class='kpi-card' style='background: linear-gradient(135deg, {ACCENT_SECONDARY} 0%, {WARNING_COLOR} 100%); min-height: 140px;'>
                <div class='kpi-label'>Avg Missing %</div>
                <div class='kpi-value'>{missing_pct:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Tabs for different views
        tab1, tab2, tab3 = st.tabs(["Data Structure", "Data Quality", "Column Selection"])
        
        with tab1:
            st.markdown("### Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            st.markdown("### Column Information")
            col_info = pd.DataFrame({
                'Column': metadata['column_names'],
                'Data Type': [metadata['dtypes'][col] for col in metadata['column_names']],
                'Missing Values': [metadata['missing_values'][col] for col in metadata['column_names']],
                'Missing %': [f"{metadata['missing_percentage'][col]:.1f}%" for col in metadata['column_names']]
            })
            st.dataframe(col_info, use_container_width=True)
        
        with tab2:
            st.markdown("### Data Quality Assessment")
            
            total_missing = sum(metadata['missing_values'].values())
            if total_missing > 0:
                st.warning(f"Found {total_missing} missing values across all columns")
            else:
                st.success("No missing values detected")
            
            # Missing values chart
            if total_missing > 0:
                import plotly.graph_objects as go
                
                missing_data = pd.DataFrame({
                    'Column': metadata['column_names'],
                    'Missing': [metadata['missing_values'][col] for col in metadata['column_names']]
                })
                missing_data = missing_data[missing_data['Missing'] > 0].sort_values('Missing', ascending=True)
                
                fig = go.Figure(go.Bar(
                    x=missing_data['Missing'],
                    y=missing_data['Column'],
                    orientation='h',
                    marker_color=PRIMARY_COLOR
                ))
                
                fig.update_layout(
                    title="Missing Values by Column",
                    xaxis_title="Count",
                    yaxis_title="Column",
                    template='plotly_dark' if st.session_state.theme == 'dark' else 'plotly_white',
                    height=max(300, len(missing_data) * 40)
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.markdown("### Select Columns for Analysis")
            
            # Auto-detect columns
            datetime_col = etl.detect_datetime_column(df)
            target_col = etl.detect_target_column(df, exclude_cols=[datetime_col] if datetime_col else [])
            
            col1, col2 = st.columns(2)
            
            with col1:
                selected_datetime = st.selectbox(
                    "Date/Time Column",
                    options=df.columns.tolist(),
                    index=df.columns.tolist().index(datetime_col) if datetime_col else 0,
                    help="Select the column containing date/time values"
                )
                st.session_state.datetime_col = selected_datetime
            
            with col2:
                numeric_cols = utils.detect_numeric_columns(df)
                selected_target = st.selectbox(
                    "Target Column (to forecast)",
                    options=numeric_cols,
                    index=numeric_cols.index(target_col) if target_col in numeric_cols else 0,
                    help="Select the numeric column you want to forecast"
                )
                st.session_state.target_col = selected_target
            
            # Display frequency info
            if st.session_state.datetime_col:
                try:
                    df_temp = df.copy()
                    df_temp[st.session_state.datetime_col] = pd.to_datetime(df_temp[st.session_state.datetime_col])
                    freq = utils.infer_frequency(df_temp[st.session_state.datetime_col])
                    
                    freq_map = {'D': 'Daily', 'W': 'Weekly', 'M': 'Monthly', 'Y': 'Yearly', 'H': 'Hourly'}
                    freq_name = freq_map.get(freq, 'Unknown')
                    
                    st.info(f"Detected Frequency: **{freq_name}**")
                except:
                    st.warning("Could not detect frequency automatically")
        
        # Navigation buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Back to Upload", use_container_width=True):
                st.session_state.current_page = "Upload Data"
                st.rerun()
        with col2:
            if st.button("Continue to Preparation", type="primary", use_container_width=True):
                st.session_state.current_page = "Data Preparation"
                st.rerun()


# ==================== DATA PREPARATION ====================
elif current_page == "Data Preparation":
    if st.session_state.data is None:
        st.warning("Please upload data first!")
        if st.button("Go to Upload"):
            st.session_state.current_page = "Upload Data"
            st.rerun()
    else:
        # Premium Header  
        st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {SUCCESS_COLOR} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(67, 233, 123, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                Optimize Your Data
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Clean and transform your dataset for optimal forecasting performance
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        df = st.session_state.data.copy()
        datetime_col = st.session_state.datetime_col
        target_col = st.session_state.target_col
        
        tab1, tab2, tab3 = st.tabs(["Missing Values", "Outliers", "Finalize"])
        
        with tab1:
            st.markdown("### Handle Missing Values")
            
            missing_count = df[target_col].isnull().sum() if target_col else 0
            
            if missing_count > 0:
                st.warning(f"Found {missing_count} missing values in target column")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    method = st.selectbox(
                        "Select Method",
                        ['interpolate', 'ffill', 'bfill', 'mean', 'median', 'drop'],
                        help="Choose how to handle missing values"
                    )
                
                with col2:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("Apply", use_container_width=True, type="primary"):
                        df, message = etl.handle_missing_values(df, target_col, method)
                        st.session_state.data = df
                        st.success(message)
                        st.rerun()
            else:
                st.success("No missing values in target column")
        
        with tab2:
            st.markdown("### Detect Outliers")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                outlier_method = st.selectbox("Detection Method", ['iqr', 'zscore'])
            
            with col2:
                threshold = st.number_input(
                    "Threshold",
                    value=1.5 if outlier_method == 'iqr' else 3.0,
                    step=0.1
                )
            
            with col3:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Detect", use_container_width=True, type="primary"):
                    outliers, message = etl.detect_outliers(df, target_col, outlier_method, threshold)
                    st.info(message)
                    
                    if outliers.sum() > 0:
                        st.dataframe(df[outliers][[datetime_col, target_col]], use_container_width=True)
        
        with tab3:
            st.markdown("### Prepare for Forecasting")
            
            if st.button("Finalize Data Preparation", type="primary", use_container_width=True):
                df_prepared, message = etl.prepare_for_forecasting(df, datetime_col, target_col)
                st.session_state.processed_data = df_prepared
                st.success(message)
                st.dataframe(df_prepared.head(10), use_container_width=True)
        
        # Navigation
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Back to Preview", use_container_width=True):
                st.session_state.current_page = "Data Preview"
                st.rerun()
        with col2:
            if st.button("Continue to Analysis", type="primary", use_container_width=True):
                st.session_state.current_page = "Exploratory Analysis"
                st.rerun()

# ==================== EXPLORATORY ANALYSIS ====================
elif current_page == "Exploratory Analysis":
    if st.session_state.data is None:
        st.warning("Please upload data first!")
    else:
        # Premium Header
        st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {ACCENT_SECONDARY} 0%, {WARNING_COLOR} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(250, 112, 154, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                Discover Pattern Insights
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Visualize trends, patterns, and statistical characteristics in your time series
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        df = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.data
        datetime_col = st.session_state.datetime_col
        target_col = st.session_state.target_col
        
        # Time series plot
        st.markdown("### Time Series Visualization")
        
        import plotly.graph_objects as go
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(df[datetime_col]),
            y=df[target_col],
            mode='lines',
            name=target_col,
            line=dict(color=CHART_LINE_COLOR, width=3)  # Thicker, theme-aware line
        ))
        
        fig.update_layout(
            title=dict(
                text=f"{target_col} Over Time",
                font=dict(size=24, color=TEXT_COLOR, family="Inter, sans-serif", weight=700),
                x=0.5,
                xanchor='center'
            ),
            xaxis=dict(
                title=dict(text="Date", font=dict(size=16, color=TEXT_COLOR, family="Inter", weight=600)),
                tickfont=dict(size=12, color=TEXT_COLOR),
                showgrid=True,
                gridwidth=1,
                gridcolor='#E5E7EB' if st.session_state.theme == 'light' else '#374151'
            ),
            yaxis=dict(
                title=dict(text=target_col, font=dict(size=16, color=TEXT_COLOR, family="Inter", weight=600)),
                tickfont=dict(size=12, color=TEXT_COLOR),
                showgrid=True,
                gridwidth=1,
                gridcolor='#E5E7EB' if st.session_state.theme == 'light' else '#374151'
            ),
            template='plotly_white' if st.session_state.theme == 'light' else 'plotly_dark',
            height=500,
            plot_bgcolor=CHART_BG_COLOR,
            paper_bgcolor=SURFACE_COLOR,
            font=dict(family="Inter, sans-serif", color=TEXT_COLOR)
        )
        
        st.plotly_chart(fig, use_container_width=True, key="timeseries_chart")
        
        # Download Chart Buttons
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            # Export as PNG - lazy loaded
            img_bytes = export_chart_to_image(fig, "png", 1200, 600)
            if img_bytes:
                st.download_button(
                    label="📥 Download PNG",
                    data=img_bytes,
                    file_name="timeseries_chart.png",
                    mime="image/png",
                    use_container_width=True
                )
        with col2:
            # Export as JPG - lazy loaded
            img_bytes_jpg = export_chart_to_image(fig, "jpg", 1200, 600)
            if img_bytes_jpg:
                st.download_button(
                    label="📥 Download JPG",
                    data=img_bytes_jpg,
                    file_name="timeseries_chart.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean", f"{df[target_col].mean():.2f}")
        with col2:
            st.metric("Median", f"{df[target_col].median():.2f}")
        with col3:
            st.metric("Std Dev", f"{df[target_col].std():.2f}")
        with col4:
            st.metric("Range", f"{df[target_col].max() - df[target_col].min():.2f}")
        
        # Navigation
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Back to Preparation", use_container_width=True):
                st.session_state.current_page = "Data Preparation"
                st.rerun()
        with col2:
            if st.button("Continue to Model Training", type="primary", use_container_width=True):
                st.session_state.current_page = "Model Training"
                st.rerun()

# ==================== MODEL TRAINING ====================
elif current_page == "Model Training":
    if st.session_state.data is None:
        st.warning("Please upload data first!")
    else:
        # Premium Header
        st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(4, 120, 87, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                Deploy AI Forecasting
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Select and train advanced algorithms for precision forecasting
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        df = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.data
        datetime_col = st.session_state.datetime_col
        target_col = st.session_state.target_col
        
        # Prepare data
        df_prepared, _ = etl.prepare_for_forecasting(df, datetime_col, target_col)
        
        # Train-test split
        st.markdown("### Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
        
        with col2:
            forecast_steps = st.number_input("Forecast Horizon (steps)", min_value=1, max_value=365, value=30)
        
        train_df, test_df = forecasting.train_test_split_timeseries(df_prepared, test_size)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Training Samples", len(train_df))
        with col2:
            st.metric("Testing Samples", len(test_df))
        
        # Model selection
        st.markdown("### Select Models")
        
        available_models = forecasting.get_available_models(len(train_df), seasonal_period=7)
        
        selected_models = []
        
        for category, models in available_models.items():
            with st.expander(f"{category} Models ({len(models)} available)"):
                for model in models:
                    if st.checkbox(model.get_name(), key=f"model_{model.get_name()}"):
                        selected_models.append(model)
        
        # Train models
        if st.button("Train Selected Models", type="primary", use_container_width=True):
            if len(selected_models) == 0:
                st.error("Please select at least one model!")
            else:
                with st.spinner("Training models..."):
                    # Train models
                    results = forecasting.train_all_models(train_df, datetime_col, target_col, selected_models)
                    st.session_state.trained_models = results
                    
                    # Generate forecasts
                    last_date = pd.to_datetime(train_df[datetime_col].iloc[-1])
                    forecasts = forecasting.generate_forecasts(results, len(test_df), last_date, freq='D')
                    st.session_state.forecasts = forecasts
                    
                    # Count successful models
                    success_count = sum(1 for r in results.values() if r['status'] == 'success')
                    
                    st.success(f"Successfully trained {success_count}/{len(selected_models)} models!")
                    
                    # Auto-navigate to results
                    st.session_state.current_page = "Results Dashboard"
                    st.rerun()

# ==================== RESULTS DASHBOARD ====================
elif current_page == "Results Dashboard":
    if st.session_state.trained_models is None:
        st.warning("Please train models first!")
    else:
        # Premium Header
        st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {ACCENT_PRIMARY} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(79, 172, 254, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                Generate Strategic Insights
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Comprehensive performance analysis and forecast visualization
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        trained_models = st.session_state.trained_models
        forecasts = st.session_state.forecasts
        df = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.data
        datetime_col = st.session_state.datetime_col
        target_col = st.session_state.target_col
        
        # Prepare data
        df_prepared, _ = etl.prepare_for_forecasting(df, datetime_col, target_col)
        test_size = 0.2
        train_df, test_df = forecasting.train_test_split_timeseries(df_prepared, test_size)
        
        # Get successful models
        successful_models = [name for name, r in trained_models.items() if r['status'] == 'success']
        
        # Evaluate models
        comparison_df = evaluation.evaluate_models(test_df, forecasts, target_col, successful_models)
        
        if len(comparison_df) > 0:
            # Best model
            best_model = evaluation.get_best_model(comparison_df, 'RMSE')
            
            st.success(f"Best Model: **{best_model}**")
            
            # Metrics comparison
            st.markdown("### Model Performance Comparison")
            
            ranked_df = evaluation.rank_models(comparison_df, 'RMSE')
            st.dataframe(ranked_df.style.highlight_min(subset=['MAE', 'RMSE', 'MAPE'], color='lightgreen')
                        .highlight_max(subset=['R²'], color='lightgreen'), use_container_width=True)
            
            # Visualizations
            tab1, tab2 = st.tabs(["All Forecasts", "Model Comparison"])
            
            with tab1:
                fig = evaluation.plot_all_forecasts(test_df, forecasts, datetime_col, target_col, successful_models)
                st.plotly_chart(fig, use_container_width=True, key="all_forecasts")
                
                # Download buttons for All Forecasts
                col_dl1, col_dl2, col_dl3 = st.columns([1, 1, 2])
                with col_dl1:
                    img_bytes = export_chart_to_image(fig, "png", 1400, 700)
                    if img_bytes:
                        st.download_button(
                            label="📥 Download PNG",
                            data=img_bytes,
                            file_name="all_forecasts.png",
                            mime="image/png",
                            use_container_width=True
                        )
                with col_dl2:
                    img_bytes_jpg = export_chart_to_image(fig, "jpg", 1400, 700)
                    if img_bytes_jpg:
                        st.download_button(
                            label="📥 Download JPG",
                            data=img_bytes_jpg,
                            file_name="all_forecasts.jpg",
                            mime="image/jpeg",
                            use_container_width=True
                        )
            
            with tab2:
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_rmse = evaluation.plot_model_comparison(comparison_df, 'RMSE')
                    st.plotly_chart(fig_rmse, use_container_width=True, key="rmse_chart")
                    
                    # Download buttons
                    col_d1, col_d2 = st.columns(2)
                    with col_d1:
                        img_bytes = export_chart_to_image(fig_rmse, "png", 800, 600)
                        if img_bytes:
                            st.download_button(
                                label="📥 PNG",
                                data=img_bytes,
                                file_name="rmse_comparison.png",
                                mime="image/png",
                                use_container_width=True
                            )
                    with col_d2:
                        img_bytes_jpg = export_chart_to_image(fig_rmse, "jpg", 800, 600)
                        if img_bytes_jpg:
                            st.download_button(
                                label="📥 JPG",
                                data=img_bytes_jpg,
                                file_name="rmse_comparison.jpg",
                                mime="image/jpeg",
                                use_container_width=True
                            )
                
                with col2:
                    fig_mape = evaluation.plot_model_comparison(comparison_df, 'MAPE')
                    st.plotly_chart(fig_mape, use_container_width=True, key="mape_chart")
                    
                    # Download buttons
                    col_d3, col_d4 = st.columns(2)
                    with col_d3:
                        img_bytes = export_chart_to_image(fig_mape, "png", 800, 600)
                        if img_bytes:
                            st.download_button(
                                label="📥 PNG",
                                data=img_bytes,
                                file_name="mape_comparison.png",
                                mime="image/png",
                                use_container_width=True
                            )
                    with col_d4:
                        img_bytes_jpg = export_chart_to_image(fig_mape, "jpg", 800, 600)
                        if img_bytes_jpg:
                            st.download_button(
                                label="📥 JPG",
                                data=img_bytes_jpg,
                                file_name="mape_comparison.jpg",
                                mime="image/jpeg",
                                use_container_width=True
                            )
            
            # Navigation
            if st.button("Continue to Export", type="primary", use_container_width=True):
                st.session_state.current_page = "Export & Report"
                st.rerun()

# ==================== EXPORT & REPORT ====================
elif current_page == "Export & Report":
    if st.session_state.trained_models is None:
        st.warning("Please train models first!")
    else:
        # Premium Header
        st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {ACCENT_SECONDARY} 0%, {ERROR_COLOR} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(240, 147, 251, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                Deliver Professional Reports
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Export forecasts, metrics, and comprehensive PDF analysis reports
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        forecasts = st.session_state.forecasts
        trained_models = st.session_state.trained_models
        df = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.data
        datetime_col = st.session_state.datetime_col
        target_col = st.session_state.target_col
        
        # Prepare comparison data
        df_prepared, _ = etl.prepare_for_forecasting(df, datetime_col, target_col)
        test_size = 0.2
        train_df, test_df = forecasting.train_test_split_timeseries(df_prepared, test_size)
        successful_models = [name for name, r in trained_models.items() if r['status'] == 'success']
        comparison_df = evaluation.evaluate_models(test_df, forecasts, target_col, successful_models)
        
        st.markdown("### Download Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<div class='card-header'>Forecasts</div>", unsafe_allow_html=True)
            csv_forecasts = forecasts.to_csv(index=False)
            st.download_button(
                "Download Forecasts (CSV)",
                csv_forecasts,
                "forecasts.csv",
                "text/csv",
                use_container_width=True
            )
        
        with col2:
            st.markdown("<div class='card-header'>Performance Metrics</div>", unsafe_allow_html=True)
            csv_metrics = comparison_df.to_csv(index=False)
            st.download_button(
                "Download Metrics (CSV)",
                csv_metrics,
                "model_metrics.csv",
                "text/csv",
                use_container_width=True
            )
        
        # Add PDF Download Option
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='card-header'>Analysis Report</div>", unsafe_allow_html=True)
        
        # Calculate variables needed for PDF
        best_model = evaluation.get_best_model(comparison_df, 'RMSE')
        best_metrics = comparison_df[comparison_df['Model'] == best_model].iloc[0]
        ranked_df = evaluation.rank_models(comparison_df, 'RMSE')
        
        if st.button("Generate PDF Report", type="primary", use_container_width=True):
            try:
                from reportlab.lib.pagesizes import letter, A4
                from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib.units import inch
                from reportlab.lib import colors
                from io import BytesIO
                
                # Create PDF in memory
                buffer = BytesIO()
                doc = SimpleDocTemplate(buffer, pagesize=A4)
                elements = []
                styles = getSampleStyleSheet()
                
                # Title
                title_style = ParagraphStyle(
                    'CustomTitle',
                    parent=styles['Heading1'],
                    fontSize=24,
                    textColor=colors.HexColor('#2196F3'),
                    spaceAfter=30
                )
                elements.append(Paragraph("Forecasting Analysis Report", title_style))
                elements.append(Spacer(1, 12))
                
                # Summary Section
                elements.append(Paragraph("Executive Summary", styles['Heading2']))
                summary_text = f"""
                This report presents comprehensive forecasting analysis results for the provided time series data.
                A total of {len(successful_models)} models were trained and evaluated.
                The best performing model is <b>{best_model}</b> based on RMSE metric.
                """
                elements.append(Paragraph(summary_text, styles['BodyText']))
                elements.append(Spacer(1, 20))
                
                # Model Comparison Table
                elements.append(Paragraph("Model Performance Comparison", styles['Heading2']))
                elements.append(Spacer(1, 12))
                
                # Prepare table data
                table_data = [['Rank', 'Model', 'MAE', 'RMSE', 'MAPE (%)', 'R²']]
                for idx, row in ranked_df.iterrows():
                    table_data.append([
                        str(row['Rank']),
                        str(row['Model']),
                        f"{row['MAE']:.4f}",
                        f"{row['RMSE']:.4f}",
                        f"{row['MAPE']:.2f}",
                        f"{row['R²']:.4f}"
                    ])
               
                # Create table
                t = Table(table_data)
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2196F3')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                elements.append(t)
                elements.append(Spacer(1, 20))
                
                # Best Model Details
                elements.append(Paragraph("Best Model Analysis", styles['Heading2']))
                best_text = f"""
                <b>Model:</b> {best_model}<br/>
                <b>MAE:</b> {best_metrics['MAE']:.4f}<br/>
                <b>RMSE:</b> {best_metrics['RMSE']:.4f}<br/>
                <b>MAPE:</b> {best_metrics['MAPE']:.2f}%<br/>
                <b>R²:</b> {best_metrics['R²']:.4f}<br/><br/>
                
                <b>Interpretation:</b> This model achieved the lowest prediction error on the test set,
                making it the most reliable for forecasting your time series data. The RMSE value indicates
                the average deviation from actual values.
                """
                elements.append(Paragraph(best_text, styles['BodyText']))
                
                # Dataset Information
                elements.append(Spacer(1, 20))
                elements.append(Paragraph("Dataset Information", styles['Heading2']))
                dataset_text = f"""
                <b>Total Rows:</b> {len(df)}<br/>
                <b>Training Samples:</b> {len(train_df)}<br/>
                <b>Testing Samples:</b> {len(test_df)}<br/>
                <b>Forecast Horizon:</b> {len(forecasts)} steps<br/>
                """
                elements.append(Paragraph(dataset_text, styles['BodyText']))
                
                # Build PDF
                doc.build(elements)
                
                # Get PDF data
                pdf_data = buffer.getvalue()
                buffer.close()
                
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_data,
                    file_name="forecasting_analysis_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
                st.success("PDF report generated successfully!")
                
            except Exception as e:
                st.error(f"Error generating PDF: {str(e)}")
        
        # Summary
        st.markdown("### Summary")
        
        best_model = evaluation.get_best_model(comparison_df, 'RMSE')
        
        st.markdown(f"""
        <div class='card'>
            <p><strong>Best Performing Model:</strong> {best_model}</p>
            <p><strong>Total Models Trained:</strong> {len(successful_models)}</p>
            <p><strong>Dataset Size:</strong> {len(df)} rows</p>
            <p><strong>Forecast Horizon:</strong> {len(forecasts)} steps</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Start over button
        if st.button("Start New Analysis", use_container_width=True):
            # Clear session state
            st.session_state.data = None
            st.session_state.processed_data = None
            st.session_state.trained_models = None
            st.session_state.forecasts = None
            st.session_state.current_page = "Project Overview"
            st.rerun()

# ==================== ABOUT PAGE ====================
elif current_page == "About":
    # Premium header
    st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {SUCCESS_COLOR} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(67, 233, 123, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                About This Dashboard
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Professional forecasting system with intelligent automation and advanced analytics
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Dashboard Overview
    st.markdown("### Dashboard Overview")
    
    st.markdown(f"""
    <div class='card card-enhanced'>
        <p style='color: {TEXT_SECONDARY}; line-height: 1.8; font-size: 1.05rem;'>
            This forecasting dashboard is a comprehensive, production-ready data product designed to demonstrate  
            expertise in time series analysis, machine learning, and modern web development. Built with Python and 
            Streamlit, it provides an end-to-end workflow for time series forecasting from data import to 
            professional report generation.
        </p>
        <p style='color: {TEXT_SECONDARY}; line-height: 1.8; font-size: 1.05rem; margin-top: 1rem;'>
            The platform combines advanced statistical methods with machine learning algorithms, offering users 
            a powerful yet intuitive interface for analyzing trends, patterns, and making data-driven forecasts. 
            With support for 14+ algorithms and automatic model selection, it delivers professional-grade results 
            with minimal manual intervention.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Dashboard Info
    st.markdown("### Dashboard Specifications")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class='kpi-card card-enhanced' style='background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);'>
            <div class='kpi-label'>Version</div>
            <div class='kpi-value'>2.0.0</div>
            <div style='font-size: 0.85rem; margin-top: 0.5rem;'>Latest Release</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='kpi-card card-enhanced' style='background: linear-gradient(135deg, {ACCENT_SECONDARY} 0%, {ERROR_COLOR} 100%);'>
            <div class='kpi-label'>Models</div>
            <div class='kpi-value'>14+</div>
            <div style='font-size: 0.85rem; margin-top: 0.5rem;'>Algorithms</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class='kpi-card card-enhanced' style='background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {ACCENT_PRIMARY} 100%);'>
            <div class='kpi-label'>Framework</div>
            <div class='kpi-value'>Python</div>
            <div style='font-size: 0.85rem; margin-top: 0.5rem;'>Streamlit</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Key Features
    st.markdown("### Key Features & Capabilities")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class='card card-enhanced'>
            <h4 style='color: {PRIMARY_COLOR};'>📊 Data Processing</h4>
            <ul style='color: {TEXT_SECONDARY}; line-height: 1.8;'>
                <li>Automatic data type detection</li>
                <li>Smart column identification</li>
                <li>Multiple cleaning methods</li>
                <li>Outlier detection (IQR & Z-score)</li>
                <li>Frequency resampling</li>
                <li>Feature engineering</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='card card-enhanced'>
            <h4 style='color: {PRIMARY_COLOR};'>🤖 Forecasting Models</h4>
            <ul style='color: {TEXT_SECONDARY}; line-height: 1.8;'>
                <li>Classical: Naive, MA, SES, Holt, Holt-Winters</li>
                <li>Statistical: ARIMA, SARIMA</li>
                <li>Machine Learning: Linear, Ridge, Lasso, RF, XGBoost</li>
                <li>Advanced: Facebook Prophet</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Additional Features
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class='card card-enhanced'>
            <h4 style='color: {PRIMARY_COLOR};'>📈 Analysis & Visualization</h4>
            <ul style='color: {TEXT_SECONDARY}; line-height: 1.8;'>
                <li>Interactive Plotly charts</li>
                <li>Time series visualizations</li>
                <li>Model performance comparison</li>
                <li>Statistical metrics dashboard</li>
                <li>Download charts (PNG/JPG)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='card card-enhanced'>
            <h4 style='color: {PRIMARY_COLOR};'>💾 Export & Reporting</h4>
            <ul style='color: {TEXT_SECONDARY}; line-height: 1.8;'>
                <li>CSV forecast export</li>
                <li>PDF report generation</li>
                <li>Performance metrics export</li>
                <li>Chart image downloads</li>
                <li>Professional formatting</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Project Highlights
    st.markdown("### Project Highlights")
    
    highlights = [
        ("🎯", "14+ Forecasting Algorithms", "From classical methods to advanced machine learning"),
        ("⚡", "Automated Pipeline", "Complete ETL with data cleaning and transformation"),
        ("📊", "Interactive Visualizations", "Real-time charts with Plotly integration"),
        ("🎨", "Professional UI/UX", "Modern design with light/dark themes"),
        ("🤖", "Automatic Model Selection", "Intelligent comparison and ranking"),
        ("📥", "Multi-Format Export", "CSV, PDF, and image downloads")
    ]
    
    for icon, title, desc in highlights:
        st.markdown(f"""
        <div class='fade-in' style='
            padding: 1rem;
            margin: 0.5rem 0;
            background: {SURFACE_COLOR};
            border-radius: 8px;
            border-left: 4px solid {PRIMARY_COLOR};
            transition: transform 0.3s ease;
        ' onmouseover='this.style.transform=\"translateX(10px)\"' onmouseout='this.style.transform=\"translateX(0)\"'>
            <span style='font-size: 1.5rem; margin-right: 1rem;'>{icon}</span>
            <strong style='color: {PRIMARY_COLOR};'>{title}:</strong> 
            <span style='color: {TEXT_SECONDARY};'>{desc}</span>
        </div>
        """, unsafe_allow_html=True)
    
    # Technical Stack
    st.markdown("### Technical Stack")
    
    tech_stack = {
        "Frontend": ["Streamlit", "HTML/CSS", "JavaScript"],
        "Data Processing": ["Pandas", "NumPy"],
        "Visualization": ["Plotly", "Matplotlib"],
        "Machine Learning": ["Scikit-learn", "XGBoost", "Prophet", "Statsmodels"]
    }
    
    col1, col2 = st.columns(2)
    
    idx = 0
    for category, technologies in tech_stack.items():
        with [col1, col2][idx % 2]:
            tech_html = f"<div class='card card-enhanced'><h4 style='color: {PRIMARY_COLOR};'>{category}</h4><div style='display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem;'>"
            for tech in technologies:
                tech_html += f"<span style='background: {PRIMARY_COLOR}20; color: {PRIMARY_COLOR}; padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.85rem;'>{tech}</span>"
            tech_html += "</div></div>"
            st.markdown(tech_html, unsafe_allow_html=True)
        idx += 1
    
    # Developer Note
    st.markdown("### Developer Note")
    
    st.markdown(f"""
    <div class='card card-enhanced' style='background: linear-gradient(135deg, {PRIMARY_COLOR}10 0%, {SECONDARY_COLOR}10 100%); border-left: 4px solid {PRIMARY_COLOR};'>
        <p style='color: {TEXT_SECONDARY}; line-height: 1.8; font-size: 1.05rem;'>
            This dashboard represents a comprehensive solution for time series forecasting, built with attention 
            to detail and professional development practices. It showcases expertise in data science, machine learning, 
            and modern web application development. The platform is designed to be both powerful for advanced users 
            and accessible for those new to forecasting analytics.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Automatic Analysis
    if st.session_state.trained_models is not None:
        st.markdown("### Automatic Analysis Results")
        
        trained_models = st.session_state.trained_models
        df = st.session_state.processed_data if st.session_state.processed_data is not None else st.session_state.data
        datetime_col = st.session_state.datetime_col
        target_col = st.session_state.target_col
        
        # Prepare comparison data
        df_prepared, _ = etl.prepare_for_forecasting(df, datetime_col, target_col)
        test_size = 0.2
        train_df, test_df = forecasting.train_test_split_timeseries(df_prepared, test_size)
        successful_models = [name for name, r in trained_models.items() if r['status'] == 'success']
        comparison_df = evaluation.evaluate_models(test_df, st.session_state.forecasts, target_col, successful_models)
        
        if len(comparison_df) > 0:
            best_model = evaluation.get_best_model(comparison_df, 'RMSE')
            best_metrics = comparison_df[comparison_df['Model'] == best_model].iloc[0]
            
            st.markdown(f"""
            <div class='card' style='background: linear-gradient(135deg, {PRIMARY_COLOR}15 0%, {SECONDARY_COLOR}15 100%); border-left: 4px solid {PRIMARY_COLOR};'>
                <h4>🏆 Best Model: {best_model}</h4>
                <p style='color: {TEXT_SECONDARY}; line-height: 1.8;'>
                    <strong>Why it's the best:</strong><br>
                    • Lowest RMSE: {best_metrics['RMSE']:.4f} (Root Mean Squared Error)<br>
                    • MAE: {best_metrics['MAE']:.4f} (Mean Absolute Error)<br>
                    • MAPE: {best_metrics['MAPE']:.2f}% (Mean Absolute Percentage Error)<br>
                    • R²: {best_metrics['R²']:.4f} (Coefficient of Determination)
                </p>
                <p style='color: {TEXT_SECONDARY}; margin-top: 1rem;'>
                    <strong>Interpretation:</strong><br>
                    This model achieved the lowest prediction error on the test set, making it the most reliable 
                    for forecasting your time series data. The RMSE value indicates the average deviation from 
                    actual values, while the R² score shows how well the model explains the variance in your data.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Model ranking
            st.markdown("#### Model Performance Ranking")
            ranked_df = evaluation.rank_models(comparison_df, 'RMSE')
            st.dataframe(ranked_df, use_container_width=True)
    
    # Technology Stack
    st.markdown("### Technology Stack")
    
    st.markdown(f"""
    <div class='card'>
        <div style='display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem;'>
            <div>
                <strong>Core Framework:</strong><br>
                <span style='color: {TEXT_SECONDARY};'>Streamlit 1.28+</span>
            </div>
            <div>
                <strong>Data Processing:</strong><br>
                <span style='color: {TEXT_SECONDARY};'>Pandas, NumPy</span>
            </div>
            <div>
                <strong>Machine Learning:</strong><br>
                <span style='color: {TEXT_SECONDARY};'>Scikit-learn, XGBoost</span>
            </div>
            <div>
                <strong>Statistical Models:</strong><br>
                <span style='color: {TEXT_SECONDARY};'>Statsmodels, Prophet</span>
            </div>
            <div>
                <strong>Visualization:</strong><br>
                <span style='color: {TEXT_SECONDARY};'>Plotly</span>
            </div>
            <div>
                <strong>File Support:</strong><br>
                <span style='color: {TEXT_SECONDARY};'>CSV, Excel (openpyxl)</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==================== CONTACT PAGE ====================
elif current_page == "Contact":
    st.markdown(f"""
        <div class='fade-in' style='
            background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);
            padding: 2.5rem 2rem;
            border-radius: 20px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 15px 40px rgba(4, 120, 87, 0.3);
        '>
            <h1 style='font-size: 2.2rem; font-weight: 700; margin-bottom: 0.6rem; animation: slideIn 0.6s ease-out;'>
                Contact Information
            </h1>
            <p style='font-size: 1rem; opacity: 0.95; animation: fadeIn 0.9s ease-out;'>
                Get in touch with the developer - Syed Tasawar Abbas
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Profile Section
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Display profile image
        import os
        if os.path.exists("t4.png"):
            st.image("t4.png", width=250)
        else:
            st.markdown(f"""
            <div class='card' style='text-align: center;'>
                <div style='width: 200px; height: 200px; border-radius: 50%; background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%); 
                            margin: 0 auto 1rem auto; display: flex; align-items: center; justify-content: center; font-size: 4rem; color: white;'>
                    STA
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class='card card-enhanced' style='text-align: center; margin-top: 1rem;'>
            <h2 style='margin: 0; color: {PRIMARY_COLOR};'>Syed Tasawar Abbas</h2>
            <p style='color: {TEXT_SECONDARY}; margin-top: 0.5rem; font-size: 1.1rem;'>Data Scientist & ML Engineer</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### Professional Profile")
        st.markdown(f"""
        <div class='card card-enhanced'>
            <p style='color: {TEXT_SECONDARY}; line-height: 1.8; font-size: 1.05rem;'>
                Data Scientist and Machine Learning Engineer with expertise in time series forecasting, 
                statistical modeling, and building production-grade data products. Proficient in Python, R, 
                and modern web frameworks for creating interactive dashboards and analytical tools.
            </p>
            <p style='color: {TEXT_SECONDARY}; line-height: 1.8; font-size: 1.05rem; margin-top: 1rem;'>
                Passionate about transforming complex data into actionable insights through advanced analytics,
                machine learning, and intuitive visualizations. Experienced in end-to-end data science workflows
                from data acquisition to model deployment.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### Core Competencies")
        
        # Enhanced skills display
        skills = [
            "Python Programming", "R Programming", "Machine Learning", "Time Series Analysis", 
            "Statistical Modeling", "Data Visualization", "Streamlit Development", 
            "Shiny Apps", "Deep Learning", "Natural Language Processing",
            "Scikit-learn", "XGBoost", "Prophet", "Plotly", "Pandas"
        ]
        
        skill_html = "<div style='display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem;'>"
        for skill in skills:
            skill_html += f"<span style='background: {PRIMARY_COLOR}25; color: {PRIMARY_COLOR}; padding: 0.6rem 1.2rem; border-radius: 25px; font-size: 0.9rem; font-weight: 500; transition: all 0.3s ease;' onmouseover='this.style.background=\"{PRIMARY_COLOR}\"; this.style.color=\"white\"' onmouseout='this.style.background=\"{PRIMARY_COLOR}25\"; this.style.color=\"{PRIMARY_COLOR}\"'>{skill}</span>"
        skill_html += "</div>"
        
        st.markdown(skill_html, unsafe_allow_html=True)
    
    # Contact Details
    st.markdown("### Contact Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class='kpi-card card-enhanced' style='background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);'>
            <div style='font-size: 3rem; margin-bottom: 0.5rem;'>📧</div>
            <div class='kpi-label'>Email</div>
            <div style='font-size: 0.9rem; margin-top: 0.5rem; word-break: break-all;'>syedtasawarabbas@gmail.com</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='kpi-card card-enhanced' style='background: linear-gradient(135deg, {ACCENT_SECONDARY} 0%, {ERROR_COLOR} 100%);'>
            <div style='font-size: 3rem; margin-bottom: 0.5rem;'>💼</div>
            <div class='kpi-label'>LinkedIn</div>
            <div style='font-size: 0.9rem; margin-top: 0.5rem;'>linkedin.com/in/syedtasawarabbas</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class='kpi-card card-enhanced' style='background: linear-gradient(135deg, {SECONDARY_COLOR} 0%, {ACCENT_PRIMARY} 100%);'>
            <div style='font-size: 3rem; margin-bottom: 0.5rem;'>🐙</div>
            <div class='kpi-label'>GitHub</div>
            <div style='font-size: 0.9rem; margin-top: 0.5rem;'>github.com/syedtasawarabbas</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Education & Experience (New section)
    st.markdown("### Education & Experience")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class='card card-enhanced'>
            <h4 style='color: {PRIMARY_COLOR};'>🎓 Education</h4>
            <p style='color: {TEXT_SECONDARY}; line-height: 1.8;'>
                <strong>Data Science & Analytics</strong><br>
                Focus on Machine Learning, Statistical Modeling, and Time Series Analysis
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='card card-enhanced'>
            <h4 style='color: {PRIMARY_COLOR};'>💼 Experience</h4>
            <p style='color: {TEXT_SECONDARY}; line-height: 1.8;'>
                <strong>Data Science Projects</strong><br>
                Forecasting, Predictive Modeling, Dashboard Development, ML Pipelines
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Collaboration & Feedback
    st.markdown("### Let's Connect")
    
    st.markdown(f"""
    <div class='card card-enhanced' style='background: linear-gradient(135deg, {PRIMARY_COLOR}10 0%, {SECONDARY_COLOR}10 100%); border-left: 4px solid {PRIMARY_COLOR};'>
        <p style='color: {TEXT_SECONDARY}; line-height: 1.8; font-size: 1.05rem;'>
            Interested in collaboration, have feedback, or want to discuss data science projects? 
            Feel free to reach out via email or LinkedIn. I'm always open to exploring new opportunities, 
            discussing forecasting methodologies, or sharing insights on machine learning and data analytics.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Call to Action
    if st.button("🏠 Back to Dashboard", type="primary", use_container_width=True):
        st.session_state.current_page = "Project Overview"
        st.rerun()

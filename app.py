import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from video_processing import extract_frames
from yolo_detector import YOLODetector
from disease_classifier import DiseaseClassifier
from pesticide_recommender import get_treatment

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# =========================================================
# CUSTOM PREMIUM CSS – Improved layout, sizing, typography
# =========================================================
st.markdown("""
<style>
/* ----- Main container: max-width + centering ----- */
.main .block-container {
    max-width: 1200px;
    padding: 2.5rem 2rem 3rem;
    margin-left: auto;
    margin-right: auto;
}

.stApp {
    background: linear-gradient(160deg, #e8f5e9 0%, #f1f8e9 40%, #ffffff 100%);
    color: #1a1a1a;
}

html, body, [class*="css"] {
    color: #1a1a1a !important;
}

/* ----- Hide Streamlit app toolbar ----- */
.stAppToolbar,
.stAppToolbar.st-emotion-cache-14vh5up,
[class*="stAppToolbar"],
[class*="st-emotion-cache-14vh5up"],
.est0q592 {
    display: none !important;
    visibility: hidden !important;
}

/* ----- Hide Streamlit app header ----- */
header.stAppHeader,
header[data-testid="stHeader"],
.stAppHeader.st-emotion-cache-1s6ol36,
.est0q591,
[class*="stAppHeader"],
[class*="st-emotion-cache-1s6ol36"] {
    display: none !important;
    visibility: hidden !important;
}

/* ----- Upload container: no animation ----- */
.stElementContainer.st-key-upload,
.stElementContainer.st-emotion-cache-zh2fnc,
[class*="st-key-upload"],
[class*="st-emotion-cache-zh2fnc"],
.e12zf7d51 {
    transition: none !important;
    animation: none !important;
    transition-duration: 0s !important;
    transition-property: none !important;
}
.stElementContainer.st-key-upload *,
.stElementContainer.st-key-upload *::before,
.stElementContainer.st-key-upload *::after,
[class*="st-key-upload"] *,
[class*="st-key-upload"] *::before,
[class*="st-key-upload"] *::after {
    transition: none !important;
    animation: none !important;
}

/* ----- Sidebar: single consistent style ----- */
/* Hide Streamlit's default sidebar collapse button; we use our own in the same place */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[data-testid="collapsedControl"] {
    display: none !important;
}

section[data-testid="stSidebar"] {
    position: relative;
    transition: none !important;
    animation: none !important;
}
section[data-testid="stSidebar"] > div {
    padding: 1.25rem 1rem !important;
    padding-top: 2.75rem !important; /* room for collapse toggle at top */
    width: 100% !important;
    box-sizing: border-box !important;
    transition: none !important;
    animation: none !important;
}
section[data-testid="stSidebar"] > div > div {
    width: 100% !important;
    max-width: 100% !important;
    transition: none !important;
    animation: none !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d4d32 0%, #0a3d28 100%);
    min-width: 240px;
    transition: none !important;
    animation: none !important;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] *,
[data-testid="stSidebar"] *::before,
[data-testid="stSidebar"] *::after {
    transition: none !important;
    animation: none !important;
}

/* Our collapse toggle: same place as Streamlit default (top-right of sidebar) */
[data-testid="stSidebar"] > div > div:first-child {
    position: absolute !important;
    top: 0.5rem !important;
    right: 0.5rem !important;
    left: auto !important;
    width: auto !important;
    padding: 0 !important;
    margin: 0 !important;
    z-index: 10;
}
[data-testid="stSidebar"] > div > div:first-child button {
    width: auto !important;
    max-width: none !important;
    padding: 6px 10px !important;
    min-height: auto !important;
    display: inline-block !important;
}

/* Sidebar header (title + toggle row) */
[data-testid="stSidebar"] h2 {
    color: white !important;
    font-size: 1.35rem !important;
    font-weight: 700 !important;
    margin-bottom: 0.5rem !important;
    letter-spacing: -0.02em;
}
/* Compact header row when collapsed */
[data-testid="stSidebar"] [data-testid="column"]:first-of-type {
    min-width: 0;
}

/* ----- Sidebar nav: full-width, no hover animation at all ----- */
[data-testid="stSidebar"] .stButton {
    width: 100% !important;
    max-width: 100% !important;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    max-width: 100% !important;
    display: block !important;
    box-sizing: border-box !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdown"] {
    width: 100% !important;
    max-width: 100% !important;
}

/* Active page block – same size and spacing as nav buttons so layout doesn’t shift */
[data-testid="stSidebar"] .sidebar-nav-active,
section[data-testid="stSidebar"] .sidebar-nav-active {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    box-sizing: border-box !important;
    min-height: 50px !important;
    padding: 12px 18px !important;
    margin: 0 0 2px 0 !important;
    border-radius: 8px !important;
    background: rgba(255,255,255,0.95) !important;
    color: #0a3d28 !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    line-height: 1.4 !important;
}

/* Same row spacing for nav: no extra margin/padding so active and buttons align */
section[data-testid="stSidebar"] [data-testid="stMarkdown"] {
    margin: 0 !important;
    padding: 0 !important;
}
section[data-testid="stSidebar"] .stElementContainer,
section[data-testid="stSidebar"] [class*="st-key-dashboard"],
section[data-testid="stSidebar"] [class*="st-key-about"],
section[data-testid="stSidebar"] [class*="st-key-upload"],
section[data-testid="stSidebar"] [class*="st-key-prediction"],
section[data-testid="stSidebar"] [class*="st-key-performance"] {
    margin: 0 !important;
    padding: 0 !important;
}
section[data-testid="stSidebar"] .stButton {
    margin: 0 0 2px 0 !important;
    padding: 0 !important;
}

/* Nav buttons: kill ALL transitions/animations (beat Streamlit emotion cache) */
section[data-testid="stSidebar"] .stButton,
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] .stButton > button *,
section[data-testid="stSidebar"] .stButton > button::before,
section[data-testid="stSidebar"] .stButton > button::after,
section[data-testid="stSidebar"] .stElementContainer,
section[data-testid="stSidebar"] .stElementContainer *,
section[data-testid="stSidebar"] .stElementContainer *::before,
section[data-testid="stSidebar"] .stElementContainer *::after,
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] *,
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]::before,
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]::after,
section[data-testid="stSidebar"] button.st-emotion-cache-6ms01g,
section[data-testid="stSidebar"] button.e1mwqyj92,
section[data-testid="stSidebar"] button[class*="st-emotion-cache-6ms01g"],
section[data-testid="stSidebar"] .st-emotion-cache-8atqhb,
section[data-testid="stSidebar"] .st-emotion-cache-zh2fnc,
section[data-testid="stSidebar"] .e12zf7d51,
section[data-testid="stSidebar"] .e12zf7d53 {
    transition: none !important;
    transition-duration: 0s !important;
    transition-property: none !important;
    animation: none !important;
}

section[data-testid="stSidebar"] button,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    max-width: 100% !important;
    min-height: 50px !important;
    display: flex !important;
    align-items: center !important;
    box-sizing: border-box !important;
    text-align: left !important;
    padding: 12px 18px !important;
    margin: 0 0 2px 0 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 15px !important;
    line-height: 1.4 !important;
    background-color: transparent !important;
    color: rgba(255,255,255,0.9) !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    transition: none !important;
    transform: none !important;
}

/* No hover effect = no animation; cursor still shows clickable via default pointer */
section[data-testid="stSidebar"] button:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
section[data-testid="stSidebar"] .st-emotion-cache-6ms01g:hover,
section[data-testid="stSidebar"] button.st-emotion-cache-6ms01g:hover {
    background-color: transparent !important;
    color: rgba(255,255,255,0.9) !important;
    transform: none !important;
    transition: none !important;
    box-shadow: none !important;
}

section[data-testid="stSidebar"] button:focus,
section[data-testid="stSidebar"] button:focus-visible {
    background-color: rgba(255,255,255,0.95) !important;
    color: #0a3d28 !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    outline: none !important;
    transition: none !important;
}

/* Nuclear: every descendant of sidebar – no transition/animation */
section[data-testid="stSidebar"] *,
section[data-testid="stSidebar"] *::before,
section[data-testid="stSidebar"] *::after {
    transition: none !important;
    animation: none !important;
}

/* ----- Typography ----- */
h1 {
    font-size: 2.25rem !important;
    font-weight: 800 !important;
    color: #0a3d28 !important;
    letter-spacing: -0.03em;
    margin-bottom: 0.5rem !important;
}

h2 {
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    color: #0f4c3a !important;
    margin-top: 1.5rem !important;
}

h3 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: #0f4c3a !important;
}

/* ----- Cards ----- */
.card {
    background: white;
    padding: 2rem 2.25rem;
    border-radius: 18px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.06);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    margin-bottom: 1.5rem;
    color: #1a1a1a !important;
    font-size: 1.05rem;
    line-height: 1.6;
}

.card:hover {
    transform: translateY(-4px);
    box-shadow: 0 20px 50px rgba(0,0,0,0.1);
}

.metric-card {
    background: white;
    padding: 1.75rem 1.5rem;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 10px 30px rgba(0,0,0,0.06);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    min-height: 120px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.metric-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 18px 40px rgba(0,0,0,0.1);
}

.metric-card h3 {
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    color: #5a6b5a !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0 !important;
}

.metric-card h2 {
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    margin-top: 0.5rem !important;
    color: #0a3d28 !important;
}

/* ----- File uploader ----- */
div[data-testid="stFileUploader"] {
    background: white;
    border-radius: 16px;
    padding: 2rem;
    box-shadow: 0 10px 30px rgba(0,0,0,0.06);
    color: #000000 !important;
}

div[data-testid="stFileUploader"] * { color: #000000 !important; }
div[data-testid="stFileUploader"] p { font-weight: 600 !important; font-size: 1rem !important; }
div[data-testid="stFileUploader"] small { color: #444 !important; }
div[data-testid="stFileUploader"] svg { color: #0f4c3a !important; }
div[data-testid="stFileUploader"] section { background: transparent !important; }
div[data-testid="stFileUploader"] button {
    background-color: #0f4c3a !important;
    color: white !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
    font-weight: 600 !important;
}
div[data-testid="stFileUploader"] button:hover { background-color: #0c3a2c !important; }

/* ----- Result cards ----- */
.result-success {
    background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
    padding: 2rem 2.25rem;
    border-radius: 18px;
    font-weight: 700;
    color: #1a1a1a !important;
    border-left: 6px solid #2e7d32;
    font-size: 1.35rem;
}

.result-danger {
    background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
    padding: 2rem 2.25rem;
    border-radius: 18px;
    font-weight: 700;
    color: #1a1a1a !important;
    border-left: 6px solid #c62828;
    font-size: 1.35rem;
}

/* ----- Buttons ----- */
.stButton > button {
    background: #0f4c3a;
    color: white;
    border-radius: 12px;
    padding: 10px 24px;
    font-weight: 600;
    font-size: 1rem;
    border: none;
    transition: 0.25s ease;
}

.stButton > button:hover {
    background: #0c3a2c;
    transform: scale(1.03);
}

/* ----- Progress & images ----- */
div[data-testid="stProgress"] > div > div > div { background-color: #0f4c3a; }
img { border-radius: 14px !important; box-shadow: 0 6px 20px rgba(0,0,0,0.08); }

/* ----- Alerts: avoid yellow-on-yellow, ensure readable contrast ----- */
.stAlert, div[data-testid="stAlert"] {
    border-radius: 14px !important;
    background-color: #ffffff !important;
    color: #1a1a1a !important;
    border: 1px solid #e0e0e0 !important;
    border-left: 4px solid #ed6c02 !important;
}
.stAlert p, div[data-testid="stAlert"] p, div[data-testid="stAlert"] * {
    color: #1a1a1a !important;
}

/* ----- KPI cards (performance page) ----- */
.kpi-box {
    background: white;
    padding: 1.75rem 1.25rem;
    border-radius: 18px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.06);
    text-align: center;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.kpi-box:hover {
    transform: translateY(-4px);
    box-shadow: 0 18px 40px rgba(0,0,0,0.1);
}
.kpi-title { font-size: 0.85rem; font-weight: 600; color: #5a6b5a; text-transform: uppercase; letter-spacing: 0.04em; margin: 0; }
.kpi-value { font-size: 2rem; font-weight: 800; color: #0a3d28; margin-top: 0.5rem; }

/* ----- Responsive ----- */
@media (max-width: 768px) {
    .main .block-container { padding: 1.5rem 1rem 2rem; }
    h1 { font-size: 1.75rem !important; }
    .metric-card h2 { font-size: 1.5rem !important; }
    .kpi-value { font-size: 1.5rem; }
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# SESSION STATE
# =========================================================
if "diseased_crops" not in st.session_state:
    st.session_state.diseased_crops = []
if "healthy_crops" not in st.session_state:
    st.session_state.healthy_crops = []

if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False

if "results" not in st.session_state:
    st.session_state.results = {}

if "analytics" not in st.session_state:
    st.session_state.analytics = {}

if "sidebar_collapsed" not in st.session_state:
    st.session_state.sidebar_collapsed = False

# Collapsed sidebar: narrow width, icon-only, centered
if st.session_state.sidebar_collapsed:
    st.markdown("""
    <style>
    section[data-testid="stSidebar"] {
        width: 72px !important;
        min-width: 72px !important;
    }
    section[data-testid="stSidebar"] > div {
        padding: 0.6rem 0.4rem !important;
        padding-top: 2.5rem !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
    }
    section[data-testid="stSidebar"] > div > div {
        align-items: center !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] h2 {
        text-align: center !important;
        width: 100% !important;
    }
    [data-testid="stSidebar"] .sidebar-nav-active {
        justify-content: center !important;
        text-align: center !important;
        padding: 12px 8px !important;
    }
    [data-testid="stSidebar"] .stButton,
    [data-testid="stSidebar"] .stElementContainer {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        padding: 12px 8px !important;
        text-align: center !important;
        font-size: 1.35rem !important;
        min-height: 48px !important;
        justify-content: center !important;
        display: flex !important;
        align-items: center !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdown"] {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    </style>
    """, unsafe_allow_html=True)

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

collapsed = st.session_state.sidebar_collapsed

# Collapse/expand toggle first so CSS can place it like Streamlit default (top-right)
if st.sidebar.button("▶" if collapsed else "◀", key="sidebar_toggle"):
    st.session_state.sidebar_collapsed = not st.session_state.sidebar_collapsed
    st.rerun()

header_text = "🌿" if collapsed else "🌿 Plant AI Dashboard"
st.sidebar.header(header_text)

pages = {
    "🏠 Dashboard": "dashboard",
    "👨‍💻 About Project": "about",
    "📂 Upload & Analyse": "upload",
    "🔍 Prediction Results": "prediction",
    "📊 Performance Metrics": "performance",
}
icons_only = ["🏠", "👨‍💻", "📂", "🔍", "📊"]
labels = list(pages.keys())

if "page" not in st.session_state:
    st.session_state.page = "dashboard"

# Nav: buttons only (no radio). Current page = highlighted div; others = clickable button.
current_page = st.session_state.page
for i, (label, value) in enumerate(pages.items()):
    if value == current_page:
        display = icons_only[i] if collapsed else label
        st.sidebar.markdown(
            f'<div class="sidebar-nav-active">{display}</div>',
            unsafe_allow_html=True
        )
    else:
        display = icons_only[i] if collapsed else label
        if st.sidebar.button(display, key=value):
            st.session_state.page = value
            st.rerun()

# Max upload size (MB)
MAX_VIDEO_MB = 500
_PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = _PROJECT_ROOT / "models" / "yolo_leaf.pt"


def run_analysis(uploaded_video):
    st.session_state.diseased_crops = []
    st.session_state.healthy_crops = []
    st.session_state.analysis_done = False
    st.session_state.analytics = {}

    if not MODEL_PATH.is_file():
        st.error(f"Model file not found: {MODEL_PATH}. Please add the YOLO model.")
        return

    video_bytes = uploaded_video.getvalue()
    size_mb = len(video_bytes) / (1024 * 1024)
    if size_mb > MAX_VIDEO_MB:
        st.error(f"Video too large. Maximum size is {MAX_VIDEO_MB} MB.")
        return

    suffix = ".mp4" if uploaded_video.name.lower().endswith(".mp4") else ".avi"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        video_path = tmp.name

    try:
        detector = YOLODetector(str(MODEL_PATH))
        classifier = DiseaseClassifier()

        frames = extract_frames(video_path, frame_interval=15)
        frames = frames[:4]

        disease_counter = {}
        confidence_sum = {}
        total_leaves = 0

        for frame in frames:
            detections, _ = detector.detect(frame)

            for det in detections:
                if det["label"].lower() != "leaf":
                    continue

                x1, y1, x2, y2 = det["bbox"]
                leaf = frame[y1:y2, x1:x2]

                if leaf.size == 0:
                    continue

                disease, confidence = classifier.classify(leaf)

                total_leaves += 1
                disease_counter[disease] = disease_counter.get(disease, 0) + 1
                confidence_sum[disease] = confidence_sum.get(disease, 0) + confidence

                if disease != "Healthy" and confidence >= 0.5:
                    st.session_state.diseased_crops.append({
                        "image": leaf,
                        "disease": disease,
                        "confidence": confidence
                    })
                elif disease == "Healthy" and len(st.session_state.healthy_crops) < 6:
                    st.session_state.healthy_crops.append({
                        "image": leaf,
                        "confidence": confidence
                    })

        st.session_state.analysis_done = True

        if disease_counter:
            final_disease = max(disease_counter, key=disease_counter.get)
            avg_conf = confidence_sum[final_disease] / disease_counter[final_disease]
            infected_percent = (disease_counter[final_disease] / total_leaves) * 100
        else:
            final_disease = "Healthy"
            avg_conf = 1.0
            infected_percent = 0.0

        treatment = get_treatment(final_disease)

        st.session_state.results = {
            "disease": final_disease,
            "confidence": avg_conf,
            "infected_percent": infected_percent,
            "treatment": treatment
        }

        st.session_state.analytics = {
            "total_leaves": total_leaves,
            "disease_counts": disease_counter,
            "confidence_values": [
                item["confidence"] for item in st.session_state.diseased_crops
            ]
        }
    finally:
        if os.path.exists(video_path):
            try:
                os.remove(video_path)
            except OSError:
                pass

# =========================================================
# PAGE 1: DASHBOARD
# =========================================================
def dashboard():
    st.title("Plant Health Dashboard")
    st.caption("Monitor crop health from video using AI-powered leaf detection and disease analysis.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            "<div class='metric-card'><h3>Status</h3><h2>Ready</h2></div>",
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            "<div class='metric-card'><h3>Detection</h3><h2>YOLOv8</h2></div>",
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            "<div class='metric-card'><h3>Frames per run</h3><h2>4</h2></div>",
            unsafe_allow_html=True
        )

    st.markdown("### How it works")
    st.markdown("""
    <div class='card'>
    <strong>1. Upload</strong> — Choose a plant video (MP4 or AVI, max 500 MB).<br><br>
    <strong>2. Detect</strong> — YOLOv8 finds leaves in sampled frames.<br><br>
    <strong>3. Classify</strong> — Each leaf is analysed for disease (e.g. Leaf Spot, Early Blight).<br><br>
    <strong>4. Recommend</strong> — Get pesticide and precaution suggestions based on the result.
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# PAGE 2: UPLOAD
# =========================================================
def upload_page():
    st.title("Upload Plant Video")
    st.caption("Supported: MP4, AVI · Max size: 500 MB")

    st.markdown("""
    Upload a short clip or full video of your crop. The system will sample **4 frames**,
    detect leaves with YOLOv8, and run disease classification on each detected leaf.
    """)

    st.divider()

    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi"],
        label_visibility="collapsed"
    )

    if uploaded_video:
        st.success(f"**{uploaded_video.name}** uploaded. Click below to run analysis.")

        if st.button("Start analysis", type="primary"):
            with st.spinner("Detecting leaves and classifying disease…"):
                time.sleep(0.5)
                run_analysis(uploaded_video)

            st.success("Analysis complete. Open **Prediction Results** to see the outcome.")

    if st.session_state.analysis_done:
        st.divider()
        if st.button("View Prediction Results"):
            st.session_state.page = "prediction"
            st.rerun()

# =========================================================
# PAGE 3: PREDICTION RESULTS
# =========================================================
def prediction_page():
    st.title("Prediction Results")
    st.caption("Summary of the latest analysis.")

    if not st.session_state.analysis_done:
        st.info("Upload a video and run analysis from **Upload & Analyse** first.")
        return

    results = st.session_state.results

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Diagnosis")
        if results["disease"] == "Healthy":
            st.markdown(
                f"<div class='result-success'>{results['disease']}</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div class='result-danger'>{results['disease']}</div>",
                unsafe_allow_html=True
            )

        st.markdown("**Confidence**")
        st.progress(float(results["confidence"]))
        st.write(f"{results['confidence']:.0%}")

        analytics = st.session_state.get("analytics", {})
        disease_counts = analytics.get("disease_counts", {})
        total_leaves = analytics.get("total_leaves", 1)

        pct = results['infected_percent']
        if results["disease"] == "Healthy":
            st.markdown("**Leaves classified as Healthy**")
            st.write(f"{pct:.1f}% of detected leaves")
        else:
            st.markdown("**Leaves with this condition**")
            st.write(f"{pct:.1f}% of detected leaves")

        # Show diseased-leaf count when any disease was detected
        if disease_counts and total_leaves:
            diseased_count = sum(c for d, c in disease_counts.items() if d != "Healthy")
            diseased_pct = (diseased_count / total_leaves) * 100
            if diseased_count > 0:
                st.markdown("**Leaves with disease**")
                st.write(f"{diseased_pct:.1f}% of detected leaves ({diseased_count} leaves)")

        st.markdown("---")
        st.markdown("**Detection breakdown**")
        if disease_counts and total_leaves:
            for d, count in sorted(disease_counts.items(), key=lambda x: -x[1]):
                pct = (count / total_leaves) * 100
                st.caption(f"**{d}**: {count} leaves ({pct:.0f}%)")

        st.markdown("---")
        st.markdown("**Recommended treatment**")
        # Show only the treatment for the primary diagnosis so it varies by video
        primary = results["disease"]
        t = results["treatment"]
        st.caption(f"For **{primary}**")
        st.write(f"**Pesticide:** {t.get('pesticide', 'N/A')}")
        st.write(f"**Precaution:** {t.get('precaution', 'N/A')}")

    with col2:
        if results["disease"] == "Healthy":
            st.subheader("Healthy leaf samples")
            if not st.session_state.healthy_crops:
                st.success("All detected leaves were classified as healthy.")
            else:
                healthy = st.session_state.healthy_crops[:6]
                cols = st.columns(min(2, len(healthy)))
                for i, item in enumerate(healthy):
                    idx = i % 2
                    with cols[idx]:
                        st.image(
                            item["image"],
                            channels="BGR",
                            caption=f"Healthy ({item['confidence']:.0%})",
                            width="stretch"
                        )
        else:
            st.subheader("Diseased leaf samples")
            if not st.session_state.diseased_crops:
                st.info("No diseased leaf samples saved for this run.")
            else:
                cols = st.columns(min(2, len(st.session_state.diseased_crops)))
                for i, item in enumerate(st.session_state.diseased_crops[:4]):
                    idx = i % 2
                    with cols[idx]:
                        st.image(
                            item["image"],
                            channels="BGR",
                            caption=f"{item['disease']} ({item['confidence']:.0%})",
                            width="stretch"
                        )

# =========================================================
# PAGE 4: PERFORMANCE METRICS
# =========================================================
def performance_page():
    st.title("Performance & Analytics")
    st.caption("Metrics from your latest video analysis.")

    if not st.session_state.get("analysis_done", False):
        st.warning("Run an analysis from **Upload & Analyse** to see metrics here.")
        return

    analytics = st.session_state.get("analytics", {})
    results = st.session_state.get("results", {})

    total = analytics.get("total_leaves", 0)
    disease_counts = analytics.get("disease_counts", {})
    confidence_values = analytics.get("confidence_values", [])

    diseased = len(st.session_state.get("diseased_crops", []))
    healthy = max(total - diseased, 0)
    infection_rate = results.get("infected_percent", 0)

    st.subheader("Key metrics")
    col1, col2, col3, col4 = st.columns(4)

    def kpi_card(title, value):
        return f'<div class="kpi-box"><p class="kpi-title">{title}</p><p class="kpi-value">{value}</p></div>'

    col1.markdown(kpi_card("Total leaves", total), unsafe_allow_html=True)
    col2.markdown(kpi_card("Healthy", healthy), unsafe_allow_html=True)
    col3.markdown(kpi_card("Diseased", diseased), unsafe_allow_html=True)
    col4.markdown(kpi_card("Infection rate", f"{infection_rate:.1f}%"), unsafe_allow_html=True)

    st.divider()
    st.subheader("Disease distribution")

    if disease_counts:
        fig_bar = px.bar(
            x=list(disease_counts.keys()),
            y=list(disease_counts.values()),
            labels={"x": "Disease Type", "y": "Detected Count"},
            color=list(disease_counts.values()),
            color_continuous_scale="greens"
        )
        st.plotly_chart(fig_bar, width="stretch", key="bar_chart")
    else:
        st.info("No disease detected.")

    st.divider()
    st.subheader("Confidence distribution")

    if confidence_values:
        fig_hist = px.histogram(
            confidence_values,
            nbins=10,
            labels={"value": "Confidence Score"},
            color_discrete_sequence=["#0f4c3a"]
        )
        st.plotly_chart(fig_hist, width="stretch")
    else:
        st.info("No confidence data available.")

    st.divider()
    st.subheader("Average prediction confidence")

    avg_conf = results.get("confidence", 0) * 100

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_conf,
        title={'text': "Confidence (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#0f4c3a"},
            'steps': [
                {'range': [0, 50], 'color': "#ffebee"},
                {'range': [50, 80], 'color': "#fff8e1"},
                {'range': [80, 100], 'color': "#e8f5e9"}
            ],
        }
    ))

    st.plotly_chart(fig_gauge, width="stretch", key="gauge_chart")

    st.subheader("Healthy vs diseased")

    fig_pie = px.pie(
        names=["Healthy", "Diseased"],
        values=[healthy, diseased],
        color_discrete_sequence=["#2e7d32", "#c62828"]
    )

    st.plotly_chart(fig_pie, width="stretch", key="pie_chart")

# =========================================================
# PAGE 5: ABOUT
# =========================================================
def about_page():
    st.title("About this project")
    st.caption("Plant Disease Detection — video-based crop health analysis.")

    st.markdown("""
    <div class='card'>
    <strong>Overview</strong><br>
    This system analyses plant videos to detect leaves, classify disease, and recommend treatments.
    Upload a short clip from the field; the app samples frames, runs YOLOv8 for leaf detection, and
    applies a disease classifier to each leaf. Results include diagnosis, confidence, and pesticide
    and precaution suggestions — useful for farmers, agronomists, and smart-farming trials.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Features")
    st.markdown("""
    <div class='card'>
    • <strong>Video input</strong> — MP4 or AVI, up to 500 MB; 4 frames sampled per run for speed.<br>
    • <strong>Leaf detection</strong> — YOLOv8 model (e.g. <code>yolo_leaf.pt</code>) finds leaf regions in each frame.<br>
    • <strong>Disease classification</strong> — MobileNetV2-based classifier (Leaf Spot, Early Blight, Healthy) with confidence scores when <code>disease_model.keras</code> is present; otherwise rule-based.<br>
    • <strong>Treatment recommendations</strong> — Suggested pesticides and precautions per detected disease.<br>
    • <strong>Analytics</strong> — KPIs, disease distribution, confidence histogram, healthy vs diseased ratio, and average confidence gauge.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("How it works")
    st.markdown("""
    <div class='card'>
    1. <strong>Upload</strong> — User uploads a plant video on the Upload & Analyse page.<br>
    2. <strong>Extract frames</strong> — Frames are extracted at an interval (e.g. every 15th frame), then limited to 4 for analysis.<br>
    3. <strong>Detect leaves</strong> — YOLOv8 runs on each frame and returns bounding boxes for leaves.<br>
    4. <strong>Classify</strong> — Each cropped leaf is passed to the disease classifier (MobileNetV2 when a trained model exists, else rule-based).<br>
    5. <strong>Aggregate</strong> — The most frequent disease across leaves is chosen; confidence and infection rate are computed.<br>
    6. <strong>Recommend</strong> — Pesticide and precaution text is looked up by disease name and shown on Prediction Results and in analytics.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Tech stack")
    st.markdown("""
    <div class='card'>
    • <strong>Frontend</strong> — Streamlit (wide layout, custom CSS, collapsible sidebar).<br>
    • <strong>Detection</strong> — Ultralytics YOLOv8; model file: <code>models/yolo_leaf.pt</code>.<br>
    • <strong>Disease classification</strong> — MobileNetV2 (Keras) when <code>models/disease_model.keras</code> is present; otherwise rule-based (OpenCV/NumPy) fallback.<br>
    • <strong>Visualisation</strong> — Plotly (bar, histogram, gauge, pie).<br>
    • <strong>Video</strong> — OpenCV for frame extraction; temp files for uploads, cleaned after run.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Supported diseases & treatments")
    st.markdown("""
    <div class='card'>
    • <strong>Leaf Spot Disease</strong> — Pesticide: Mancozeb / Chlorothalonil. Precaution: Remove infected leaves and avoid overhead watering.<br>
    • <strong>Early Blight</strong> — Pesticide: Copper-based fungicide. Precaution: Ensure proper air circulation and crop rotation.<br>
    • <strong>Healthy</strong> — No pesticide; maintain regular irrigation and monitoring.<br>
    For any other detected label, the app suggests consulting an agricultural expert and monitoring regularly.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Limitations")
    st.markdown("""
    <div class='card'>
    • Only 4 frames are analysed per video to keep runs fast; very long or dense videos may not represent the whole field.<br>
    • Disease classifier uses MobileNetV2 when a trained model is available; otherwise a rule-based fallback is used. For best accuracy, train and save <code>models/disease_model.keras</code> (see <code>train_disease_model.py</code>).<br>
    • Model file <code>models/yolo_leaf.pt</code> must be present; missing file shows an error.<br>
    • Best used as a screening tool; critical decisions should be confirmed by experts.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Use cases")
    st.markdown("""
    <div class='card'>
    • <strong>Field scouting</strong> — Quick checks from phone or drone footage.<br>
    • <strong>Smallholders</strong> — Low-cost, first-step diagnosis before calling experts.<br>
    • <strong>Trials & demos</strong> — Demonstrating AI-assisted plant health in agriculture.<br>
    • <strong>Education</strong> — Teaching detection pipelines and treatment recommendations.
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# ROUTER
# =========================================================
selected_page = st.session_state.page

if selected_page == "dashboard":
    dashboard()

elif selected_page == "upload":
    upload_page()

elif selected_page == "prediction":
    prediction_page()

elif selected_page == "performance":
    performance_page()

elif selected_page == "about":
    about_page()
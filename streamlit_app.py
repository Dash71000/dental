"""
Streamlit app for YOLOv8 dental caries detection.

Usage:
    streamlit run streamlit_app.py

Features:
    - Upload images (JPG, PNG)
    - Adjustable confidence threshold
    - Real-time inference
    - Display original + annotated images
    - Show detections with confidence scores
    - Inference latency
"""

import os
from pathlib import Path

import streamlit as st
from PIL import Image

import inference

# ============================================================================
# Configuration
# ============================================================================

st.set_page_config(
    page_title="Dental Caries Detection",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Auto-discover latest model
def get_latest_model():
    """Find the latest best.pt in runs/detect directory."""
    runs_dir = Path("runs/detect")
    
    # First try nested structure (runs/detect/runs/detect/...)
    nested_runs = runs_dir / "runs" / "detect"
    if nested_runs.exists():
        subdirs = sorted([d for d in nested_runs.iterdir() if d.is_dir()], reverse=True)
        if subdirs:
            best_pt = subdirs[0] / "weights" / "best.pt"
            if best_pt.exists():
                return str(best_pt)
    
    # Fallback: direct runs/detect structure
    if runs_dir.exists():
        subdirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], reverse=True)
        if subdirs:
            best_pt = subdirs[0] / "weights" / "best.pt"
            if best_pt.exists():
                return str(best_pt)
    
    return None

DEFAULT_MODEL_PATH = get_latest_model() or "runs/detect/runs/detect/pilot_20261021_113658/weights/best.pt"
DEFAULT_CONFIDENCE = 0.5
CLASS_NAMES = ["Caries", "Tooth"]

# ============================================================================
# Streamlit UI
# ============================================================================

st.title("🦷 Dental Caries Detection")
st.markdown("""
Upload dental images to detect caries and tooth regions using YOLOv8 Nano.
""")

# Sidebar: Configuration
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Model selection
    model_path = st.text_input(
        "Model Path",
        value=DEFAULT_MODEL_PATH,
        help="Path to best.pt weights file"
    )
    
    # Confidence threshold
    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=DEFAULT_CONFIDENCE,
        step=0.05,
        help="Filter detections below this confidence"
    )
    
    st.divider()
    st.markdown("**Classes:**")
    for i, cls_name in enumerate(CLASS_NAMES):
        st.markdown(f"- {i}: {cls_name}")

# Main content
col1, col2 = st.columns(2, gap="medium")

with col1:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, PNG"
    )

with col2:
    st.subheader("📊 Detections")
    detections_placeholder = st.empty()

# Process uploaded image
if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file)
    
    # Display original
    with col1:
        st.image(image, caption="Original Image", use_container_width=True)
    
    # Run inference
    with st.spinner("Running inference..."):
        annotated, predictions, latency_ms, status = inference.predict(
            image=image,
            model_path=model_path,
            confidence_threshold=confidence,
            class_names=CLASS_NAMES,
        )
    
    # Display results
    with col2:
        # Status
        if "error" in status.lower() or annotated is None:
            st.error(status)
        else:
            st.success(status)
            
            # Annotated image
            st.image(annotated, caption="Annotated Image", use_container_width=True)
            
            # Detections table
            if predictions:
                st.subheader("Detections")
                for i, pred in enumerate(predictions, 1):
                    col_cls, col_conf = st.columns(2)
                    with col_cls:
                        st.write(f"**#{i}:** {pred['class_name']}")
                    with col_conf:
                        st.write(f"**Confidence:** {pred['confidence']:.1%}")
            else:
                st.info("No detections found at this confidence threshold.")
            
            # Latency
            st.divider()
            st.metric("Inference Latency", f"{latency_ms:.0f} ms")

else:
    st.info("👆 Upload an image to get started")

# Footer
st.divider()
st.markdown("""
---
**⚠️ Disclaimer:** This is a research prototype, NOT a clinical diagnostic system.
Always consult with a qualified dental professional for diagnosis and treatment.
""")

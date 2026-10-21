# Streamlit Web Interface

Quick web interface for dental caries detection using Streamlit (replaces Gradio).

## Installation

Ensure dependencies are installed:

```bash
pip install -r requirements.txt
```

This installs `streamlit>=1.40.0` along with PyTorch, ultralytics, and OpenCV.

## Usage

Run the app:

```bash
streamlit run streamlit_app.py
```

Then open your browser to `http://localhost:8501` (Streamlit will print the exact URL).

## Features

- **Image Upload:** Select JPG or PNG images
- **Adjustable Confidence:** Slider to filter detections (0.0–1.0)
- **Real-time Inference:** Runs on upload, displays results instantly
- **Original + Annotated:** Side-by-side view of input and predictions
- **Detections Table:** Lists each detection with class and confidence
- **Latency Metric:** Shows inference time in milliseconds

## How to Share

To show this to someone else:

### Option 1: Same Network (Local)
1. Run the app: `streamlit run streamlit_app.py`
2. Share your machine's local IP (e.g., `192.168.1.100:8501`)
3. They access from their computer on the same network

### Option 2: Deploy (Public Access)
Use Streamlit Cloud (free, requires GitHub account):
1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → auto-deploys
4. Share the public link

### Option 3: Simple Script
For non-technical users, create a `.bat` file that auto-launches:

**run_app.bat:**
```batch
@echo off
cd /d "%~dp0"
streamlit run streamlit_app.py
```

Double-click to run; Streamlit opens in default browser.

## Model Auto-Discovery

The app automatically finds the latest `best.pt` in `runs/detect/`. To use a different model:

1. In the left sidebar, update the **Model Path** field
2. Refresh the page

## Troubleshooting

**"Module not found: streamlit"**
- Install: `pip install streamlit`

**"Model file not found"**
- Train a model first: `python train.py`
- Or manually set the model path in the sidebar

**App won't load**
- Check if port 8501 is in use: `streamlit run streamlit_app.py --server.port 8502`

**Slow inference**
- First inference is slower (model loading). Subsequent uploads are faster.
- If very slow, check if you're on CPU (normal for YOLOv8 Nano on CPU: ~5–10 sec/image)

## Differences from Gradio

| Feature | Streamlit | Gradio |
|---------|-----------|--------|
| Stability | ✅ Stable | ❌ Version conflict (this project) |
| UI | Clean, sidebar | Compact |
| File Upload | ✅ Native | ✅ Native |
| Theming | Light/Dark built-in | Limited |
| Deployment | Streamlit Cloud | Hugging Face |

---

**Disclaimer:** This is a research prototype, NOT a clinical diagnostic system. Always consult with a qualified dental professional.

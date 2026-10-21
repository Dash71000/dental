# Dental Caries Detection — YOLOv8 Nano

End-to-end pipeline for training and inference on dental caries detection using YOLOv8 Nano.

## Features

- **Training:** Automated YOLOv8 Nano training with CUDA auto-detection
- **Evaluation:** Per-class metrics (Caries, Tooth) on validation/test sets
- **Web Interface:** Streamlit app for image upload and real-time inference
- **Cross-platform:** Works on Windows (CPU/CUDA) and Linux
- **Modular Inference:** Reusable `inference.py` module for custom workflows

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train a Model

```bash
python train.py
```

Adjust hyperparameters in `train_config.yaml`:
- `epochs`: number of training epochs (default: 10)
- `batch`: batch size (default: 8)
- `device`: auto-detect CUDA or use CPU (default: auto)

### 3. Run Inference

**Option A: Web Interface (Streamlit)**

```bash
streamlit run streamlit_app.py
```

Then open browser to `http://localhost:8501` and upload images.

**Option B: Python Script**

```python
from inference import predict
from PIL import Image

image = Image.open("test.jpg")
annotated, predictions, latency_ms, status = predict(
    image=image,
    model_path="runs/detect/runs/detect/pilot_YYYYMMDD_HHMMSS/weights/best.pt",
    confidence_threshold=0.5,
)
annotated.save("output.jpg")
print(f"Found {len(predictions)} detections in {latency_ms:.0f}ms")
```

## Dataset

- **Location:** Parent directory (sibling to this `dental/` folder)
- **Structure:**
  ```
  Dental caries.v6i.yolov8/
  ├── train/images/  (4,779 images)
  ├── valid/images/  (199 images)
  ├── test/images/   (199 images)
  ├── train/labels/
  ├── valid/labels/
  ├── test/labels/
  └── data.yaml
  ```
- **Format:** YOLOv8 YOLO (normalized bboxes in .txt files)
- **Classes:** Caries (0), Tooth (1)

## Output

After training, outputs are saved in `runs/detect/{run_name}/`:

```
runs/detect/pilot_YYYYMMDD_HHMMSS/
├── weights/
│   ├── best.pt        ← Use this for inference
│   └── last.pt
├── results.csv        ← Metrics per epoch
├── confusion_matrix.png
└── *.png              ← Plots (P/R curves, etc.)
```

## Model Performance

**Pilot (1 epoch, CPU):**
- Validation: mAP50=0.486, Precision=0.857, Recall=0.405
- Test Set:
  - **Caries:** mAP50=0.104 (underfitted, needs more epochs)
  - **Tooth:** mAP50=0.886 (strong baseline)

## Streamlit Web Interface

See [README_STREAMLIT.md](README_STREAMLIT.md) for detailed usage and deployment.

### Key Features:
- **Image Upload:** JPG/PNG support
- **Real-time Results:** Shows original + annotated images side-by-side
- **Adjustable Confidence:** Filter detections via slider
- **Latency Metric:** Displays inference time in milliseconds
- **Auto Model Discovery:** Finds latest trained `best.pt` automatically

### Run It:
```bash
streamlit run streamlit_app.py
```

## Training Notes

### Hardware
- **GPU (CUDA):** ~5-10 min per epoch (YOLOv8 Nano)
- **CPU:** ~30 min per epoch (no GPU available)

Script auto-detects CUDA and falls back to CPU if needed.

### Recommended Settings

| Goal | Epochs | Batch | Notes |
|------|--------|-------|-------|
| Quick Test | 1 | 8 | 30 min CPU |
| Baseline | 10 | 8 | 5 hours CPU |
| Production | 50+ | 16 | GPU recommended |

### Augmentation
Default YOLOv8 augmentations are active. Customize in `train_config.yaml`.

## Directory Structure

```
dental/
├── train.py                 ← Run this to train
├── train_config.yaml        ← Training config
├── streamlit_app.py         ← Web UI
├── inference.py             ← Inference module (reusable)
├── requirements.txt
├── README.md                ← This file
├── README_STREAMLIT.md      ← Streamlit guide
├── runs/                    ← Training outputs (auto-created)
├── venv/                    ← Virtual environment (optional)
└── .gitignore
```

## Troubleshooting

### "Module not found" errors
```bash
pip install -r requirements.txt
```

### CUDA not detected
Script falls back to CPU. For GPU support:
- Install PyTorch with CUDA: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`

### Model not found for inference
- Train a model first: `python train.py`
- Or specify path manually in Streamlit sidebar

### Slow inference
First inference is slower (model loading from disk). Subsequent calls are faster.

## Disclaimer

⚠️ **This is a research prototype, NOT a clinical diagnostic system.**

Predictions are AI-generated estimates. Always consult with a qualified dental professional for diagnosis and treatment decisions.

## License

Research use only.

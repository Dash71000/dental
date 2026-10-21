"""
train.py — YOLOv8 Nano training script for dental caries detection.

Usage:
    python train.py

Configuration:
    Edit train_config.yaml to adjust epochs, batch size, device, etc.

Output:
    - Trained weights: runs/detect/{run_name}/weights/best.pt
    - Metrics: runs/detect/{run_name}/results.csv
    - Plots: runs/detect/{run_name}/*.png
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

# ============================================================================
# Configuration
# ============================================================================

# Load config
with open("train_config.yaml") as f:
    config = yaml.safe_load(f)

data_yaml = config["data_yaml"]
model_name = config["model"]
epochs = config["epochs"]
batch = config["batch"]
imgsz = config["imgsz"]
device = config["device"] if config["device"] else ""  # empty = auto-detect
run_prefix = config["run_prefix"]
project = config["project"]
dataset_root = config["dataset_root"]

# ============================================================================
# Setup
# ============================================================================

print("🦷 YOLOv8 Nano — Dental Caries Detection Training")
print("=" * 70)

# Check CUDA
cuda_available = torch.cuda.is_available()
if cuda_available:
    print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  CUDA not available — training on CPU (slower)")

print(f"📊 Dataset: {dataset_root}")
print(f"🎯 Model: {model_name}")
print(f"⏱️  Epochs: {epochs} | Batch: {batch} | Image Size: {imgsz}")
print()

# Fix paths in data.yaml (relative → absolute)
data_yaml_path = Path(data_yaml)
if not data_yaml_path.is_absolute():
    data_yaml_path = Path(dataset_root) / data_yaml

print(f"📋 Data YAML: {data_yaml_path}")

if not data_yaml_path.exists():
    print(f"❌ Data YAML not found: {data_yaml_path}")
    sys.exit(1)

# Read and correct paths in YAML
with open(data_yaml_path) as f:
    data_config = yaml.safe_load(f)

# Convert relative paths to absolute
for key in ["train", "val", "test"]:
    if key in data_config:
        rel_path = data_config[key]
        if not Path(rel_path).is_absolute():
            abs_path = str((Path(dataset_root) / rel_path).resolve())
            data_config[key] = abs_path
            print(f"  {key}: {abs_path}")

# ============================================================================
# Training
# ============================================================================

# Generate unique run name
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_name = f"{run_prefix}_{timestamp}"

print()
print(f"🚀 Starting training: {run_name}")
print()

model = YOLO(model_name)

# Train
results = model.train(
    data=str(data_yaml_path),
    epochs=epochs,
    batch=batch,
    imgsz=imgsz,
    device=device if device else None,
    project=project,
    name=run_name,
    save=True,
    patience=0,  # No early stopping
    verbose=True,
)

# ============================================================================
# Evaluation
# ============================================================================

print()
print("=" * 70)
print("✅ Training complete!")
print()

# Load the best model
best_pt = Path(project) / run_name / "weights" / "best.pt"
print(f"📦 Best model: {best_pt}")

if best_pt.exists():
    model = YOLO(str(best_pt))
    
    # Evaluate on validation set
    print()
    print("📊 Evaluating on validation set...")
    val_results = model.val()
    
    # Evaluate on test set (if available)
    test_images = Path(dataset_root) / "test" / "images"
    if test_images.exists():
        print()
        print("📊 Evaluating on test set...")
        test_results = model.val(
            data=str(data_yaml_path),
            split="test",
        )
        
        # Extract per-class metrics
        print()
        print("📈 Per-class Test Metrics:")
        if hasattr(test_results, "results_dict"):
            results_dict = test_results.results_dict
            for key, val in results_dict.items():
                if "mAP" in key or "precision" in key or "recall" in key:
                    print(f"  {key}: {val:.4f}")
else:
    print("❌ Best model not found")

print()
print("=" * 70)
print("✨ Done!")

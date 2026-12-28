"""
best.py — Use the trained YOLOv8 Nano model for inference on dental images.

This script loads the best.pt model and runs inference on images.

Usage:
    python best.py <image_path>
    
Example:
    python best.py ../test/images/sample.jpg
"""

import sys
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

# Model path
MODEL_PATH = "runs/detect/runs/detect/pilot_20261021_113658/weights/best.pt"

# Class names
CLASS_NAMES = {0: "Caries", 1: "Tooth"}


def load_model(model_path: str):
    """Load the YOLOv8 model."""
    path = Path(model_path)
    if not path.exists():
        print(f"❌ Model not found: {model_path}")
        return None
    
    try:
        model = YOLO(str(path))
        print(f"✅ Model loaded: {path.name}")
        return model
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None


def run_inference(image_path: str, confidence: float = 0.5):
    """Run inference on an image."""
    img_path = Path(image_path)
    
    if not img_path.exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    # Load model
    model = load_model(MODEL_PATH)
    if model is None:
        return
    
    # Load image
    print(f"\n📷 Loading image: {img_path.name}")
    image = Image.open(img_path)
    print(f"   Size: {image.size}")
    
    # Run inference
    print(f"\n🔍 Running inference (confidence: {confidence})...")
    results = model.predict(source=image, conf=confidence, verbose=False)
    
    # Parse results
    result = results[0]
    detections = []
    
    if result.boxes is not None and len(result.boxes) > 0:
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        
        for i, (box, conf, cls_id) in enumerate(zip(boxes_xyxy, confidences, class_ids)):
            class_name = CLASS_NAMES.get(cls_id, str(cls_id))
            detections.append({
                "id": i + 1,
                "class": class_name,
                "confidence": float(conf),
                "box": box,
            })
    
    # Display results
    print(f"\n📊 Results:")
    print(f"   Total detections: {len(detections)}")
    
    if detections:
        print(f"\n   Detections:")
        for det in detections:
            print(f"      [{det['id']}] {det['class']:<8} - Confidence: {det['confidence']:.1%}")
            x1, y1, x2, y2 = det['box']
            print(f"          Box: ({x1:.0f}, {y1:.0f}) → ({x2:.0f}, {y2:.0f})")
    else:
        print(f"   No detections found")
    
    # Save annotated image
    output_path = img_path.stem + "_annotated.jpg"
    annotated = result.plot()
    Image.fromarray(annotated).save(output_path)
    print(f"\n💾 Annotated image saved: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python best.py <image_path> [confidence]")
        print("Example: python best.py ../test/images/sample.jpg 0.5")
        sys.exit(1)
    
    image_path = sys.argv[1]
    confidence = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    
    run_inference(image_path, confidence)

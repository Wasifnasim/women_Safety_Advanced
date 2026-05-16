"""
detector.py
-----------
Uses two pre-trained models (no training needed):
  1. YOLOv8n  — detects persons in a frame (pre-trained on COCO dataset)
  2. DeepFace — classifies gender from a face crop (pre-trained VGG-Face weights)
"""

import cv2
import math
import numpy as np
from datetime import datetime

# ── YOLOv8 (auto-downloads yolov8n.pt on first run ~6MB) ──────────────────────
try:
    from ultralytics import YOLO
    yolo_model = YOLO("yolov8n.pt")
    YOLO_AVAILABLE = True
except Exception as e:
    print(f"[WARN] YOLOv8 not available: {e}")
    YOLO_AVAILABLE = False

# ── DeepFace (downloads gender weights on first run ~500MB) ───────────────────
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except Exception as e:
    print(f"[WARN] DeepFace not available: {e}")
    DEEPFACE_AVAILABLE = False


def classify_gender(crop):
    """Pass a person crop to DeepFace and return 'Woman', 'Man', or 'unknown'."""
    if not DEEPFACE_AVAILABLE:
        return "unknown"
    if crop is None or crop.shape[0] < 30 or crop.shape[1] < 20:
        return "unknown"
    try:
        result = DeepFace.analyze(
            crop,
            actions=["gender"],
            enforce_detection=False,
            silent=True,
            detector_backend="opencv",
        )
        gender = result[0]["dominant_gender"]   # 'Woman' or 'Man'
        confidence = result[0]["gender"].get(gender, 0)
        # Only trust classification above 60% confidence
        if confidence < 60:
            return "unknown"
        return gender
    except Exception:
        return "unknown"


def process_frame(frame, conf_threshold=0.45):
    """
    Run YOLO person detection + DeepFace gender classification on one frame.

    Returns:
        annotated_frame : frame with boxes + labels drawn
        women           : list of dicts {bbox, cx, cy}
        men             : list of dicts {bbox, cx, cy}
    """
    women, men = [], []

    if frame is None:
        return frame, women, men

    if not YOLO_AVAILABLE:
        return frame, women, men

    results = yolo_model(
        frame,
        classes=[0],      # 0 = person in COCO
        conf=conf_threshold,
        verbose=False,
        imgsz=640,
    )

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        # Clamp to frame boundaries
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = frame[y1:y2, x1:x2]
        gender = classify_gender(crop)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        if gender == "Woman":
            color = (0, 210, 110)       # green
            label = f"Woman {conf:.0%}"
            women.append({"bbox": (x1, y1, x2, y2), "cx": cx, "cy": cy})
        elif gender == "Man":
            color = (220, 100, 30)      # blue-orange
            label = f"Man  {conf:.0%}"
            men.append({"bbox": (x1, y1, x2, y2), "cx": cx, "cy": cy})
        else:
            # Unknown gender — still track as a person for proximity alerts
            color = (160, 160, 160)
            label = f"Person {conf:.0%}"
            # Add to men list as fallback so analytics can still fire
            men.append({"bbox": (x1, y1, x2, y2), "cx": cx, "cy": cy})

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label background + text
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    return frame, women, men


def process_frame_video_demo(frame, conf_threshold=0.35):
    """
    Special mode for demo video: detects all persons with YOLO.
    Assigns the SMALLEST bounding box person as 'woman' (victim)
    and all others as 'men' (potential aggressors).
    This is reliable even when DeepFace misclassifies gender.

    Returns:
        annotated_frame, women_list, men_list, all_persons_list
    """
    women, men, all_persons = [], [], []

    if frame is None:
        return frame, women, men, all_persons

    if not YOLO_AVAILABLE:
        return frame, women, men, all_persons

    results = yolo_model(
        frame,
        classes=[0],
        conf=conf_threshold,
        verbose=False,
        imgsz=640,
    )

    detections = []
    fh, fw = frame.shape[:2]

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        area = (x2 - x1) * (y2 - y1)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "cx": cx, "cy": cy,
            "conf": conf, "area": area
        })

    if not detections:
        return frame, women, men, all_persons

    # Sort by area: smallest = most likely the victim/woman
    detections.sort(key=lambda d: d["area"])

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        cx, cy, conf = det["cx"], det["cy"], det["conf"]
        person = {"bbox": (x1, y1, x2, y2), "cx": cx, "cy": cy}
        all_persons.append(person)

        if i == 0:
            # Smallest person = treat as woman (victim)
            color = (0, 210, 110)
            label = f"Person-A {conf:.0%}"
            women.append(person)
        else:
            color = (220, 100, 30)
            label = f"Person-B {conf:.0%}"
            men.append(person)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    return frame, women, men, all_persons

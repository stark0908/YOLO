# YOLO
# 🚁 Custom Object Detection for Inclined-Angle Drone Footage using YOLOv8

## 📌 Abstract

This project addresses the challenge of performing object detection on drone video captured from a low, inclined angle—a perspective for which pre-trained models are generally not optimized. We developed a custom object detection model using YOLOv8, with a bespoke dataset created from video frames. Through manual annotation, semi-automated labeling with Roboflow, and data augmentation, we trained a YOLOv8n model capable of accurately identifying objects such as vehicles, people, and vegetation from this unique viewpoint.

---

## 1️⃣ Problem Statement

The goal was to extract frames from drone footage and detect key object classes:
- **man**
- **tree**
- **bush**
- **building**
- **vehicle**

The drone's inclined perspective posed a challenge as standard models (trained on top-down or ground-level views) performed poorly. Hence, we built a custom detection pipeline from scratch.

---

## 2️⃣ Methodology

### 🧠 Model Selection

We selected **YOLOv8n (nano)** due to its lightweight design, real-time inference speed, and suitability for resource-constrained drone hardware.

### 🗃️ Dataset Creation & Augmentation

**Version 1**:
- Extracted ~250 frames and annotated manually using Roboflow
- Trained a preliminary model and used it as a semi-automated annotation tool

**Version 2**:
- Applied data augmentations (tilt, rotate, blur, noise, etc.)
- Annotated additional images
- Balanced class distribution for better generalization

### 📁 Dataset Format

```
/dataset
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

---

## 3️⃣ Model Training and Testing

### 🏋️ Training Script

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='yolov8_custom',
    workers=4
)
print("✅ Training complete.")
```

---

### 🎯 Detection / Inference Script

```python
import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/yolov8_custom/weights/best.pt")
video_path = "input.mp4"
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("output_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
log_file = open("detections_log.txt", "w")

frame_number = 0
print(" Starting detection on video...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    annotated_frame = frame.copy()
    detections = []

    for box in results.boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        label = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy)
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"{label} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        detections.append(f"{label} ({conf:.2f})")

    timestamp = frame_number / fps
    line = f"Frame {frame_number}, Time {timestamp:.2f}s: " + (", ".join(detections) if detections else "No objects detected")
    log_file.write(line + "\n")
    print(line)

    cv2.imshow("YOLOv8 Detection", annotated_frame)
    out.write(annotated_frame)

    frame_number += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
log_file.close()
cv2.destroyAllWindows()
print("Detection and logging complete.")
```

---

## ✅ Results and Conclusion

- Achieved **mAP@50 = 48%** on validation
- Aggressive data augmentation was critical to success
- Confusion between visually similar classes like `tree` and `bush`
- YOLOv8n was a good balance between speed and accuracy on limited hardware

---

## 📊 Figures

### 📌 Confusion Matrix
*(Replace with your actual figure)*  
![Confusion Matrix](figures/confusion_matrix.png)

### 📌 Sample Detections  
![Sample Detections](figures/sample_detections.png)

---

## 🚀 Future Work

- Train larger models like YOLOv8m/l for higher accuracy
- Deploy model on embedded drone hardware
- Expand dataset further and address class similarity issues
- Explore few-shot learning for faster adaptation to new environments

---

## 📁 Project Structure

```
├── train.py
├── detect.py
├── data.yaml
├── dataset/
├── runs/
├── detections_log.txt
└── figures/
```

---

## 📬 Contact

For questions or collaboration, feel free to open an issue or pull request.  

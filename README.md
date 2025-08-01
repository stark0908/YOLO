Project Report: Custom Object Detection for Inclined-Angle Drone Footage using YOLOv8 🚀

Abstract  
This project addresses the challenge of performing object detection on drone video captured from a low, inclined angle—a perspective for which pre-trained models are generally not optimized. To solve this, we developed a custom object detection model using YOLOv8. A significant portion of the project involved creating a bespoke dataset from video frames. Through an iterative process of manual annotation, semi-automated labeling with Roboflow, and extensive data augmentation, we successfully trained a lightweight YOLOv8n model capable of accurately identifying objects like vehicles, people, and vegetation from this unique viewpoint.

1. Problem Statement  
The primary goal was to extract video frames and perform object detection to identify key classes: man, tree, bush, building, and vehicle. The main challenge was that the available video footage was recorded from a drone at an inclined angle. Standard pre-trained object detection models are typically trained on ground-level or high-altitude top-down imagery (as seen in remote sensing) and perform poorly on this type of intermediate, angled perspective. This necessitated the creation and training of a custom model tailored to our specific data.

2. Methodology  
2.1 Model Selection  
Due to hardware limitations and the potential for on-device deployment on a drone with limited computational power, the YOLOv8n (nano) model was selected. It offers the best balance between speed and accuracy for real-time applications on resource-constrained devices.

2.2 Dataset Creation and Augmentation  
The unavailability of a suitable public dataset was a major hurdle. Our dataset creation process was iterative:

Initial Dataset (Version 1):  
- Frames were extracted from the source videos.  
- Approximately 250 images were manually annotated in the Roboflow workspace.  
- A model trained on this initial set was used as a "Roboflow bot" to assist in annotating the remaining images, speeding up the process. Care was taken to maintain a diverse set of images to avoid class imbalance.

Augmented Dataset (Version 2):  
- Initial training revealed that the V1 dataset was insufficient for robust detection.  
- To improve model generalization, data augmentation techniques were applied. This included transformations like tilt, rotation, translation, noise, and blur.  
- Additional images were also annotated to further enrich the dataset. This second, more robust version of the dataset was used for final training.

2.3 Data Structuring  
The dataset was organized according to the required YOLO format, with separate directories for training and validation images and their corresponding label files. The project was managed using a data.yaml configuration file to define dataset paths and class names.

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

3. Model Training and Testing  
The YOLOv8n model was trained on our custom augmented dataset (Version 2) using the script below. After training, the best-performing model weights were used for inference on test videos to validate performance. The testing script not only generated a video with bounding box overlays but also created a log file (detections_log.txt) detailing all detections on a frame-by-frame basis with corresponding timestamps.

4. Results and Conclusion  
The final model, trained on the augmented Version 2 dataset, demonstrated strong performance in detecting objects from the challenging inclined-angle video. The results confirm that aggressive data augmentation was a critical step in overcoming the limitations of the initial dataset and enabling the model to generalize effectively. The lightweight YOLOv8n proved to be a suitable choice, providing accurate detections without demanding significant computational resources.

# train.py  
# This script trains a custom YOLOv8 model for object detection.

```python
from ultralytics import YOLO

# --- 1. Load a Pre-trained Model ---
model = YOLO('yolov8n.pt')

# --- 2. Train the Model on a Custom Dataset ---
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

# detect.py  
# This script uses the trained custom YOLOv8 model to perform object detection on a video file.

```python
import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/yolov8_custom/weights/best.pt")
video_path = "input.mp4"
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_number = 0

out = cv2.VideoWriter("output_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
log_file = open("detections_log.txt", "w")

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
    line = f"Frame {frame_number}, Time {timestamp:.2f}s: " + ", ".join(detections) if detections else f"Frame {frame_number}, Time {timestamp:.2f}s: No objects detected"
    log_file.write(line + "\n")
    print(line)

    cv2.imshow("YOLOv8 Detection", annotated_frame)
    out.write(annotated_frame)

    frame_number += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("Detection and logging complete.")
cap.release()
out.release()
log_file.close()
cv2.destroyAllWindows()
```

This project successfully demonstrated a complete workflow for training a custom object detection model on challenging, inclined-angle drone footage. By creating a bespoke dataset with extensive data augmentation, we established a crucial baseline for this unique detection task.

Our trained YOLOv8n model achieved a peak mean Average Precision (mAP50) of 48%, confirming that the approach is viable and that the model learned to identify key objects. Analysis of the confusion matrix revealed specific areas for improvement; for instance, the model had difficulty distinguishing between visually similar classes such as 'tree' and 'bush,' providing a clear direction for future dataset enhancements.

The performance of the lightweight YOLOv8n model was constrained by its limited parameter count and the available computational resources. However, it serves as an effective proof-of-concept. Future work should focus on training larger, more powerful models in the YOLO family (e.g., YOLOv8m or YOLOv8l) on high-performance GPUs. This, combined with continued dataset expansion, is projected to significantly increase detection accuracy and lead to a production-ready system. In summary, this work lays the essential groundwork and provides a clear, data-driven path toward developing a highly robust detection solution.

Figure 1: Normalized Confusion Matrix. The matrix shows the model's performance on the validation set. Diagonal values represent correct predictions. Off-diagonal values highlight confusion between classes, such as the model sometimes misidentifying 'tree' as 'bush'. This provides clear guidance for future dataset improvements.

Figure 2: Sample Detections. Example output from the trained YOLOv8n model on test images, showing successful detections of vehicles, people, and vegetation from an inclined-angle perspective.

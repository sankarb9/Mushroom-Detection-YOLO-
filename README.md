# Mushroom Detection Using YOLOv8

## 1. Project Overview

Mushroom Detection Using YOLOv8 is a deep learning and computer vision project designed to identify and locate different mushroom species in images.

The project uses the YOLOv8 object detection architecture to detect mushrooms, classify them into their respective categories, and draw bounding boxes around the detected objects.

The current model focuses on two mushroom classes:

- **CoW**
- **Chanterelle**

The main objective is to develop an automated mushroom detection system that can recognize multiple mushroom instances in an image and identify their respective classes.

## 2. Problem Statement

Identifying mushroom species manually can be challenging, particularly when multiple mushrooms appear in the same image or when their visual characteristics are similar.

This project explores the use of deep learning to automate mushroom identification through object detection.

Instead of simply classifying an entire image, the model identifies individual mushroom instances, predicts their classes, and provides bounding boxes around them.

## 3. Project Objectives

- Detect mushrooms in images using YOLOv8.
- Identify the mushroom category.
- Detect multiple mushroom instances in a single image.
- Generate bounding boxes around detected mushrooms.
- Improve model generalization through image augmentation.
- Evaluate the model using object detection metrics.
- Explore the application of deep learning in automated mushroom recognition.

## 4. Classes Used

The model currently supports two classes.

| Class ID | Class Name |
|---|---|
| 0 | CoW |
| 1 | Chanterelle |

The model predicts one of these classes for each detected mushroom.

## 5. Dataset Information

The project uses an annotated mushroom image dataset prepared in YOLO format.

The dataset contains:
- Training images and annotations.
- Validation images and annotations.
- Testing images and annotations.

### Dataset 
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="1mI2lRZSilTqtWJpvF24"
).configure(InferenceConfiguration(
    api_key_transport="header"  # header-based auth (inference v1.5.0+)
))

result = CLIENT.infer("YOUR_IMAGE.jpg", model_id="north-american-mushrooms/3")

### Dataset Structure 
Mushroom-Dataset/
│
├── train/
│   ├── images/
│   └── labels/
│
├── valid/
│   ├── images/
│   └── labels/
│
├── test/
│   ├── images/
│   └── labels/
│
└── data.yaml
```

### Dataset Summary

Based on the original dataset inspection:

| Dataset Split | Images | Bounding Boxes |
|---|---:|---:|
| Training | 123 | 723 |
| Validation | 5 | 14 |
| Testing | 5 | 9 |
| **Total** | **133** | **746** |

### Original Training Class Distribution

| Class | Bounding Boxes |
|---|---:|
| CoW | 207 |
| Chanterelle | 516 |
| **Total** | **723** |

The original dataset contains more Chanterelle annotations than CoW annotations. This class imbalance was considered during the augmentation process.

*Note: These figures describe the original dataset before augmentation.*

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 | Mushroom object detection |
| Ultralytics | Model training and inference |
| OpenCV | Image processing |
| Albumentations | Image augmentation |
| NumPy | Numerical operations |
| Pandas | Dataset analysis |
| Matplotlib | Data visualization |
| PyYAML | Dataset configuration |
| Jupyter Notebook | Development environment |

## 7. Project Workflow

```text
       Mushroom Image Dataset
                 |
                 v
       Dataset Inspection
                 |
                 v
       Label Verification
                 |
                 v
       Class Distribution Analysis
                 |
                 v
       Image Augmentation
                 |
                 v
       YOLOv8 Model Training
                 |
                 v
       Model Validation
                 |
                 v
       Performance Evaluation
                 |
                 v
       Mushroom Detection
                 |
                 v
       Bounding Boxes and
       Class Predictions
```

## 8. Dataset Preprocessing

Before training, the dataset is inspected to ensure that images and annotations are correctly organized.

The preprocessing workflow includes:

1. Checking image and label file availability.
2. Verifying YOLO annotation format.
3. Checking class IDs.
4. Examining bounding box coordinates.
5. Analyzing class distribution.
6. Identifying class imbalance.

### YOLO Annotation Format

Each annotation contains five values:

```text
class_id x_center y_center width height
```

The bounding box coordinates are normalized between 0 and 1.

Example:

```text
0 0.512 0.431 0.245 0.318
1 0.621 0.542 0.183 0.226
```

Each line represents one annotated mushroom.

## 9. Image Augmentation

To increase training diversity and help the model generalize to different image conditions, Albumentations was used.

The class-aware augmentation strategy focuses on images containing the CoW class.

### Augmentations Used

| Augmentation | Purpose |
|---|---|
| Horizontal Flip | Changes the left-right orientation |
| Affine Transformation | Changes rotation, scale, and position |
| Random Brightness and Contrast | Simulates different lighting conditions |
| Hue and Saturation | Introduces moderate color variation |
| Gaussian Noise | Simulates minor image noise |

Vertical flipping was considered but excluded from the recommended augmentation pipeline because upside-down mushroom orientations may be unrealistic.

### Why Augmentation?

The original training dataset contains fewer CoW bounding boxes than Chanterelle bounding boxes.

Class-aware augmentation was introduced to increase the representation of images containing CoW.

However, augmenting an image containing both classes can increase annotations for both classes. Therefore, this approach does not guarantee a balanced dataset.

The validation and test datasets remain unchanged during training augmentation.

## 10. YOLOv8 Model Training

The project uses YOLOv8 for object detection.

The YOLOv8 Nano architecture (`yolov8n.pt`) was used as the initial training model.

### Installation

```bash
pip install ultralytics
pip install opencv-python
pip install albumentations
pip install numpy
pip install pandas
pip install matplotlib
pip install pyyaml
```

### Load the Model

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
```

### Train the Model

```python
results = model.train(
    data="data_augmented.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    lr0=0.001,
    patience=20,
    name="mushroom_detection"
)
```

These are example training settings. The actual settings should match the training experiment being documented.

### Training Parameters

| Parameter | Value |
|---|---|
| Architecture | YOLOv8 Nano |
| Task | Object Detection |
| Image Size | 640 × 640 |
| Epochs | 100 |
| Batch Size | 8 |
| Initial Learning Rate | 0.001 |
| Classes | 2 |

## 11. Model Evaluation

The trained model is evaluated using the validation dataset.

```python
from ultralytics import YOLO

model = YOLO(
    "runs/detect/mushroom_detection/weights/best.pt"
)

metrics = model.val(
    data="data_augmented.yaml",
    imgsz=640
)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
```

### Evaluation Metrics

| Metric | Description |
|---|---|
| Precision | Measures how many predicted detections are correct |
| Recall | Measures how many actual objects are detected |
| F1-score | Balances precision and recall |
| mAP50 | Measures detection performance at IoU 0.50 |
| mAP50-95 | Measures detection performance across IoU thresholds from 0.50 to 0.95 |

The model's mAP50-95 was observed to fluctuate approximately between 0.50 and 0.65 in earlier experiments.

A value around 0.75 was a performance improvement target, not a confirmed result.

The small original validation set of five images is a major limitation when interpreting these metrics.

## 12. Running Mushroom Detection

The trained model can be used to detect mushrooms in new images.

### Load the Trained Model

```python
from ultralytics import YOLO

model = YOLO("mushroom_best.pt")
```

### Predict on an Image

```python
results = model.predict(
    source="mushroom_image.jpg",
    conf=0.25,
    save=True
)
```

### Display Detection Results

```python
import cv2
import matplotlib.pyplot as plt

for result in results:
    annotated_image = result.plot()

    annotated_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    plt.figure(figsize=(10, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.show()
```

The output image displays bounding boxes, predicted class names, and confidence scores.

## 13. Run Detection on a Video

The model can also process a video file.

```python
results = model.predict(
    source="mushroom_video.mp4",
    conf=0.25,
    save=True
)
```

YOLO processes the video frame by frame and saves the annotated output.

## 14. Count Detected Mushroom Classes

The following code counts the number of detected instances of each class in an image.

```python
from collections import Counter

results = model.predict(
    source="mushroom_image.jpg",
    conf=0.25
)

for result in results:

    counts = Counter(
        result.boxes.cls.cpu().numpy().astype(int)
    )

    cow_count = counts[0]
    chanterelle_count = counts[1]

    print("CoW Mushrooms:", cow_count)
    print("Chanterelle Mushrooms:", chanterelle_count)

    print(
        "Total Mushrooms:",
        cow_count + chanterelle_count
    )
```

## 15. Model Output

For each input image, the model provides:

- Detected mushroom bounding boxes.
- Predicted mushroom class.
- Confidence score for each detection.
- Number of detected CoW mushrooms.
- Number of detected Chanterelle mushrooms.
- Total number of detected mushroom instances.

The detection output can be saved for further analysis.

## 16. Limitations

- The dataset contains a relatively small number of original images.
- The class distribution is imbalanced.
- A small validation dataset makes performance estimates less reliable.
- Similar mushroom appearances may cause incorrect predictions.
- Lighting, background, image quality, and camera angle can affect detection.
- Augmented images do not replace the need for additional real-world samples.
- The model is designed for the two trained classes and should not be assumed to identify arbitrary mushroom species.
- The predicted class should not be treated as a reliable identification of mushroom safety or edibility.

## 17. Future Enhancements

1. **Dataset Expansion:** Collect more real-world mushroom images for both classes.
2. **Class Balancing:** Improve representation of underrepresented mushroom classes.
3. **Model Optimization:** Experiment with YOLOv8s and other suitable architectures.
4. **Performance Improvement:** Improve annotation quality and evaluate different augmentation strategies.
5. **Web Application:** Develop an interface for uploading mushroom images and viewing predictions.
6. **Real-Time Detection:** Integrate a webcam for live mushroom detection.
7. **Additional Classes:** Extend the dataset to support more mushroom categories.
8. **Model Comparison:** Compare different YOLO architectures using consistent evaluation datasets.

## 18. Project Outcome

This project demonstrates the application of deep learning and computer vision to mushroom object detection.

Using YOLOv8, the system can locate mushroom instances in images, classify them into CoW and Chanterelle categories, and provide bounding boxes and confidence scores.

The project also explores dataset preprocessing, class distribution analysis, image augmentation, model training, and performance evaluation.

It provides a foundation for developing a more advanced mushroom recognition system.

Do not commit private API keys or large datasets without checking their licenses and repository storage limits.

## 19. License and Dataset Attribution

**Include the original dataset source and its applicable license here:**

- Dataset source: Add the original dataset URL.
- Dataset license: Verify the license of the dataset used.
- Model: Ultralytics YOLOv8.

Check the dataset's redistribution terms before publishing images or annotations.

---

**Project:** Mushroom Detection Using YOLOv8  
**Task:** Object Detection  
**Classes:** CoW and Chanterelle  
**Framework:** Ultralytics YOLOv8  
**Language:** Python

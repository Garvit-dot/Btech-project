# 🦷 Multimodal Deep Learning Framework for Automated Detection and Localization of Dental Diseases

A deep learning-based dental imaging project focused on the automated detection, classification, and localization of dental diseases using multiple types of dental radiographs.

The framework aims to develop a unified approach for analyzing **Intraoral Periapical (IOPA), Panoramic, and Bitewing X-ray images** using computer vision and deep learning techniques.

---

## 📌 Project Overview

Dental diseases such as dental caries, bone loss, periapical lesions, and other dental abnormalities require accurate identification and localization for effective diagnosis and treatment planning.

Manual examination of dental radiographs can be time-consuming and dependent on clinical expertise. This project explores deep learning-based object detection techniques to assist in identifying and localizing dental abnormalities in radiographic images.

The proposed framework uses multiple dental imaging modalities and investigates different object detection architectures, including YOLO-based and rotated object detection models.

### Key Objectives

- Collect, validate, and preprocess dental radiographic datasets.
- Annotate dental abnormalities using bounding boxes and oriented bounding boxes (OBB).
- Develop deep learning models for disease detection and localization.
- Experiment with multiple object detection architectures.
- Compare model performance using standard object detection metrics.
- Extend the framework across IOPA, Panoramic, and Bitewing radiographs.

---

## 🏗️ Project Modalities

The project focuses on three dental imaging modalities:

| Modality | Description | Development Status |
|---|---|---|
| IOPA | Intraoral Periapical radiographs used for examining individual teeth and surrounding structures. | Model development and evaluation completed for initial detector experiments |
| Panoramic | Panoramic radiographs providing a broad view of the teeth, jaws, and surrounding structures. | Dataset preparation and development |
| Bitewing | Bitewing radiographs primarily used for examining interproximal regions and detecting dental caries. | Dataset preparation and model experiments |

---

## 🧠 Model Architectures

Multiple deep learning architectures are being investigated to compare their performance in detecting and localizing dental abnormalities.

### 1. YOLO11n-OBB

- Ultralytics YOLO11n oriented bounding box detector.
- One-stage object detection architecture.
- Predicts object location, orientation, and class.
- Used for IOPA dental abnormality detection.

### 2. RTMDet-tiny-R

- Rotated object detection architecture based on RTMDet.
- Implemented using MMRotate.
- Designed for detecting objects with arbitrary orientations.
- Uses rotated bounding box representations.

### 3. Rotated RetinaNet

- Anchor-based one-stage object detection architecture.
- ResNet-50 backbone with Feature Pyramid Network (FPN).
- Uses rotated anchors and rotated bounding box regression.
- Implemented using MMDetection and MMRotate.

### Bitewing Experiments

Additional configurations have been developed for:

- RTMDet-tiny-R
- RetinaNet-based detection experiments

These configurations are being explored for bitewing radiographs and caries localization.

---

## 📊 IOPA Dataset

The initial IOPA dataset contains dental radiographic images collected and annotated for object detection.

### Dataset Statistics

| Parameter | Value |
|---|---:|
| Original images | 1,106 |
| Training images | 720 |
| Validation images | 181 |
| Total images in current detector split | 901 |
| Number of classes | 14 |

### Dental Abnormality Classes

The IOPA detection task includes the following 14 classes:

| ID | Class |
|---:|---|
| 0 | GP |
| 1 | Bone Loss |
| 2 | Caries |
| 3 | Crown |
| 4 | Dental Stone |
| 5 | Erupting Tooth |
| 6 | Filled |
| 7 | Healing Socket |
| 8 | Missing |
| 9 | Obturation |
| 10 | Periapical Lesion |
| 11 | Pulp Stone |
| 12 | Root Canal |
| 13 | Working Length for RCT |

### Dataset Annotation

- Initial manual annotation using LabelMe.
- JSON-based annotation storage.
- Annotation verification and correction.
- Conversion of LabelMe annotations into YOLO OBB format.
- Conversion into DOTA format for MMRotate-based models.

---

## 🦷 Bitewing Dataset

The bitewing modality uses the **Dental Caries in Bitewing Radiographs** dataset from Mendeley Data.

Dataset: [Dental Caries in Bitewing Radiographs](https://data.mendeley.com/datasets/4fbdxs7s7w/1)

### Dataset Information

- 100 bitewing radiographic images.
- Image format: PNG.
- Image dimensions: 1068 × 847 pixels.
- COCO-format JSON annotations.
- Bounding-box annotations for carious lesions.
- Annotations collected from multiple dental annotators.

### Development Activities

- COCO annotation inspection.
- Category and annotation analysis.
- Image and bounding-box visualization.
- Dataset preparation and ID correction.
- MMRotate-compatible dataset preparation.
- RTMDet and RetinaNet configuration development.

---

## ⚙️ Data Preprocessing Pipeline

The preprocessing workflow focuses on preparing dental radiographic images and their corresponding annotations for deep learning-based detection.

### 1. Dataset Validation

- Image file inspection.
- Corrupted image detection.
- Dataset structure validation.
- Image format verification.
- Annotation file inspection.

### 2. Image Preprocessing

- Grayscale conversion where required.
- Image metadata extraction.
- Pixel intensity distribution analysis.
- Median filtering experiments.
- Region of Interest (ROI) cropping.
- Image visualization and inspection.

### 3. Annotation Processing

- Manual annotation using LabelMe.
- JSON annotation validation.
- Class-name correction and standardization.
- Image-path correction.
- Conversion into YOLO OBB annotation format.
- Conversion into DOTA annotation format.

### 4. Dataset Preparation

- Training and validation split.
- Image-annotation consistency checks.
- Class mapping verification.
- Dataset configuration generation.

---

## 📈 IOPA Model Performance

The following results were obtained from the initial IOPA detector experiments.

### YOLO11n-OBB

| Metric | Result |
|---|---:|
| Precision | 71.72% |
| Recall | 64.66% |
| mAP@50 | 66.52% |
| mAP@50:95 | 45.29% |
| F1-Score | 68.01% |

### RTMDet-tiny-R

| Metric | Result |
|---|---:|
| DOTA mAP | 39.73% |
| DOTA mAP@50 | 39.70% |

### Rotated RetinaNet

Training experiments were conducted using a ResNet-50 backbone, FPN, rotated anchor generation, and rotated bounding box regression.

Final evaluation results will be added after the completed training and validation runs.

**Evaluation note:** YOLO11n-OBB and MMRotate results are reported using their respective evaluation pipelines. Direct numerical comparisons should be made only after ensuring a common evaluation protocol.

---

## 🛠️ Technology Stack

### Programming Language
- Python

### Deep Learning Frameworks
- PyTorch
- TorchVision
- Ultralytics

### Object Detection Frameworks
- YOLO11
- MMDetection
- MMRotate

### Image Processing
- OpenCV
- NumPy
- Pillow

### Annotation Tools
- LabelMe
- COCO JSON
- DOTA Format
- YOLO OBB Format

### Development Tools
- Git
- GitHub
- Visual Studio Code
- PowerShell

### Hardware
- NVIDIA RTX 3050 Laptop GPU (6GB VRAM)

---

## 📁 Project Structure

```text
Btech-project/
│
├── configs/
│   ├── rotated_retinanet/
│   │   └── rotated_retinanet_iopa.py
│   │
│   ├── rtmdet/
│   │   ├── rtmdet_tiny_r_iopa.py
│   │   └── rtmdet_tiny_bitewing.py
│   │
│   ├── retinanet_bitewing.py
│   └── retinanet_bitewing_fixed.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── annotations/
│   ├── yolo_dataset/
│   ├── mmrotate_dota/
│   └── bitewing_dataset/
│
├── src/
│   ├── annotation/
│   │   ├── analyze_bitewing_annotations.py
│   │   ├── inspect_bitewing_dataset.py
│   │   ├── prepare_bitewing_dataset.py
│   │   ├── visualize_bitewing_annotations.py
│   │   └── test_mmrotate_dataset.py
│   │
│   ├── train/
│   │
│   └── visualization/
│
├── outputs/
├── results/
├── weights/
│
├── fix_bitewing_coco_ids.py
├── train_bitewing_rtmdet.py
├── visualize_bitewing_rtmdet.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

*Note: This is a representative project structure. Some directories contain local datasets or generated outputs and are not necessarily tracked in Git.*

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Btech-project
```

### 2. Create a Python Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Dataset

Place the datasets in their corresponding directories and ensure that the paths in the model configuration files point to the correct dataset locations.

### 5. Configure the Training Environment

For MMRotate-based experiments, use a compatible Python, PyTorch, MMCV, MMDetection, MMEngine, and MMRotate environment.

The IOPA MMRotate experiments used a separate Python 3.11 environment with:

- PyTorch 2.0.1 + CUDA 11.8
- TorchVision 0.15.2
- MMEngine 0.8.4
- MMCV 2.0.1
- MMDetection 3.0.0
- MMRotate 1.0.0rc1

Refer to the respective framework installation instructions when recreating the environment.

---

## 🎯 Evaluation Metrics

The object detection models are evaluated using standard detection metrics:

- **Precision:** Measures the proportion of predicted detections that are correct.
- **Recall:** Measures the proportion of ground-truth objects successfully detected.
- **F1-Score:** Harmonic mean of precision and recall.
- **mAP@50:** Mean Average Precision at an IoU threshold of 0.50.
- **mAP@50:95:** Mean Average Precision averaged over IoU thresholds from 0.50 to 0.95.
- **DOTA mAP:** Mean Average Precision reported using the DOTA evaluation protocol.

---

## 🔬 Current Development Status

| Component | Status |
|---|---|
| IOPA dataset collection and validation | Completed |
| IOPA annotation and preprocessing | Completed |
| YOLO11n-OBB training | Completed |
| RTMDet-tiny-R training | Completed |
| Rotated RetinaNet experiments | Training experiments conducted |
| Bitewing dataset inspection | Completed |
| Bitewing annotation processing | In progress |
| Bitewing detector experiments | In progress |
| Panoramic dataset preparation | Planned / in development |
| Multimodal integration | Future development |
| Unified model evaluation | Future development |

---

## 🔮 Future Scope

- Complete panoramic and bitewing dataset preparation.
- Train and evaluate multiple detection architectures across all three modalities.
- Perform comparative analysis of model architectures.
- Investigate modality-specific feature extraction.
- Develop a multimodal fusion strategy for combining information from different dental radiographs.
- Build a unified dental disease detection and localization pipeline.
- Develop a user-friendly interface for visualizing predictions and detected abnormalities.
- Evaluate model robustness and generalization across different dental imaging datasets.

---

## 🌍 Application Domain

**Healthcare – Medical Imaging and Computer-Aided Dental Diagnosis**

The project explores the application of artificial intelligence and deep learning in dental radiographic analysis, with the goal of supporting automated identification and localization of dental abnormalities.

---

## ⚠️ Disclaimer

This project is developed for academic and research purposes. The models are experimental and are not intended to replace professional dental examination, clinical judgment, or diagnosis.

---

## 👨‍💻 Project Information

**Project Title:** Multimodal Deep Learning Framework for Automated Detection and Localization of Dental Diseases

**Domain:** Healthcare – Medical Imaging

**Degree:** Bachelor of Technology (B.Tech) – Artificial Intelligence and Machine Learning

**Institution:** Symbiosis Institute of Technology, Pune

---

⭐ If you find this project interesting, feel free to explore the repository and follow its development.

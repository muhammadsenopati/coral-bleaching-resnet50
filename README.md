
<div align="center">

# Coral Bleaching Research & AI Dashboard

### Coral Bleaching Classification Using ResNet-50

**A Comparative Study of Focal Loss and Cross-Entropy Loss**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=opencv&logoColor=white)
![ResNet50](https://img.shields.io/badge/Architecture-ResNet50-009688?style=for-the-badge)

**Deep Learning · Computer Vision · Marine Conservation**

---

</div>

## Research Overview

Coral bleaching is one of the major environmental threats
to marine ecosystems. Early identification of coral bleaching
can support coral reef monitoring and conservation efforts.

This research investigates the performance of Cross-Entropy
Loss and Focal Loss in coral bleaching image classification
using the ResNet-50 architecture.

The trained models are integrated into an interactive
Streamlit dashboard that provides research evaluation,
experimental comparisons, and real-time image classification.

## Research Objectives

- Implement transfer learning using ResNet-50.
- Compare Cross-Entropy Loss and Focal Loss.
- Evaluate the impact of image augmentation.
- Investigate the effectiveness of CLAHE preprocessing.
- Evaluate model performance across multiple random seeds.
- Deploy the trained model into an interactive web application.

## Classification Classes

| Class | Description |
| :--- | :--- |
| `CORAL` | Non-bleached coral |
| `CORAL_BL` | Bleached coral |

## Experimental Design

The research consists of three experimental scenarios,
two loss functions, and three random seeds.

| Scenario | Preprocessing | Augmentation |
| :--- | :--- | :---: |
| S1 — Original | Resize and normalization | No |
| S2 — Augmentation | Resize and normalization | Yes |
| S3 — CLAHE + Augmentation | Resize, CLAHE, and normalization | Yes |

### Loss Functions

| Method | Description |
| :--- | :--- |
| Cross-Entropy Loss | Standard classification loss |
| Focal Loss | Reduces the contribution of easy-to-classify samples |

### Experimental Configuration

| Parameter | Configuration |
| :--- | :--- |
| Architecture | ResNet-50 |
| Pretrained Weights | ImageNet |
| Input Resolution | 224 × 224 |
| Number of Classes | 2 |
| Experimental Scenarios | 3 |
| Loss Functions | 2 |
| Random Seeds | 42, 123, 2026 |
| Focal Loss Gamma | 2 |
| Total Experimental Runs | 18 |
| Model Selection | Validation Macro-F1 |

## Research Workflow

```mermaid
flowchart TD
    A[Coral Image Dataset] --> B[Data Preprocessing]
    B --> C[Dataset Splitting]
    C --> D[S1 Original]
    C --> E[S2 Augmentation]
    C --> F[S3 CLAHE and Augmentation]
    D --> G[ResNet-50]
    E --> G
    F --> G
    G --> H[Cross-Entropy Loss]
    G --> I[Focal Loss]
    H --> J[Model Training]
    I --> J
    J --> K[Model Evaluation]
    K --> L[Best Checkpoint]
    L --> M[Streamlit Dashboard]
    M --> N[Image Classification]
```

## Model Architecture

The classification model uses ResNet-50 with ImageNet
pretrained weights through transfer learning.

- Frozen pretrained feature extraction layers.
- Fine-tuning of the final residual block (layer4).
- Fully connected classification layer with two outputs.
- Softmax probability distribution during inference.

## Evaluation Metrics

Model performance is evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- CORAL_BL Precision
- CORAL_BL Recall
- CORAL_BL F1-Score
- Area Under the Curve (AUC)

Experimental results are summarized across three random
seeds using mean and standard deviation.

## Interactive Dashboard

The Streamlit dashboard integrates research evaluation
and image classification into a single application.

| Feature | Description |
| :--- | :--- |
| Research Overview | Research objectives and methodology |
| Experimental Comparison | Comparison of scenarios and loss functions |
| Model Evaluation | Classification performance metrics |
| Image Classification | Upload coral images for prediction |
| Prediction Confidence | Softmax probability visualization |
| Checkpoint Metadata | Scenario, loss function, seed, and best epoch |

## Project Structure

```text
coral-bleaching-resnet50/
│
├── app.py
├── predict.py
├── requirements.txt
├── README.md
│
├── models/
│   └── S2_AUGMENT_CE_seed42.pth
│
└── results/
    ├── S1_ORIGINAL_*.json
    ├── S2_AUGMENT_*.json
    └── S3_CLAHE_AUG_*.json
```

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/muhammadsenopati/coral-bleaching-resnet50.git
cd coral-bleaching-resnet50
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare Model Checkpoint

Place the trained checkpoint inside the `models/` directory.

The recommended checkpoint for demonstration is:

```text
models/S2_AUGMENT_CE_seed42.pth
```

This checkpoint corresponds to the proposed model selected
based on validation Macro-F1 performance.

The checkpoint contains the trained layer4 and fully
connected layer parameters. The remaining layers are
initialized using the corresponding ImageNet pretrained
ResNet-50 weights.

An internet connection may be required during the first
model initialization.

### 5. Run Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Inference Pipeline

```mermaid
flowchart LR
    A[Upload Image] --> B[RGB Conversion]
    B --> C[Resize 224 x 224]
    C --> D[Scenario Preprocessing]
    D --> E[Normalization]
    E --> F[ResNet-50]
    F --> G[Softmax]
    G --> H[Prediction Result]
```

Inference preprocessing follows the selected experimental
scenario:

- S1 and S2: Resize, ToTensor, and ImageNet normalization.
- S3: Resize, CLAHE in LAB color space, ToTensor,
  and ImageNet normalization.
- CLAHE clip limit: 2.0.
- CLAHE tile grid size: 8 × 8.

Random augmentation is not applied during inference.

## Deployment

The application can be deployed using Streamlit
Community Cloud.

1. Upload the project to GitHub.
2. Open https://share.streamlit.io.
3. Select the GitHub repository.
4. Select the main branch.
5. Set the main file path to `app.py`.
6. Deploy the application.

Ensure that the required model checkpoint is accessible
to the deployed application.

## Technologies

| Technology | Purpose |
| :--- | :--- |
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | ResNet-50 and image transformations |
| OpenCV | CLAHE image preprocessing |
| NumPy | Numerical computation |
| Pillow | Image processing |
| Streamlit | Interactive web dashboard |
| Google Colab | Model training environment |
| GitHub | Source code management |

## Research Limitations

- The model performs binary image classification.
- Predictions are limited to the two dataset classes.
- Softmax confidence does not represent biological certainty.
- The model does not perform object detection or segmentation.
- The model does not estimate coral bleaching severity.
- Performance on unseen underwater environments may vary.
- Aggregate experimental metrics differ from the prediction
  results of an individual checkpoint.

## Academic Purpose

This repository was developed for academic research
and educational purposes in the field of deep learning,
computer vision, and marine ecosystem conservation.

---

<div align="center">

**Coral Bleaching Research & AI Dashboard**

Developed for Academic Research

Deep Learning for Marine Ecosystem Conservation

</div>

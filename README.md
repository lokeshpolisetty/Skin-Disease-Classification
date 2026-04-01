# 🩺 Skin Disease Classification — Handling Class Imbalance

A deep learning pipeline for multi-class skin disease classification using **EfficientNet-B0**, with robust strategies to handle real-world class imbalance. Trained on 26,632 dermatology images across 6 disease categories.

---

## 📊 Results

| Metric | Score |
|---|---|
| Test Accuracy | **88.61%** |
| Weighted F1-Score | **0.8864** |
| Macro F1-Score | 0.8462 |
| Weighted Precision | 0.8870 |
| Weighted Recall | 0.8861 |

### Per-Class Recall

| Class | Recall |
|---|---|
| SkinCancer | 95.1% |
| Melanocytic Nevi | 94.2% |
| Infectious | 91.1% |
| BenignKeratosis | 84.0% |
| Dermatitis | 77.6% |
| Psoriasis / Lichen Planus | 66.7% |

---

## 🗂️ Dataset

- **Total images:** 26,632
- **Classes:** 6 — `BenignKeratosis`, `Dermatitis`, `Infectious`, `Melanocytic Nevi`, `Psoriasis/Lichen Planus`, `SkinCancer`
- **Split:** Stratified 70% train / 15% val / 15% test
- **Imbalance ratio:** 3.91× (Melanocytic Nevi: 5,565 vs Psoriasis: 1,424 in train)

Expected folder structure:
```
dataset/
├── BenignKeratosis/
├── Dermatitis/
├── Infectious/
├── Melanocytic Nevi/
├── Psoriasis pictures Lichen Planus and related diseases/
└── SkinCancer/
```

---

## 🏗️ Architecture & Training

- **Backbone:** EfficientNet-B0 (`EfficientNet_B0_Weights.DEFAULT`)
- **Classifier head:** `Linear(1280 → 6)`
- **Total parameters:** 4,015,234 (all trainable)
- **Device:** Apple Silicon MPS / CUDA / CPU (auto-detected)

### Handling Class Imbalance
- **Weighted CrossEntropyLoss** with inverse-frequency normalized weights
- `WeightedRandomSampler` intentionally removed — using both simultaneously overcompensates and destabilises training

### Training Configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 (L2) |
| Batch Size | 32 |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=2) |
| Early Stopping | patience=5, min_delta=1e-4 |
| Max Epochs | 20 (stopped at 12) |
| Best Val Loss | 0.4466 (epoch 7) |

### Data Augmentation (Train only)
- Random horizontal flip
- Random rotation ±20°
- Color jitter (brightness & contrast ±0.2)
- ImageNet normalization: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`

---

## 📈 Training History

| Epoch | Train Loss | Val Loss | Val Acc | LR |
|---|---|---|---|---|
| 1 | 0.9384 | 0.6941 | 76.90% | 1e-4 |
| 2 | 0.6370 | 0.5277 | 84.41% | 1e-4 |
| 3 | 0.4993 | 0.4951 | 85.73% | 1e-4 |
| 4 | 0.4132 | 0.4673 | 87.48% | 1e-4 |
| 5 | 0.3358 | 0.4621 | 87.93% | 1e-4 |
| 6 | 0.2828 | 0.4789 | 88.14% | 1e-4 |
| **7** | **0.2330** | **0.4466** | **89.01%** | **1e-4 ← best** |
| 8 | 0.2004 | 0.4952 | 88.34% | 1e-4 |
| 9 | 0.1721 | 0.5093 | 88.94% | 1e-4 |
| 10 | 0.1459 | 0.5019 | 88.46% | 1e-4 → 5e-5 |
| 11 | 0.1170 | 0.5314 | 89.21% | 5e-5 |
| 12 | 0.0917 | 0.5350 | 90.01% | 5e-5 |

Early stopping triggered at epoch 12. Best weights from epoch 7 restored automatically.

---

## 🔍 GradCAM Visualization

GradCAM is implemented for explainability, highlighting the image regions that most influenced the model's prediction.

Target layer: `model.features[-1][0]`

Output includes three panels per image:
- **Original** — input skin image
- **Grad-CAM** — activation heatmap
- **Overlay** — heatmap blended onto original

---

## 🚀 Getting Started

### Installation

```bash
pip install torch torchvision numpy opencv-python matplotlib scikit-learn seaborn tqdm pillow
```

### Training

```bash
# Update data_dir in the notebook to your dataset path
jupyter notebook skin_imbalance_training_v3.ipynb
```

### Inference & GradCAM

```python
from run import run
run("/path/to/your/skin_image.jpg")
```

### Load Saved Model

```python
import torch
from torchvision import models
import torch.nn as nn

model = models.efficientnet_b0()
model.classifier[1] = nn.Linear(1280, 6)

ckpt = torch.load("saved_models/efficientnet_skin_checkpoint.pth", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

---

## 💾 Output Files

| File | Description |
|---|---|
| `saved_models/efficientnet_skin_checkpoint.pth` | Full checkpoint (48.67 MB) |
| `saved_models/efficientnet_skin_weights.pth` | Weights only (16.36 MB) |
| `saved_models/confusion_matrix.png` | Raw + normalised confusion matrices |
| `saved_models/training_curves.png` | Loss, accuracy, and LR plots |
| `gradcam_outputs/gradcam_<classname>.png` | GradCAM visualizations |

---

## 🛠️ Tech Stack

- **PyTorch** 2.7.1
- **Torchvision** 0.22.1
- **NumPy** 1.26.4
- **OpenCV** 4.11.0
- **scikit-learn** — metrics & stratified splitting
- **seaborn / matplotlib** — visualization

---

## ⚠️ Limitations

- **Psoriasis/Lichen Planus** has the lowest recall (66.7%) due to its smallest training set (1,424 samples) and high visual overlap with Dermatitis
- Model was trained and tested on a single dataset — performance may vary on out-of-distribution clinical images
- Not intended for clinical use

---

## 🔮 Future Improvements

- Focal Loss to further penalize hard minority-class examples
- Synthetic augmentation (SMOTE / GANs) for Psoriasis class
- Test-time augmentation (TTA) for more robust predictions
- Multi-scale ensemble with EfficientNet-B2/B4
- LIME / SHAP alongside GradCAM for richer explainability

---

## 👤 Author

**Lokesh Polisetty**  
*Deep Learning | Computer Vision | Medical Imaging*

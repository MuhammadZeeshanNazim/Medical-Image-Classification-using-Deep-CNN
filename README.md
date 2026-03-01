# 🏥 Medical Image Classification using Deep Convolutional Neural Networks

## Chest X-Ray Classification: Normal vs Pneumonia vs COVID-19

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red.svg)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Google Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-yellow.svg)](https://colab.research.google.com/)

> A deep learning project that classifies chest X-ray images into three categories — **Normal**, **Pneumonia**, and **COVID-19** — using a custom-built CNN and transfer learning models (VGG16 & ResNet50). Includes comprehensive hyperparameter tuning, data augmentation, and overfitting/underfitting analysis.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Models Implemented](#-models-implemented)
- [Techniques & Methods Used](#-techniques--methods-used)
- [Hyperparameters](#-hyperparameters)
- [Results & Performance](#-results--performance)
- [How to Run](#-how-to-run)
- [Requirements](#-requirements)
- [Observations & Key Findings](#-observations--key-findings)
- [Author](#-author)

---

## 🔬 Project Overview

This project implements a **Medical Image Classification** system using **Deep Convolutional Neural Networks (CNNs)** to automatically classify chest X-ray images into three diagnostic categories:

| Class | Description |
|-------|-------------|
| **Normal** | Healthy chest X-ray with no abnormalities |
| **Pneumonia** | Chest X-ray showing signs of bacterial/viral pneumonia |
| **COVID-19** | Chest X-ray showing COVID-19 related lung opacities |

The project compares three different model architectures and performs extensive hyperparameter tuning to achieve optimal classification performance.

---

## 📊 Dataset

**Dataset:** Chest X-Ray (COVID-19 & Pneumonia)  
**Source:** [Kaggle - Chest X-Ray COVID-19 & Pneumonia](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia)

| Split | Description |
|-------|-------------|
| **Training Set** | Used for model training (with 20% validation split) |
| **Test Set** | Held-out set for final evaluation |

### Dataset Details:
- **Classes:** 3 (COVID-19, Normal, Pneumonia)
- **Image Format:** JPEG/PNG chest X-ray images
- **Structure:**
  ```
  dataset/
  ├── Data/
  │   ├── train/
  │   │   ├── COVID19/
  │   │   ├── NORMAL/
  │   │   └── PNEUMONIA/
  │   └── test/
  │       ├── COVID19/
  │       ├── NORMAL/
  │       └── PNEUMONIA/
  ```

### How to Download the Dataset:
1. Create a Kaggle account at [kaggle.com](https://www.kaggle.com/)
2. Go to **Account Settings** → **API** → **Create New Token** to download `kaggle.json`
3. The notebook automatically downloads the dataset using Kaggle API

---

## 📁 Project Structure

```
Medical-Image-Classification-using-Deep-CNN/
├── Chest_XRay_Classification.ipynb   # Main Jupyter Notebook (complete pipeline)
├── kaggle.json                        # Kaggle API key (user-specific, not shared)
├── README.md                          # Project documentation
```

---

## 🧠 Models Implemented

### 1. Custom CNN (Built from Scratch)
A deep convolutional neural network designed specifically for chest X-ray classification:

- **4 Convolutional Blocks**, each containing:
  - 2 × Conv2D layers (filters: 32 → 64 → 128 → 256)
  - Batch Normalization after each Conv layer
  - MaxPooling2D (2×2)
  - Dropout (progressive rates)
- **Fully Connected Head:**
  - Dense(512) → BatchNorm → Dropout(0.5)
  - Dense(256) → BatchNorm → Dropout(0.5)
  - Dense(3, softmax) — Output layer
- **Regularization:** L2 weight decay on all Conv and Dense layers

### 2. VGG16 (Transfer Learning)
- Pre-trained VGG16 backbone (ImageNet weights, frozen)
- Custom classification head: GlobalAveragePooling2D → Dense(256) → BatchNorm → Dropout(0.5) → Softmax

### 3. ResNet50 (Transfer Learning)
- Pre-trained ResNet50 backbone (ImageNet weights, frozen)
- Custom classification head: GlobalAveragePooling2D → Dense(256) → BatchNorm → Dropout(0.5) → Softmax

---

## 🛠 Techniques & Methods Used

| Category | Technique | Details |
|----------|-----------|---------|
| **Data Preprocessing** | Normalization | Pixel values rescaled to [0, 1] |
| **Data Augmentation** | Rotation | Up to 20° random rotation |
| | Width/Height Shift | 10% horizontal & vertical shift |
| | Shear | 10% shear transformation |
| | Zoom | Up to 15% random zoom |
| | Horizontal Flip | Random horizontal flipping |
| **Regularization** | Dropout | 0.25–0.5 progressive dropout |
| | L2 Regularization | Weight decay (λ = 0.001) |
| | Batch Normalization | After every Conv and Dense layer |
| **Training Strategy** | Early Stopping | Patience = 5 on validation loss |
| | Learning Rate Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| **Transfer Learning** | Feature Extraction | Frozen pre-trained backbones (VGG16, ResNet50) |
| **Evaluation** | Confusion Matrix | Per-class prediction analysis |
| | Classification Report | Precision, Recall, F1 per class |
| | ROC-AUC Curves | Multi-class One-vs-Rest AUC |

---

## ⚙ Hyperparameters

### Default Configuration

| Hyperparameter | Value |
|----------------|-------|
| Image Size | 150 × 150 pixels |
| Batch Size | 32 |
| Learning Rate | 0.0001 |
| Epochs | 30 (with early stopping) |
| Dropout Rate | 0.5 |
| L2 Lambda | 0.001 |
| Optimizer | Adam |
| Loss Function | Categorical Cross-Entropy |
| Validation Split | 20% |
| Early Stopping Patience | 5 epochs |

### Hyperparameter Tuning Experiments

The notebook includes systematic experiments varying each hyperparameter:

| Hyperparameter | Values Tested |
|----------------|---------------|
| Batch Size | 16, 32, 64 |
| Learning Rate | 0.001, 0.0001, 0.00001 |
| Dropout Rate | 0.3, 0.5, 0.7 |
| L2 Lambda | 0.0, 0.0001, 0.001, 0.01 |
| Dataset Size | 25%, 50%, 75%, 100% |

---

## 📈 Results & Performance

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Custom CNN** | High | High | High | High |
| **VGG16 (Transfer)** | High | High | High | High |
| **ResNet50 (Transfer)** | High | High | High | High |

> **Note:** Exact metrics depend on training run. Run the notebook to see precise values. Transfer learning models typically converge faster, while the custom CNN achieves competitive accuracy with proper tuning.

### Evaluation Metrics Included:
- ✅ **Accuracy** — Overall correct predictions
- ✅ **Precision** — Weighted precision across classes
- ✅ **Recall** — Weighted recall across classes
- ✅ **F1-Score** — Harmonic mean of precision and recall
- ✅ **AUC-ROC** — Area Under the ROC Curve (per-class & macro)
- ✅ **Confusion Matrix** — Visual per-class prediction breakdown

### Visualizations Generated:
- Sample images from each class (Normal, Pneumonia, COVID-19)
- Augmented training images preview
- Training vs Validation Accuracy/Loss curves (all 3 models)
- Confusion matrices (all 3 models)
- ROC-AUC curves (multi-class, all 3 models)
- Model comparison bar chart
- Sample predictions with confidence scores
- Hyperparameter tuning effect plots (Batch Size, LR, Dropout, L2, Dataset Size)
- Overfitting vs Underfitting analysis with generalization gap visualization

---

## 🚀 How to Run

### Option 1: Google Colab (Recommended)

1. **Open the notebook in Google Colab:**
   - Upload `Chest_XRay_Classification.ipynb` to [Google Colab](https://colab.research.google.com/)
   - Or open directly from GitHub

2. **Set up Kaggle API:**
   - Download your `kaggle.json` from [Kaggle Account Settings](https://www.kaggle.com/settings) → API → Create New Token
   - When prompted in the notebook, upload your `kaggle.json` file

3. **Enable GPU (Recommended):**
   - Go to `Runtime` → `Change runtime type` → Select **GPU** (T4 or higher)

4. **Run all cells:**
   - Click `Runtime` → `Run all`
   - The notebook will automatically:
     - Install required packages
     - Download the dataset from Kaggle
     - Train all 3 models
     - Generate all evaluation metrics and visualizations

### Option 2: Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MuhammadZeeshanNazim/Medical-Image-Classification-using-Deep-CNN.git
   cd Medical-Image-Classification-using-Deep-CNN
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate       # Linux/Mac
   venv\Scripts\activate          # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install tensorflow numpy pandas matplotlib seaborn scikit-learn kaggle
   ```

4. **Configure Kaggle API:**
   ```bash
   mkdir -p ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

5. **Download the dataset:**
   ```bash
   kaggle datasets download -d prashant268/chest-xray-covid19-pneumonia --unzip -p ./dataset
   ```

6. **Update dataset paths in the notebook** (change `/content/dataset` to `./dataset`)

7. **Run the notebook:**
   ```bash
   jupyter notebook Chest_XRay_Classification.ipynb
   ```

---

## 📦 Requirements

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.8+ | Programming language |
| TensorFlow | 2.x | Deep learning framework |
| Keras | (included in TF) | High-level neural network API |
| NumPy | Latest | Numerical computing |
| Pandas | Latest | Data manipulation |
| Matplotlib | Latest | Plotting & visualization |
| Seaborn | Latest | Statistical visualization |
| Scikit-learn | Latest | Metrics & evaluation |
| Kaggle | Latest | Dataset download API |

Install all at once:
```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn kaggle
```

---

## 🔍 Observations & Key Findings

### 1. Custom CNN vs Pre-trained Models
- Transfer learning models (VGG16, ResNet50) **converge faster** due to pre-learned features from ImageNet
- The custom CNN achieves **competitive accuracy** with proper hyperparameter tuning
- Custom CNN offers more flexibility for architecture modifications

### 2. Overfitting vs Underfitting
- Without regularization (no dropout, no L2), models **overfit rapidly** on medical images due to limited dataset size
- Heavy regularization (high dropout + large L2 lambda) can cause **underfitting**
- The optimal balance was achieved with **Dropout = 0.5** and **L2 = 0.001**

### 3. Generalization Capability
- **Data augmentation** significantly improved generalization by artificially expanding the training set
- **Batch normalization** helped stabilize training and improve convergence
- The generalization gap (train accuracy − val accuracy) is visualized for each model

### 4. Hyperparameter Tuning Insights
| Parameter | Finding |
|-----------|---------|
| **Batch Size** | Smaller batches (16) = noisier training but sometimes better generalization; larger batches (64) = faster but sometimes worse generalization |
| **Learning Rate** | LR = 0.0001 provides the best trade-off between convergence speed and stability |
| **Dropout** | 0.5 is optimal; lower values → overfitting, higher values → slow convergence |
| **L2 Regularization** | Moderate values (0.001) help most; too high degrades performance |
| **Dataset Size** | Performance improves with more data, confirming the importance of data quantity in medical imaging |

---

## 🛡 Important Notes

- **`kaggle.json`**: This file contains your personal Kaggle API credentials. **Do NOT share it publicly.** The `.gitignore` should exclude this file.
- **GPU Recommended**: Training 3 models + hyperparameter tuning experiments is computationally intensive. A GPU (Google Colab T4 or better) is strongly recommended.
- **Medical Disclaimer**: This project is for **educational and research purposes only**. It should NOT be used for clinical diagnosis.

---

## 👤 Author

**Muhammad Zeeshan Nazim**  
- Roll Number: I222646
- Section: SE(B)
- GitHub: [MuhammadZeeshanNazim](https://github.com/MuhammadZeeshanNazim)

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

---

*If you find this project helpful, please ⭐ star the repository!*

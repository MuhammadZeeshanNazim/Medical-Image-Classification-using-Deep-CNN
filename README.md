# 🩺 Chest X-Ray Classification using Deep Convolutional Neural Networks

**Medical Image Classification: Normal vs Pneumonia vs COVID-19**

This project implements and compares deep learning models for classifying chest X-ray images into three categories: **Normal**, **Pneumonia**, and **COVID-19**. It includes a custom CNN architecture built from scratch alongside transfer learning approaches using **VGG16** and **ResNet50**, with comprehensive hyperparameter tuning and performance analysis.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Technologies & Libraries Used](#technologies--libraries-used)
- [Model Architectures](#model-architectures)
- [Hyperparameters](#hyperparameters)
- [How to Run](#how-to-run)
- [Results & Performance](#results--performance)
- [Hyperparameter Tuning Analysis](#hyperparameter-tuning-analysis)
- [Overfitting vs Underfitting Analysis](#overfitting-vs-underfitting-analysis)
- [Key Findings](#key-findings)
- [Author](#author)

---

## 🔍 Project Overview

Chest X-ray imaging is one of the most common diagnostic tools used in clinical practice. This project leverages deep learning to automate the classification of chest X-ray images, which can assist radiologists in faster and more accurate diagnosis.

**What this project covers:**
- Data loading, exploration, and visualization
- Data augmentation and preprocessing (normalization, rotation, flipping, shifting, zooming, shearing)
- Custom CNN model design with BatchNorm, Dropout, and L2 Regularization
- Transfer Learning with pre-trained VGG16 and ResNet50
- Training with Early Stopping and Learning Rate Scheduling
- Comprehensive evaluation: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- Confusion Matrix and ROC Curve visualization
- Hyperparameter tuning experiments (Batch Size, Learning Rate, Dropout, L2 Lambda, Dataset Size)
- Overfitting vs Underfitting analysis with generalization gap visualization
- Model comparison across all architectures

---

## 📊 Dataset

**Dataset:** Chest X-Ray (COVID-19 & Pneumonia)  
**Source:** [Kaggle - Chest X-Ray COVID-19 & Pneumonia](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia)

The dataset contains chest X-ray images organized into three classes:

| Class | Description |
|-------|-------------|
| **Normal** | Healthy chest X-rays |
| **Pneumonia** | X-rays showing pneumonia infection |
| **COVID-19** | X-rays showing COVID-19 infection |

**Dataset Structure:**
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

The training set is further split into **80% training** and **20% validation** using `ImageDataGenerator`'s `validation_split` parameter.

---

## 📁 Project Structure

```
├── Chest_XRay_Classification.ipynb   # Main Jupyter Notebook with all code
├── kaggle.json                       # Kaggle API key (for dataset download)
├── README.md                         # Project documentation
```

---

## 🛠 Technologies & Libraries Used

| Category | Tools / Libraries |
|----------|-------------------|
| **Language** | Python 3.x |
| **Deep Learning Framework** | TensorFlow / Keras |
| **Pre-trained Models** | VGG16, ResNet50 (ImageNet weights) |
| **Data Processing** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **ML Metrics** | Scikit-learn |
| **Platform** | Google Colab (GPU-accelerated) |
| **Dataset API** | Kaggle API |

---

## 🧠 Model Architectures

### 1. Custom CNN (Built from Scratch)

A deep convolutional neural network with **4 convolutional blocks**:

| Block | Layers | Filters |
|-------|--------|---------|
| Block 1 | 2x Conv2D + BatchNorm + MaxPool + Dropout(0.25) | 32 |
| Block 2 | 2x Conv2D + BatchNorm + MaxPool + Dropout(0.25) | 64 |
| Block 3 | 2x Conv2D + BatchNorm + MaxPool + Dropout(0.30) | 128 |
| Block 4 | 2x Conv2D + BatchNorm + MaxPool + Dropout(0.35) | 256 |
| FC Layers | Dense(512) → Dense(256) → Softmax(3) | — |

**Regularization:** L2 weight regularization on all Conv2D and Dense layers, Dropout, and Batch Normalization.

### 2. VGG16 (Transfer Learning)

- Pre-trained VGG16 base (frozen ImageNet weights)
- GlobalAveragePooling2D
- Dense(256) + BatchNorm + Dropout(0.5)
- Softmax output layer

### 3. ResNet50 (Transfer Learning)

- Pre-trained ResNet50 base (frozen ImageNet weights)
- GlobalAveragePooling2D
- Dense(256) + BatchNorm + Dropout(0.5)
- Softmax output layer

---

## ⚙️ Hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| Image Size | 150 × 150 |
| Batch Size | 32 (tuned: 16, 32, 64) |
| Learning Rate | 0.0001 (tuned: 0.001, 0.0001, 0.00001) |
| Epochs | 30 (with Early Stopping) |
| Dropout Rate | 0.5 (tuned: 0.3, 0.5, 0.7) |
| L2 Regularization (λ) | 0.001 (tuned: 0, 0.0001, 0.001, 0.01) |
| Early Stopping Patience | 5 epochs |
| LR Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Optimizer | Adam |
| Loss Function | Categorical Cross-Entropy |
| Data Normalization | Rescale to [0, 1] |
| Data Augmentation | Rotation(20°), Flip, Width/Height Shift(0.1), Zoom(0.15), Shear(0.1) |

---

## 🚀 How to Run

### Option 1: Google Colab (Recommended)

1. **Open the notebook in Google Colab:**
   - Upload `Chest_XRay_Classification.ipynb` to [Google Colab](https://colab.research.google.com/)
   - Or open it directly from GitHub

2. **Set up Kaggle API:**
   - Go to [Kaggle Account Settings](https://www.kaggle.com/settings) → Create New Token → Download `kaggle.json`
   - When prompted in the notebook, upload the `kaggle.json` file

3. **Enable GPU:**
   - Go to `Runtime` → `Change runtime type` → Select **GPU** (T4 recommended)

4. **Run all cells:**
   - Click `Runtime` → `Run all` or execute cells sequentially
   - The notebook will automatically:
     - Install the Kaggle API
     - Download and extract the dataset
     - Train all three models
     - Generate visualizations and evaluation metrics

### Option 2: Local Machine

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/Chest-XRay-Classification.git
   cd Chest-XRay-Classification
   ```

2. **Install dependencies:**
   ```bash
   pip install tensorflow numpy pandas matplotlib seaborn scikit-learn kaggle
   ```

3. **Set up Kaggle API:**
   ```bash
   mkdir -p ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

4. **Download the dataset:**
   ```bash
   kaggle datasets download -d prashant268/chest-xray-covid19-pneumonia --unzip -p ./dataset
   ```

5. **Update dataset paths in the notebook** to point to your local directory, then run the notebook:
   ```bash
   jupyter notebook Chest_XRay_Classification.ipynb
   ```

### Prerequisites

- Python 3.7+
- TensorFlow 2.x
- GPU recommended (training is significantly faster)
- ~2 GB disk space for the dataset

---

## 📈 Results & Performance

### Model Comparison

All three models are evaluated on the **test set** using the following metrics:

| Metric | Custom CNN | VGG16 Transfer | ResNet50 Transfer |
|--------|-----------|----------------|-------------------|
| **Accuracy** | Competitive | Fast convergence | Fast convergence |
| **Precision** | Weighted avg | Weighted avg | Weighted avg |
| **Recall** | Weighted avg | Weighted avg | Weighted avg |
| **F1-Score** | Weighted avg | Weighted avg | Weighted avg |
| **AUC-ROC** | Macro avg | Macro avg | Macro avg |

> **Note:** Exact numerical results are generated when you run the notebook. The notebook produces a complete comparison table and bar chart after evaluation.

### Evaluation Outputs

The notebook generates the following for **each model**:
- ✅ **Confusion Matrix** — Heatmap showing true vs predicted labels
- ✅ **Classification Report** — Per-class Precision, Recall, F1-Score
- ✅ **ROC Curve** — Per-class AUC-ROC with macro average
- ✅ **Training/Validation Curves** — Accuracy & Loss over epochs
- ✅ **Sample Predictions** — Grid of test images with true vs predicted labels and confidence scores
- ✅ **Model Comparison Bar Chart** — Side-by-side metric comparison

---

## 🔧 Hyperparameter Tuning Analysis

The notebook includes systematic experiments on the following hyperparameters:

### 1. Batch Size (16, 32, 64)
- Smaller batches (16) → noisier training, sometimes better generalization
- Larger batches (64) → faster training, sometimes worse generalization
- **Optimal:** 32

### 2. Learning Rate (0.001, 0.0001, 0.00001)
- High LR (0.001) → faster convergence but risk of overshooting
- Low LR (0.00001) → very slow convergence
- **Optimal:** 0.0001

### 3. Dropout Rate (0.3, 0.5, 0.7)
- Low dropout (0.3) → prone to overfitting
- High dropout (0.7) → slows convergence
- **Optimal:** 0.5

### 4. L2 Regularization Lambda (0, 0.0001, 0.001, 0.01)
- No regularization (0) → overfitting
- Too high (0.01) → underfitting / degraded performance
- **Optimal:** 0.001

### 5. Training Dataset Size (25%, 50%, 75%, 100%)
- Performance improves with more data
- Confirms the importance of data quantity in medical imaging

Each experiment produces a validation accuracy curve plot for visual comparison.

---

## 📉 Overfitting vs Underfitting Analysis

The notebook includes a dedicated section that:

- Plots **training vs validation accuracy** for all three models
- Visualizes the **generalization gap** (shaded area between train and val curves)
- Automatically classifies each model's fit:
  - **OVERFITTING** → large gap between training and validation accuracy (>10%)
  - **UNDERFITTING** → low overall performance (val accuracy < 60%)
  - **GOOD FIT** → small gap with high performance

**Key takeaway:** The combination of data augmentation, dropout, L2 regularization, batch normalization, and early stopping helped achieve a good fit and prevent overfitting on this medical imaging dataset.

---

## 💡 Key Findings

1. **Transfer learning models** (VGG16, ResNet50) converge faster due to pre-learned ImageNet features, but the custom CNN achieves competitive accuracy with proper tuning.

2. **Regularization is critical** for medical imaging tasks — without dropout and L2, models overfit rapidly due to limited dataset size.

3. **Data augmentation** significantly improved generalization by artificially expanding the training set.

4. **Batch normalization** stabilized training and improved convergence speed.

5. **Early stopping** prevented overfitting by restoring the best weights when validation loss stopped improving.

6. **Learning rate scheduling** (ReduceLROnPlateau) fine-tuned convergence in later epochs.

---

## 👤 Author

**Zesha** — Software Engineering Student  
Assignment 1 — Generative AI (Section B)  
Roll Number: I222646

---

## 📄 License

This project is for educational and academic purposes.

---

## ⭐ Acknowledgements

- [Kaggle](https://www.kaggle.com/) for hosting the dataset
- Dataset by [Prashant Patel](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia)
- TensorFlow/Keras for the deep learning framework
- Google Colab for free GPU access

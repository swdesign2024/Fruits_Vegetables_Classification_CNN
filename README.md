# 🍎 Vegetables & Fruits Classification using Custom Multi-Scale CNN

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18.0-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.0-red.svg)](https://keras.io/)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-80.22%25-brightgreen.svg)](#-experimental-results--performance)
[![Gradio](https://img.shields.io/badge/GUI-Gradio%20Interface-orange)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end Computer Vision project that classifies **36 distinct categories** of fruits and vegetables using a custom multi-scale Deep Convolutional Neural Network (CNN). The model incorporates **Inception-inspired multi-receptive field convolutions** and **residual skip connections** to capture both fine-grained textures and high-level visual structures.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Tech Stack & Tools](#-tech-stack--tools)
- [Dataset Specifications](#-dataset-specifications)
- [Model Architecture](#-model-architecture)
- [Experimental Results & Performance](#-experimental-results--performance)
- [Interactive Web Interface (Gradio)](#-interactive-web-interface-gradio)
- [Quickstart Guide](#-quickstart-guide)
- [Project Structure](#-project-structure)
- [Contributors & Acknowledgments](#-contributors--acknowledgments)

---

## 📌 Overview

Automated recognition of produce is a essential application in retail automation, dietary tracking, and smart agricultural sorting. However, fruit and vegetable classification poses unique challenges due to high intra-class variability (e.g., different shapes, sizes, color maturity stages) and subtle inter-class similarities (e.g., green apples vs. green pears, peppers vs. capsicums).

This project addresses these challenges by:
1. Building a **custom deep CNN architecture** with multi-scale kernels ($3\times3, 5\times5, 7\times7, 11\times11$) to extract features across multiple scales.
2. Integrating a **residual skip connection** to preserve spatial gradient flow from earlier feature maps.
3. Training on **3,825 annotated images** across **36 distinct classes**.
4. Providing a user-friendly **Gradio web application** featuring real-time image inference with bilingual (English & Arabic) label translation.

---

## ✨ Key Features

- 🧬 **Custom Multi-Scale CNN Architecture**: Employs parallel convolutional channels (Inception-style) to learn multi-resolution features simultaneously.
- ⛓️ **Residual Skip Connection**: Connects early activation maps directly to deeper layers, mitigating vanishing gradients and enhancing feature reuse.
- 🛡️ **Data Augmentation Pipeline**: Applies geometric transformations (zoom, width shift, rescaling) to improve robustness against real-world variations.
- 🎯 **High Categorical Accuracy**: Achieves **80.22% Test Accuracy** across 36 fine-grained classes.
- 📊 **Detailed Evaluation & Visualizations**: Includes training/validation loss-accuracy curves, a $36\times36$ normalized confusion matrix, and full classification metrics (Precision, Recall, F1-Score).
- 🌐 **Bilingual Web GUI (Gradio)**: Interactive prediction interface with full English and Arabic translations for produce categories.

---

## 🛠️ Tech Stack & Tools

| Domain | Technology / Library | Description |
| :--- | :--- | :--- |
| **Language** | `Python 3.9+` | Primary programming language |
| **Deep Learning** | `TensorFlow 2.18` / `Keras` | Model design, training, and callbacks |
| **Computer Vision** | `OpenCV`, `Pillow (PIL)` | Image loading, resizing, and color transformations |
| **Data Processing** | `NumPy`, `Pandas` | Data manipulation and numerical computations |
| **Evaluation** | `Scikit-Learn` | Confusion matrix and classification report generation |
| **Visualization** | `Matplotlib`, `Seaborn` | Plotting metrics, training curves, and heatmaps |
| **Web GUI** | `Gradio` | Interactive frontend for real-time inference |
| **Data Acquisition**| `opendatasets` | Automated downloading of Kaggle dataset |

---

## 📂 Dataset Specifications

The model is trained on the **Fruit and Vegetable Image Recognition Dataset** sourced from Kaggle.

- **Total Image Count**: 3,825 images
- **Number of Classes**: 36 categories
- **Input Resolution**: $100 \times 100 \times 3$ (RGB)
- **Data Splits**:
  - 🏋️ **Training Set**: 3,115 images (~81.4%)
  - 🧪 **Validation Set**: 351 images (~9.2%)
  - 🎯 **Test Set**: 359 images (~9.4%)

### 🏷️ Supported Categories (36 Classes)
`apple`, `banana`, `beetroot`, `bell pepper`, `cabbage`, `capsicum`, `carrot`, `cauliflower`, `chilli pepper`, `corn`, `cucumber`, `eggplant`, `garlic`, `ginger`, `grapes`, `jalepeno`, `kiwi`, `lemon`, `lettuce`, `mango`, `onion`, `orange`, `paprika`, `pear`, `peas`, `pineapple`, `pomegranate`, `potato`, `raddish`, `soy beans`, `spinach`, `sweetcorn`, `sweetpotato`, `tomato`, `turnip`, `watermelon`.

---

## 🏗️ Model Architecture

The neural network utilizes a **Multi-Scale Convolutional Architecture** designed to extract multi-receptive field representations.

```
Input Image (100x100x3)
   │
   ├──> Conv2D (16, 3x3) ──> BatchNorm ──> ReLU
   │
   ├──> Block 1: Conv2D (16, 5x5, stride=2) + Inception Module 1 (Parallel 3x3, 5x5, 7x7, 11x11) ──> MaxPool(2x2)
   │     │
   │     └─── (Skip Connection) ───────────────┐
   │                                           │ (Conv2D 64, 7x7, stride=4)
   ├──> Block 2: Parallel Conv2D (32 filters, stride=2) ──> BatchNorm  │
   │                                           │
   ├──> Block 3: Parallel Conv2D (32 filters) ──> BatchNorm            │
   │                                           │
   ├──> Block 4: Parallel Conv2D (64 filters, stride=2) ◄──────────────┘
   │     └─► Concatenation & BatchNorm
   │
   └──> Classifier Head: AveragePooling2D (2x2) ──> Flatten
         ──> Dense (512, ReLU) ──> Dropout (0.5)
         ──> Dense (256, ReLU) ──> Dropout (0.5)
         ──> Dense (36, Softmax)
```

### Key Architectural Highlights:
- **Parallel Multi-Scale Convolutions**: Kernels ranging from $3\times3$ to $11\times11$ allow the network to simultaneously capture small local texture cues and larger shape outlines.
- **Batch Normalization**: Applied after every block to accelerate convergence and stabilize internal covariate shifts.
- **Regularization**: Dual Dropout layers ($p = 0.5$) before the final classification layer reduce overfitting.

---

## 📈 Experimental Results & Performance

The model was trained for up to 100 epochs using the **Adam optimizer** ($\text{learning rate} = 10^{-4}$), **Categorical Crossentropy loss**, and automated callback strategies (`EarlyStopping` with patience 10, `ReduceLROnPlateau`).

### 📊 Overall Evaluation Metrics

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Test Accuracy** | **80.22%** | Overall top-1 classification accuracy on unseen test data |
| **Test Loss** | **0.7426** | Categorical Crossentropy loss on test set |
| **Macro Avg Precision** | **0.83** | Unweighted mean precision across all 36 classes |
| **Macro Avg Recall** | **0.80** | Unweighted mean recall across all 36 classes |
| **Macro Avg F1-Score** | **0.80** | Harmonic mean of macro precision and recall |
| **Weighted Avg Precision**| **0.83** | Support-weighted precision across test samples |
| **Weighted Avg Recall** | **0.80** | Support-weighted recall across test samples |
| **Weighted Avg F1-Score** | **0.80** | Support-weighted F1-Score across test samples |

---

### 🏆 Selected Class-Level Performance Summary

| Class Name | Precision | Recall | F1-Score | Status Highlights |
| :--- | :---: | :---: | :---: | :--- |
| **Cabbage** | **1.00** | **1.00** | **1.00** | 🎯 Perfect Classification |
| **Eggplant** | **1.00** | **1.00** | **1.00** | 🎯 Perfect Classification |
| **Garlic** | **1.00** | **1.00** | **1.00** | 🎯 Perfect Classification |
| **Turnip** | **1.00** | **1.00** | **1.00** | 🎯 Perfect Classification |
| **Carrot** | 1.00 | 0.90 | **0.95** | 🌟 Outstanding Performance |
| **Cauliflower** | 0.91 | 1.00 | **0.95** | 🌟 Outstanding Performance |
| **Grapes** | 1.00 | 0.90 | **0.95** | 🌟 Outstanding Performance |
| **Onion** | 1.00 | 0.90 | **0.95** | 🌟 Outstanding Performance |
| **Pear** | 1.00 | 0.90 | **0.95** | 🌟 Outstanding Performance |
| **Watermelon** | 1.00 | 0.90 | **0.95** | 🌟 Outstanding Performance |
| **Tomato** | 0.83 | 1.00 | **0.91** | 🌟 Outstanding Performance |
| **Radish** | 0.90 | 0.90 | **0.90** | 🌟 High Accuracy |
| **Kiwi** | 1.00 | 0.80 | **0.89** | 🌟 High Accuracy |
| **Beetroot** | 0.77 | 1.00 | **0.87** | 🌟 High Accuracy |
| **Pomegranate** | 0.77 | 1.00 | **0.87** | 🌟 High Accuracy |

---

## 🌐 Interactive Web Interface (Gradio)

The project includes an integrated **Gradio GUI** that allows users to test the model interactively:

- 📷 **Image Input**: Drag & drop or upload produce photos.
- 🔠 **Dual-Language Predictions**: Visual output provided with Arabic & English class names.
- 📊 **Confidence Scores**: Real-time display of top category probability distributions.

---

## 🚀 Quickstart Guide

Follow these steps to set up the environment and run the project locally.

### 1️⃣ Prerequisites
- Python 3.9 or higher
- NVIDIA GPU (Optional, recommended for faster training)

### 2️⃣ Clone the Repository
```bash
git clone https://github.com/YourUsername/Fruits_Vegetables_Classification_CNN.git
cd Fruits_Vegetables_Classification_CNN
```

### 3️⃣ Install Dependencies
```bash
pip install tensorflow==2.18.0 tf-keras opendatasets opencv-python matplotlib seaborn scikit-learn gradio pillow
```

### 4️⃣ Execute the Notebook / GUI
Launch Jupyter Notebook or Jupyter Lab to run training and evaluation:
```bash
jupyter notebook Fruits_and_Vegtables_classfication_Using_CNN.ipynb
```

To run the **Gradio GUI interface**, execute the inference code cell in the notebook or run:
```python
import gradio as gr
# Execute the Gradio block inside the notebook cell
```

---

## 📁 Project Structure

```
Fruits_Vegetables_Classification_CNN/
│
├── Fruits_and_Vegtables_classfication_Using_CNN.ipynb   # Main Jupyter Notebook
├── اعضاء المجموعة.txt                                    # Project Team Members list
└── README.md                                             # Project documentation
```

---

## 👥 Contributors & Acknowledgments

### 👨‍💻 Development Team
- **Mohammed Abdo Thabit Mohammed** (محمد عبده ثابت محمد)
- **Mohammed Nashwan Mohammed Al-Faqih** (محمد نشوان محمد الفقيه)
- **Amr Khaled Qaid Al-Raawi** (عمرو خالد قايد الرعوي)
- **Bashar Faisal Mohammed Saif** (بشار فيصل محمد سيف)

### 🎓 Project Supervisor
- **Dr. Adam Al-Taweel** (مدرس المقرر / أدم الطويل)

---

<p align="center">
  <i>Developed with ❤️ using TensorFlow & Keras for Advanced Computer Vision Applications.</i>
</p>

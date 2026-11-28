# ADAS-WSL: Adaptive Strategy Selection Framework for Weakly Supervised Learning

## Overview

**ADAS-WSL (Adaptive Strategy Selection Framework for Weakly Supervised Learning)** is a modular deep learning framework developed to improve image classification when training data contains noisy labels, limited annotations, or insufficient labeled samples.

The framework brings together multiple weakly supervised and semi-supervised learning strategies within a unified training pipeline. Instead of relying on a single learning approach or fixed strategy weights, ADAS-WSL adaptively evaluates and combines different strategies based on training behavior and class distribution.

It incorporates noise estimation, confidence-based pseudo-label selection, adaptive strategy weighting, and class-aware loss optimization to improve learning reliability across different datasets.

The framework also provides interactive Streamlit applications for exploring experimental results, evaluating trained models, and performing image inference.

---

## Key Features

- **Adaptive Strategy Selection:** Dynamically adjusts the contribution of different learning strategies during training.
- **Noise-Aware Learning:** Identifies potentially noisy samples and adjusts their influence on model optimization.
- **Confidence-Based Pseudo-Labeling:** Uses adaptive class-specific thresholds to select reliable pseudo-labels.
- **Class Distribution Alignment:** Monitors differences between expected and predicted class distributions.
- **Multiple Learning Strategies:** Supports supervised learning, pseudo-labeling, consistency regularization, and co-training.
- **Interactive Dashboards:** Provides interfaces for exploring training performance and testing trained models.
- **Multi-Dataset Support:** Enables experiments across several image classification datasets.

---

## Core Framework Components

ADAS-WSL uses four major components to make the training process adaptive and more robust.

### 1. Wrong Event Noise Estimator (WENE)

WENE monitors the historical prediction behavior of individual training samples to estimate their reliability.

It uses a Bayesian Gaussian Mixture Model (BGMM) to distinguish potentially clean and noisy samples based on their prediction incorrectness history. The resulting sample-level weights help reduce the influence of unreliable training examples.

### 2. Self-Adaptive Class Threshold (SACT)

SACT maintains dynamically updated confidence thresholds for individual classes.

Using Exponential Moving Average (EMA) confidence statistics, it adjusts pseudo-label selection thresholds according to the model's learning progress. This helps filter unreliable pseudo-labels while accounting for differences in class-level confidence.

### 3. Proportion Aligned Strategy Weighting (PASW)

PASW dynamically determines the contribution of different learning strategies during training.

It evaluates the difference between expected and predicted class distributions using Kullback–Leibler (KL) divergence. This information is used to adjust strategy weights and support better class distribution alignment.

### 4. Dual Axis Loss

The Dual Axis Loss component combines classification objectives with adaptive class-aware optimization.

It aims to improve learning stability and reduce the impact of noisy or imbalanced training data by considering both sample-level reliability and class-level learning behavior.

---

## Datasets and Model Architectures

### Supported Datasets

The framework includes support for the following image classification datasets:

| Dataset    | Description                                               |
| ---------- | --------------------------------------------------------- |
| CIFAR-100  | Natural image classification with 100 classes             |
| CIFAR-10   | Natural image classification with 10 classes              |
| CIFAR-10N  | CIFAR-10 images with real-world human annotation noise    |
| SVHN       | Street View House Numbers dataset                         |
| Animal-10N | Animal image classification with noisy labels             |
| STL-10     | Image classification dataset with limited labeled samples |
| MNIST      | Handwritten digit recognition                             |

### Supported Model Architectures

| Architecture | Description                                                                                  |
| ------------ | -------------------------------------------------------------------------------------------- |
| SimpleCNN    | Custom convolutional neural network with batch normalization, dropout, and residual pathways |
| ResNet       | Residual network architectures for image classification                                      |
| MLP          | Multi-Layer Perceptron baseline model                                                        |

---

## Project Structure

```text
WSL-Framework-main/
│
├── README.md
├── requirements.txt
├── setup.py
├── wsl_streamlit_app.py
├── wsl_inference_app.py
├── run_matrix_experiments.py
├── LICENSE
│
└── src/
    ├── adas_wsl/
    │   └── Core framework components
    │       ├── WENE
    │       ├── SACT
    │       ├── PASW
    │       └── DualAxisLoss
    │
    ├── data/
    │   └── Dataset loaders and preprocessing
    │
    ├── models/
    │   └── Model architectures and noise-robust losses
    │
    ├── training/
    │   └── Training loop implementations
    │
    ├── evaluation/
    │   └── Model evaluation utilities
    │
    ├── utils/
    │   └── Metrics and visualization utilities
    │
    └── tests/
        └── test_adas_wsl_models.py
```

---

## Interactive Applications

The project includes two Streamlit-based applications to make experimentation and model evaluation easier.

### 1. Framework Dashboard

**File:** `wsl_streamlit_app.py`

The framework dashboard provides an interactive environment for exploring training experiments and model performance.

Features include:

- Visualization of training and validation curves.
- Performance evaluation using Accuracy, Precision, Recall, and F1-score.
- Confusion matrix visualization.
- Comparison of different learning strategies against baseline models.
- Experiment simulations with training performance monitoring.

### 2. Image Inference Interface

**File:** `wsl_inference_app.py`

The inference application allows users to evaluate trained models through an interactive interface.

Features include:

- Uploading images for model predictions.
- Selecting supported datasets and model architectures.
- Exploring available learning strategies.
- Test-Time Augmentation (TTA) support.
- Temperature calibration visualizations.

### Launching the Applications

Install the required dependencies and run either application:

```bash
# Framework Dashboard
streamlit run wsl_streamlit_app.py

# Image Inference Interface
streamlit run wsl_inference_app.py
```

---

## Running Experiments

### 1. Install Dependencies

Clone the repository and install the required Python packages.

```bash
git clone <repository-url>
cd WSL-Framework-main

pip install -r requirements.txt
```

### 2. Train a Model

Use the training script to execute an experiment with a selected dataset, architecture, and learning strategy.

```bash
python src/train.py \
    --dataset cifar100 \
    --model_type simple_cnn \
    --strategy adas_wsl \
    --epochs 50 \
    --batch_size 128
```

### 3. Available Learning Strategies

| Strategy          | Description                                            |
| ----------------- | ------------------------------------------------------ |
| `baseline`        | Standard supervised learning                           |
| `pseudo_labeling` | Learning through model-generated pseudo-labels         |
| `consistency`     | Consistency-based regularization                       |
| `co_training`     | Peer learning using two models                         |
| `combined`        | Combination of multiple strategies using fixed weights |
| `adas_wsl`        | Adaptive strategy weighting using PASW                 |

### 4. Run Multiple Experiments

To automate experiments across different dataset, architecture, and strategy combinations, execute:

```bash
python run_matrix_experiments.py
```

---

## Testing and Validation

The repository includes a testing suite to verify the behavior of the framework's major components.

**Test file:** `src/tests/test_adas_wsl_models.py`

The test suite covers:

- Model architecture validation.
- Loss function behavior.
- WENE noise estimation.
- SACT confidence threshold updates.
- PASW strategy weighting.
- Unit, integration, and boundary test cases.

Test cases also include structured metadata such as test case numbers, descriptions, and expected outputs for systematic verification.

### Execute Tests

```bash
python -m unittest src/tests/test_adas_wsl_models.py
```

---

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **Machine Learning:** Scikit-learn
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Interactive Applications:** Streamlit
- **Model Architectures:** CNN, ResNet, MLP
- **Statistical Methods:** Bayesian Gaussian Mixture Models, Exponential Moving Average, KL Divergence

---

## Project Objective

The primary objective of ADAS-WSL is to explore how multiple weakly supervised learning strategies can work together through adaptive selection and weighting.

By combining sample reliability estimation, class-wise confidence adaptation, distribution alignment, and adaptive loss optimization, the framework aims to provide a flexible approach to image classification under noisy labels and limited supervision.

The project also establishes a common experimental environment for comparing individual learning strategies with adaptive combinations across multiple datasets.

---

**ADAS-WSL – Making weakly supervised learning more adaptive, reliable, and flexible.**

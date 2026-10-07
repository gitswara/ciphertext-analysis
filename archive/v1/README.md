# Short Ciphertext Analysis using Classical and Quantum Machine Learning

A modular machine learning framework for identifying the encryption family of **extremely short (20–30 character) ciphertexts**, where conventional statistical cryptanalysis becomes unreliable.

This project investigates whether machine learning can identify the underlying classical cipher from very limited ciphertext by learning statistical signatures rather than performing direct decryption. The framework benchmarks both **classical** and **quantum** machine learning approaches under identical experimental conditions.

---

## Motivation

Classical cryptanalysis algorithms such as:

- Friedman Index of Coincidence
- Kasiski Examination
- Chi-Square Analysis
- Playfair Hill Climbing

typically require significantly longer ciphertexts and often assume the cipher family is already known.

This work addresses a more challenging problem:

> **Given only 20–30 encrypted characters, determine whether the ciphertext was generated using a monoalphabetic, polyalphabetic, or digraphic cipher.**

---

## Supported Cipher Families

| Family | Cipher |
|---------|--------|
| Monoalphabetic | Caesar |
| Polyalphabetic | Vigenère |
| Digraphic | Playfair |

Random encryption keys are generated for every sample during dataset creation.

---

## Project Structure

```text
ciphertext_analysis/
│
├── core/
│   ├── features/          # Statistical feature extraction
│   ├── decryptors/        # Cipher-specific decryptors
│   ├── validators/        # Language validation
│   ├── pipeline.py
│   └── registry.py
│
├── experiments/
│   ├── classical/
│   ├── quantum/
│   ├── analysis/
│   └── data/
│
├── data/                  # Generated datasets
├── models/                # Trained models
├── results/               # Evaluation results and figures
├── scripts/
│
├── demo_pipeline.py
├── config.yaml
└── requirements.txt
```

---

## Dataset

The dataset consists of:

- **60,000 ciphertexts**
- **20,000 samples per cipher family**
- **20–30 characters per sample**
- Random encryption keys
- 70/10/20 train-validation-test split
- 5-fold stratified cross-validation

Unlike much of the existing literature, the dataset does **not** rely on fixed encryption keys, reducing the possibility of learning key-specific transformations instead of cipher-family characteristics.

---

## Feature Engineering

The framework extracts domain-specific statistical features including:

- Index of Coincidence
- Shannon Entropy
- Chi-Square Statistics
- Letter Frequency Profiles
- Bigram Statistics
- Autocorrelation
- Periodicity Features
- Caesar Decode Statistics
- Trigram Log-Likelihood
- Quadgram Log-Likelihood
- Playfair Structural Invariants
- Multi-period IC Profiles

These engineered features provide discriminative signatures even when ciphertext length is substantially below the operating range of conventional cryptanalysis.

---

## Classical Models

Implemented classical classifiers include:

- Logistic Regression
- Random Forest
- Histogram Gradient Boosting
- Multi-Layer Perceptron
- Stacking Ensemble

---

## Quantum Models

The repository includes multiple quantum learning experiments exploring:

- Quantum Kernels
- Data Reuploading
- Parameterized Quantum Circuits
- EfficientSU2
- Domain-Specific Cipher Feature Maps

These experiments investigate whether problem-specific quantum encodings improve classification performance under low-data conditions.

---

## Repository Layout

### Feature Extraction

```
core/features/
```

Extracts statistical signatures from ciphertext.

### Decryptors

```
core/decryptors/
```

Implements cipher-specific decryption methods.

### Experiments

```
experiments/
```

Contains training, evaluation, benchmarking, ablation studies, and analysis.

### Results

```
results/
```

Stores trained evaluation metrics, plots, confusion matrices, and feature importance analyses.

---

## Running the Project

Install dependencies

```bash
pip install -r requirements.txt
```

Run the demonstration pipeline

```bash
python demo_pipeline.py
```

Train classical models

```bash
python -m experiments.classical.train_classical
```

Train quantum models

```bash
python -m experiments.quantum.train_q5_cipher_map
```

Generate datasets

```bash
python -m experiments.data.generate_dataset
```

---

## Current Results

- 85.6% classification accuracy on 20–30 character ciphertexts
- Near-perfect monoalphabetic classification
- Random-key evaluation
- Comparative study of classical and quantum machine learning models
- Analysis of low-data learning behavior

---

## Research Status

This repository accompanies an ongoing research project investigating machine learning methods for short ciphertext identification. The work has been presented at Northeastern University's **Research, Innovation and Scholarship Expo (RISE)** and is currently being prepared for conference submission.

---

## Citation

If you use this repository or build upon this work, please cite the accompanying paper (coming soon).

---

## Author

**Swara Kadam**

B.S. Computer Science and Mathematics  
Northeastern University

Email: swara.awsm@gmail.com

LinkedIn: https://www.linkedin.com/in/swara-kadam-0754042b2/

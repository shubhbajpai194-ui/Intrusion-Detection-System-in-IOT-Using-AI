# Intrusion Detection System in IoT Using AI

## Overview
This project implements an AI-based Intrusion Detection System (IDS) for IoT networks. The system uses machine learning and deep learning techniques to identify malicious activities and network attacks.

## Features
- Data Preprocessing
- Dataset Preparation
- Model Training
- Intrusion Detection
- Accuracy Visualization

## Project Structure

```
src/
├── model.py
├── prepare_dataset.py
├── preprocessing.py
└── train.py

main.py
requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Dataset
The dataset is excluded from this repository and should be downloaded separately.

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
# Intrusion Detection System in IoT Using AI

## Summary

This project presents an AI-powered Intrusion Detection System (IDS) for securing Internet of Things (IoT) networks against cyber threats. The proposed solution combines Convolutional Neural Networks (CNN) and Long Short-Term Memory (LSTM) networks to identify malicious network activities in real time.

The CNN layer extracts important traffic features from network data, while the LSTM layer learns temporal attack patterns to improve intrusion detection performance. The system is trained and evaluated using the UNSW-NB15 and IoT intrusion datasets.

### Key Features

* Hybrid CNN-LSTM Deep Learning Architecture
* Network Traffic Classification
* Data Preprocessing and Normalization
* Real-Time Intrusion Detection
* Accuracy and Performance Visualization
* Lightweight Design for IoT Environments

### Technologies Used

* Python
* TensorFlow / Keras
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib

### Workflow

1. Dataset Preparation
2. Data Cleaning and Preprocessing
3. Feature Normalization
4. CNN-LSTM Model Training
5. Intrusion Classification
6. Performance Evaluation

### Objective

The primary objective of this project is to develop a lightweight and accurate intrusion detection system capable of identifying cyberattacks in IoT environments while maintaining low computational overhead.

### Future Scope

* Federated Learning Integration
* Explainable AI (XAI)
* Edge Deployment Optimization
* Zero-Day Attack Detection
* Adversarial Attack Resistance

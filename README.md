# Facial Emotion Recognition using DenseNet

## Overview

This project implements a Facial Emotion Recognition (FER) system using a Dense Convolutional Neural Network (DenseNet) architecture. The notebook demonstrates the complete deep learning workflow, including data preprocessing, model construction, training, evaluation, and performance visualization.

The primary objective is to classify human facial expressions into predefined emotion categories using deep learning techniques.

---

## Features

- End-to-end deep learning pipeline
- Data preprocessing and augmentation
- DenseNet-based CNN architecture
- Model training with validation monitoring
- Performance evaluation using multiple metrics
- Visualization of training history
- Confusion matrix and classification report generation

---

## Dataset

The model is trained on a labeled facial emotion dataset containing grayscale facial images categorized into multiple emotional classes.

Typical emotion categories include:

- Angry  
- Disgust  
- Fear  
- Happy  
- Sad  
- Surprise  
- Neutral  

### Preprocessing Steps

- Image resizing
- Normalization (pixel scaling)
- Reshaping for CNN input
- One-hot encoding of labels
- Train-validation split

---

## Model Architecture

The core of this project is a DenseNet-based Convolutional Neural Network.

### Why DenseNet?

DenseNet improves information flow between layers by connecting each layer to every other layer in a feed-forward manner. This provides:

- Efficient feature reuse
- Strong gradient propagation
- Reduced vanishing gradient problem
- Improved parameter efficiency

### Architecture Components

- Convolutional layers
- Dense blocks
- Batch Normalization
- ReLU activation functions
- Pooling layers
- Fully connected classification head
- Softmax output layer

---

## Training Configuration

The model is compiled with:

- Loss Function: Categorical Crossentropy  
- Optimizer: Adam  
- Metrics: Accuracy  

Training includes:

- Mini-batch gradient descent
- Validation monitoring
- Performance tracking per epoch
- Optional callbacks such as EarlyStopping

---

## Evaluation

Model performance is evaluated using:

- Training accuracy and validation accuracy
- Training loss and validation loss
- Confusion matrix
- Classification report (precision, recall, F1-score)
- Accuracy and loss curves visualization

These metrics help assess model generalization and detect overfitting.

---

## Installation

Install the required dependencies before running the notebook:

```bash
pip install tensorflow keras numpy pandas matplotlib seaborn scikit-learn opencv-python
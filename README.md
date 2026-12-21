# CNN from Scratch using NumPy

## Project Overview

This project implements a Convolutional Neural Network (CNN) from scratch using Python and NumPy, without using deep learning frameworks such as TensorFlow, PyTorch, or Keras.

The project uses the MNIST handwritten digit dataset to classify images into 10 classes (digits 0–9).

Two CNN architectures are implemented and compared:

1. **CNN with Flatten:** Uses a Flatten layer before the fully connected layers.
2. **CNN with Global Average Pooling (GAP):** Uses Global Average Pooling instead of Flatten to reduce the number of trainable parameters.

## Technologies Used

- Python
- NumPy
- Matplotlib
- MNIST Dataset

## CNN Architecture

Both models use the same convolutional feature extraction layers.

### Common Feature Extraction

- Input: 28 × 28 grayscale image
- Convolution Layer 1: 8 filters (3 × 3)
- ReLU Activation
- Max Pooling (2 × 2)
- Convolution Layer 2: 16 filters (3 × 3)
- ReLU Activation
- Max Pooling (2 × 2)

### Model 1: CNN with Flatten

- Flatten
- Fully Connected Layer: 400 → 64
- ReLU Activation
- Output Layer: 64 → 10
- Softmax

### Model 2: CNN with Global Average Pooling

- Global Average Pooling
- Fully Connected Layer: 16 → 64
- ReLU Activation
- Output Layer: 64 → 10
- Softmax

## Key Implementations

The project implements the following operations using NumPy:

- Convolution
- ReLU activation
- Max pooling
- Flatten
- Global Average Pooling
- Fully connected layers
- Softmax
- Cross-entropy loss
- Backpropagation
- Gradient calculation
- Parameter updates
- Mini-batch training

## Dataset

The project uses the MNIST handwritten digit dataset.

- Training images: 20,000
- Testing images: 10,000
- Image dimensions: 28 × 28
- Number of classes: 10

The dataset is loaded from the original MNIST IDX files.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd CNN-MNIST-From-Scratch
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Place the MNIST IDX dataset files inside the `dataset/` directory.

Run:

```bash
python train.py
```

Both CNN architectures will be trained and evaluated using the same training and testing datasets.

## Training Configuration

The current training configuration:

- Training samples: 20,000
- Testing samples: 10,000
- Epochs: 5
- Batch size: 32
- Learning rate: 0.01

## Results

The project compares both architectures based on:

- Number of trainable parameters
- Training loss
- Training accuracy
- Testing loss
- Testing accuracy

Results are saved in the `output/` directory.

## Learning Objective

The main objective is to understand how CNNs work internally by implementing the forward pass, backpropagation, gradient calculations, and parameter updates without relying on deep learning frameworks.

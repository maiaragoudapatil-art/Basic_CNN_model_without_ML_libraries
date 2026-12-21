
import numpy as np

from src.data_loader import load_mnist
from src.preprocessing import preprocess_images
from src.convolution import conv2d
from src.activation import relu
from src.pooling import max_pool2d


# Load and preprocess MNIST
train_images, train_labels, _, _ = load_mnist()
images = preprocess_images(train_images[:2])

# First convolution layer: 1 input channel, 8 filters
filters1 = np.random.randn(8, 1, 3, 3).astype(np.float32) * 0.1
biases1 = np.zeros(8, dtype=np.float32)

# First convolution block
output = conv2d(images, filters1, biases1)
output = relu(output)
output = max_pool2d(output)

print("After first block:", output.shape)


# Second convolution layer: 8 input channels, 16 filters
filters2 = np.random.randn(16, 8, 3, 3).astype(np.float32) * 0.1
biases2 = np.zeros(16, dtype=np.float32)

# Second convolution block
output = conv2d(output, filters2, biases2)
output = relu(output)
output = max_pool2d(output)

print("After second block:", output.shape)


import numpy as np

from src.data_loader import load_mnist
from src.preprocessing import preprocess_images
from src.convolution import conv2d


# Load and preprocess MNIST
train_images, train_labels, _, _ = load_mnist()
train_images = preprocess_images(train_images)

# Select one image
image = train_images[:1]

# Create 8 filters, each of size 3x3
filters = np.random.randn(8, 1, 3, 3).astype(np.float32)
biases = np.zeros(8, dtype=np.float32)

# Apply convolution
output = conv2d(
    image,
    filters,
    biases,
    stride=1,
    padding=0
)

print("Input shape:", image.shape)
print("Number of filters:", filters.shape[0])
print("Output shape:", output.shape)

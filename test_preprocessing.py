
from src.data_loader import load_mnist
from src.preprocessing import preprocess_images, preprocess_labels

# Load dataset
train_images, train_labels, test_images, test_labels = load_mnist()

# Preprocess images
train_images = preprocess_images(train_images)
test_images = preprocess_images(test_images)

# Preprocess labels
train_labels = preprocess_labels(train_labels)
test_labels = preprocess_labels(test_labels)

# Display results
print("Training images shape:", train_images.shape)
print("Testing images shape:", test_images.shape)

print("Training labels shape:", train_labels.shape)
print("Testing labels shape:", test_labels.shape)

print("Image data type:", train_images.dtype)
print("Minimum pixel value:", train_images.min())
print("Maximum pixel value:", train_images.max())

print("First image shape:", train_images[0].shape)
print("First image label:", train_labels[0])

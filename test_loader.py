
from src.data_loader import load_mnist

train_images, train_labels, test_images, test_labels = load_mnist()

print("Training images:", train_images.shape)
print("Training labels:", train_labels.shape)

print("Testing images:", test_images.shape)
print("Testing labels:", test_labels.shape)

print("First training label:", train_labels[0])
print("First image pixel values:\n", train_images[0])

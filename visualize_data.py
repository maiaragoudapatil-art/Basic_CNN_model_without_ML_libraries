
import matplotlib.pyplot as plt
from src.data_loader import load_mnist

train_images, train_labels, test_images, test_labels = load_mnist()

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(train_images[i], cmap="gray")
    plt.title(f"Label: {train_labels[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()

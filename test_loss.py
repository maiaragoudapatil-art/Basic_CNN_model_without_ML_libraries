
import numpy as np

from src.loss import cross_entropy_loss


# Example probabilities for two images
probabilities = np.array([
    [0.02, 0.03, 0.05, 0.04, 0.06,
     0.60, 0.03, 0.05, 0.07, 0.05],

    [0.10, 0.05, 0.10, 0.05, 0.05,
     0.10, 0.05, 0.30, 0.10, 0.10]
], dtype=np.float32)

# Actual labels
labels = np.array([5, 7])

# Calculate loss
loss = cross_entropy_loss(probabilities, labels)

print("Actual labels:", labels)
print("Predicted labels:", np.argmax(probabilities, axis=1))
print("Cross-Entropy Loss:", loss)

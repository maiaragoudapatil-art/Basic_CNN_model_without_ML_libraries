
import numpy as np

from src.fully_connected import FullyConnected
from src.softmax import softmax


# Simulate output from the previous layer
inputs = np.random.randn(2, 64).astype(np.float32)

# Output layer: 64 -> 10
output_layer = FullyConnected(64, 10)

# Generate 10 class scores
logits = output_layer.forward(inputs)

# Convert scores into probabilities
probabilities = softmax(logits)

# Predicted digit for each image
predictions = np.argmax(probabilities, axis=1)

print("Logits shape:", logits.shape)
print("Probability shape:", probabilities.shape)

print("\nProbabilities:")
print(probabilities)

print("\nSum of probabilities:")
print(np.sum(probabilities, axis=1))

print("\nPredicted digits:")
print(predictions)


import numpy as np

from src.fully_connected import FullyConnected


# Simulate flattened output from CNN
inputs = np.random.randn(2, 400).astype(np.float32)

# Create fully connected layer: 400 inputs -> 64 neurons
fc = FullyConnected(400, 64)

# Forward pass
output = fc.forward(inputs)

print("Input shape:", inputs.shape)
print("Weight shape:", fc.weights.shape)
print("Bias shape:", fc.biases.shape)
print("Output shape:", output.shape)

print("Total parameters:",
      fc.weights.size + fc.biases.size)

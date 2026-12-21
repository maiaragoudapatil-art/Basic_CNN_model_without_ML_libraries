
import numpy as np

from src.activation import relu

# Example convolution output
feature_map = np.array([
    [-2, 5, -1],
    [ 3, -4, 7],
    [-6, 2, 4]
], dtype=np.float32)

# Apply ReLU
activated_output = relu(feature_map)

print("Before ReLU:")
print(feature_map)

print("\nAfter ReLU:")
print(activated_output)

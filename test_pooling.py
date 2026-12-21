
import numpy as np

from src.pooling import max_pool2d

# Create a 4x4 feature map
feature_map = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 2, 8, 3],
    [4, 1, 2, 9]
], dtype=np.float32)

# Add batch and channel dimensions
feature_map = feature_map.reshape(1, 1, 4, 4)

# Apply max pooling
output = max_pool2d(
    feature_map,
    pool_size=2,
    stride=2
)

print("Input shape:", feature_map.shape)
print("Output shape:", output.shape)

print("\nPooled output:")
print(output[0, 0])



import numpy as np

from src.flatten import flatten


# Simulate the output of our second pooling layer
feature_maps = np.random.randn(
    2, 16, 5, 5
).astype(np.float32)

# Apply flatten
flattened = flatten(feature_maps)

print("Before flatten:", feature_maps.shape)
print("After flatten:", flattened.shape)

print("Features per image:", flattened.shape[1])

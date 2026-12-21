
import numpy as np

from src.backpropagation import (
    softmax_cross_entropy_backward,
    fully_connected_backward,
    relu_backward,
    max_pool2d_backward,
    flatten_backward,
    global_average_pooling,
    global_average_pooling_backward,
    conv2d_backward,
    update_parameters
)


# ==========================================
# 1. OUTPUT GRADIENT
# ==========================================

probabilities = np.array([
    [0.1, 0.2, 0.7],
    [0.6, 0.3, 0.1]
], dtype=np.float32)

labels = np.array([2, 0])

d_output = softmax_cross_entropy_backward(
    probabilities, labels
)

print("Output gradient:", d_output.shape)


# ==========================================
# 2. FULLY CONNECTED BACKWARD
# ==========================================

inputs = np.random.randn(2, 4).astype(np.float32)

weights = np.random.randn(4, 3).astype(np.float32)

d_output = np.random.randn(2, 3).astype(np.float32)

d_inputs, d_weights, d_biases = fully_connected_backward(
    inputs, weights, d_output
)

print("\nFully connected backward:")
print("Input gradient:", d_inputs.shape)
print("Weight gradient:", d_weights.shape)
print("Bias gradient:", d_biases.shape)


# ==========================================
# 3. RELU BACKWARD
# ==========================================

relu_inputs = np.array([
    [-2, 3],
    [4, -1]
], dtype=np.float32)

relu_gradients = np.ones_like(relu_inputs)

relu_result = relu_backward(
    relu_inputs, relu_gradients
)

print("\nReLU backward:")
print(relu_result)


# ==========================================
# 4. MAX POOLING BACKWARD
# ==========================================

pool_inputs = np.array([
    [
        [
            [1, 5, 2, 3],
            [4, 2, 6, 1],
            [7, 2, 3, 4],
            [1, 8, 5, 2]
        ]
    ]
], dtype=np.float32)

pool_gradients = np.ones((1, 1, 2, 2), dtype=np.float32)

pool_result = max_pool2d_backward(
    pool_inputs,
    pool_gradients
)

print("\nMax pooling backward:")
print(pool_result)


# ==========================================
# 5. FLATTEN BACKWARD
# ==========================================

flatten_gradient = np.ones((2, 400), dtype=np.float32)

original_shape = (2, 16, 5, 5)

flatten_result = flatten_backward(
    flatten_gradient,
    original_shape
)

print("\nFlatten backward:", flatten_result.shape)


# ==========================================
# 6. GLOBAL AVERAGE POOLING
# ==========================================

gap_inputs = np.random.randn(
    2, 16, 5, 5
).astype(np.float32)

gap_output = global_average_pooling(gap_inputs)

print("\nGlobal Average Pooling:")
print("Output shape:", gap_output.shape)

gap_gradient = np.ones_like(gap_output)

gap_result = global_average_pooling_backward(
    gap_gradient,
    gap_inputs.shape
)

print("Backward shape:", gap_result.shape)


# ==========================================
# 7. CONVOLUTION BACKWARD
# ==========================================

conv_inputs = np.random.randn(
    2, 1, 28, 28
).astype(np.float32)

filters = np.random.randn(
    8, 1, 3, 3
).astype(np.float32)

conv_gradients = np.random.randn(
    2, 8, 26, 26
).astype(np.float32)

d_inputs, d_filters, d_biases = conv2d_backward(
    conv_inputs,
    filters,
    conv_gradients
)

print("\nConvolution backward:")
print("Input gradient:", d_inputs.shape)
print("Filter gradient:", d_filters.shape)
print("Bias gradient:", d_biases.shape)


# ==========================================
# 8. UPDATE PARAMETERS
# ==========================================

learning_rate = 0.01

weights = np.random.randn(4, 3).astype(np.float32)

biases = np.zeros((1, 3), dtype=np.float32)

d_weights = np.ones_like(weights)

d_biases = np.ones_like(biases)

weights, biases = update_parameters(
    weights,
    biases,
    d_weights,
    d_biases,
    learning_rate
)

print("\nParameter update:")
print("Updated weights:", weights.shape)
print("Updated biases:", biases.shape)

print("\nAll backward operation tests completed!")

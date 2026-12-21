
import numpy as np


# ==========================================
# 1. SOFTMAX + CROSS-ENTROPY BACKWARD
# ==========================================

def softmax_cross_entropy_backward(probabilities, labels):
    """
    probabilities: (N, number_of_classes)
    labels:        (N,)
    """

    batch_size = len(labels)

    gradients = probabilities.copy()

    gradients[np.arange(batch_size), labels] -= 1

    gradients /= batch_size

    return gradients


# ==========================================
# 2. FULLY CONNECTED BACKWARD
# ==========================================

def fully_connected_backward(inputs, weights, d_output):
    """
    inputs:   (N, input_size)
    weights:  (input_size, output_size)
    d_output: (N, output_size)
    """

    d_weights = np.dot(inputs.T, d_output)

    d_biases = np.sum(d_output, axis=0, keepdims=True)

    d_inputs = np.dot(d_output, weights.T)

    return d_inputs, d_weights, d_biases


# ==========================================
# 3. RELU BACKWARD
# ==========================================

def relu_backward(inputs, d_output):

    d_inputs = d_output * (inputs > 0)

    return d_inputs


# ==========================================
# 4. MAX POOLING BACKWARD
# ==========================================

def max_pool2d_backward(inputs, d_output, pool_size=2, stride=2):

    N, C, H, W = inputs.shape

    d_inputs = np.zeros_like(inputs)

    H_out = d_output.shape[2]
    W_out = d_output.shape[3]

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):

                    h_start = i * stride
                    w_start = j * stride

                    region = inputs[
                        n, c,
                        h_start:h_start + pool_size,
                        w_start:w_start + pool_size
                    ]

                    # Find position of maximum value
                    max_position = np.unravel_index(
                        np.argmax(region),
                        region.shape
                    )

                    max_h = h_start + max_position[0]
                    max_w = w_start + max_position[1]

                    # Send gradient to maximum position
                    d_inputs[n, c, max_h, max_w] += d_output[n, c, i, j]

    return d_inputs


# ==========================================
# 5. FLATTEN BACKWARD
# ==========================================

def flatten_backward(d_output, original_shape):

    d_inputs = d_output.reshape(original_shape)

    return d_inputs


# ==========================================
# 6. GLOBAL AVERAGE POOLING FORWARD
# ==========================================

def global_average_pooling(inputs):

    output = np.mean(inputs, axis=(2, 3))

    return output


# ==========================================
# 7. GLOBAL AVERAGE POOLING BACKWARD
# ==========================================

def global_average_pooling_backward(d_output, original_shape):

    N, C, H, W = original_shape

    d_inputs = np.ones(original_shape, dtype=d_output.dtype)

    d_inputs *= d_output[:, :, np.newaxis, np.newaxis] / (H * W)

    return d_inputs


# ==========================================
# 8. CONVOLUTION BACKWARD
# ==========================================

def conv2d_backward(inputs, filters, d_output, stride=1, padding=0):

    N, C_in, H, W = inputs.shape

    C_out, _, K, _ = filters.shape

    # Apply the same padding as the forward pass
    if padding > 0:
        padded_inputs = np.pad(
            inputs,
            ((0, 0), (0, 0),
             (padding, padding), (padding, padding)),
            mode="constant"
        )
    else:
        padded_inputs = inputs

    # Extract input windows
    windows = np.lib.stride_tricks.sliding_window_view(
        padded_inputs,
        (K, K),
        axis=(2, 3)
    )

    windows = windows[:, :, ::stride, ::stride, :, :]

    # Gradient of filters
    d_filters = np.einsum(
        "nfhw,nchwkl->fckl",
        d_output,
        windows
    )

    # Gradient of biases
    d_biases = np.sum(
        d_output,
        axis=(0, 2, 3)
    )

    # Gradient of input
    d_padded_inputs = np.zeros_like(padded_inputs)

    H_out = d_output.shape[2]
    W_out = d_output.shape[3]

    for i in range(H_out):
        for j in range(W_out):

            h_start = i * stride
            w_start = j * stride

            gradient = np.einsum(
                "nf,fckl->nckl",
                d_output[:, :, i, j],
                filters
            )

            d_padded_inputs[
                :,
                :,
                h_start:h_start + K,
                w_start:w_start + K
            ] += gradient

    # Remove padding from input gradient
    if padding > 0:
        d_inputs = d_padded_inputs[
            :,
            :,
            padding:-padding,
            padding:-padding
        ]
    else:
        d_inputs = d_padded_inputs

    return d_inputs, d_filters, d_biases


# ==========================================
# 9. UPDATE PARAMETERS
# ==========================================

def update_parameters(weights, biases, d_weights, d_biases, learning_rate):

    weights -= learning_rate * d_weights

    biases -= learning_rate * d_biases

    return weights, biases

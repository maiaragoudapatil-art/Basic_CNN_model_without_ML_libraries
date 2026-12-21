
import numpy as np

from src.activation import relu
from src.pooling import max_pool2d
from src.flatten import flatten
from src.softmax import softmax

from src.backpropagation import (
    softmax_cross_entropy_backward,
    fully_connected_backward,
    relu_backward,
    max_pool2d_backward,
    flatten_backward,
    global_average_pooling,
    global_average_pooling_backward
)


# =====================================================
# CONVOLUTION FORWARD
# =====================================================

def conv_forward(inputs, filters, biases, stride=1, padding=0):

    if padding > 0:
        padded = np.pad(
            inputs,
            ((0, 0), (0, 0),
             (padding, padding), (padding, padding)),
            mode="constant"
        )
    else:
        padded = inputs

    kernel_size = filters.shape[2]

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (kernel_size, kernel_size),
        axis=(2, 3)
    )

    windows = windows[:, :, ::stride, ::stride, :, :]

    output = np.einsum(
        "nchwkl,fckl->nfhw",
        windows,
        filters
    )

    output += biases.reshape(1, -1, 1, 1)

    return output


# =====================================================
# CONVOLUTION BACKWARD
# =====================================================

def conv_backward(inputs, filters, d_output, stride=1, padding=0):

    N, C_in, H, W = inputs.shape
    C_out, _, K, _ = filters.shape

    if padding > 0:
        padded = np.pad(
            inputs,
            ((0, 0), (0, 0),
             (padding, padding), (padding, padding)),
            mode="constant"
        )
    else:
        padded = inputs

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (K, K),
        axis=(2, 3)
    )

    windows = windows[:, :, ::stride, ::stride, :, :]

    # Calculate filter gradients
    d_filters = np.einsum(
        "nfhw,nchwkl->fckl",
        d_output,
        windows
    )

    # Calculate bias gradients
    d_biases = np.sum(
        d_output,
        axis=(0, 2, 3)
    )

    # Calculate input gradients
    d_padded = np.zeros_like(padded)

    H_out = d_output.shape[2]
    W_out = d_output.shape[3]

    for ki in range(K):
        for kj in range(K):

            contribution = np.einsum(
                "nfhw,fc->nchw",
                d_output,
                filters[:, :, ki, kj]
            )

            d_padded[
                :,
                :,
                ki:ki + stride * H_out:stride,
                kj:kj + stride * W_out:stride
            ] += contribution

    if padding > 0:
        d_inputs = d_padded[
            :,
            :,
            padding:-padding,
            padding:-padding
        ]
    else:
        d_inputs = d_padded

    return d_inputs, d_filters, d_biases


# =====================================================
# CNN MODEL
# =====================================================

class CNN:

    def __init__(self, architecture="flatten"):

        if architecture not in ["flatten", "gap"]:
            raise ValueError(
                "Architecture must be 'flatten' or 'gap'."
            )

        self.architecture = architecture

        # ---------------------------------------------
        # CONVOLUTION LAYER 1
        # Input:  (N, 1, 28, 28)
        # Output: (N, 8, 26, 26)
        # ---------------------------------------------

        self.conv1_filters = (
            np.random.randn(8, 1, 3, 3)
            * np.sqrt(2.0 / 9)
        ).astype(np.float32)

        self.conv1_biases = np.zeros(
            8, dtype=np.float32
        )

        # ---------------------------------------------
        # CONVOLUTION LAYER 2
        # Input:  (N, 8, 13, 13)
        # Output: (N, 16, 11, 11)
        # ---------------------------------------------

        self.conv2_filters = (
            np.random.randn(16, 8, 3, 3)
            * np.sqrt(2.0 / (8 * 9))
        ).astype(np.float32)

        self.conv2_biases = np.zeros(
            16, dtype=np.float32
        )

        # ---------------------------------------------
        # CLASSIFICATION HEAD
        # ---------------------------------------------

        if self.architecture == "flatten":
            head_input_size = 400
        else:
            head_input_size = 16

        # Both architectures use a 64-neuron hidden layer
        self.hidden_weights = (
            np.random.randn(head_input_size, 64)
            * np.sqrt(2.0 / head_input_size)
        ).astype(np.float32)

        self.hidden_biases = np.zeros(
            (1, 64), dtype=np.float32
        )

        # Output layer: 64 -> 10
        self.output_weights = (
            np.random.randn(64, 10)
            * np.sqrt(2.0 / 64)
        ).astype(np.float32)

        self.output_biases = np.zeros(
            (1, 10), dtype=np.float32
        )

        self.cache = {}

    # =================================================
    # FORWARD PASS
    # =================================================

    def forward(self, inputs):

        # BLOCK 1
        conv1 = conv_forward(
            inputs,
            self.conv1_filters,
            self.conv1_biases
        )

        relu1 = relu(conv1)

        pool1 = max_pool2d(relu1)

        # BLOCK 2
        conv2 = conv_forward(
            pool1,
            self.conv2_filters,
            self.conv2_biases
        )

        relu2 = relu(conv2)

        pool2 = max_pool2d(relu2)

        # CLASSIFICATION HEAD
        if self.architecture == "flatten":

            head_input = flatten(pool2)

        else:

            # No Flatten operation in GAP architecture
            head_input = global_average_pooling(pool2)

        hidden = (
            np.dot(head_input, self.hidden_weights)
            + self.hidden_biases
        )

        hidden_relu = relu(hidden)

        logits = (
            np.dot(hidden_relu, self.output_weights)
            + self.output_biases
        )

        probabilities = softmax(logits)

        # Store intermediate values for backpropagation
        self.cache = {
            "inputs": inputs,
            "conv1": conv1,
            "relu1": relu1,
            "pool1": pool1,
            "conv2": conv2,
            "relu2": relu2,
            "pool2": pool2,
            "head_input": head_input,
            "hidden": hidden,
            "hidden_relu": hidden_relu
        }

        return probabilities

    # =================================================
    # CROSS-ENTROPY LOSS
    # =================================================

    def calculate_loss(self, probabilities, labels):

        probabilities = np.clip(
            probabilities,
            1e-12,
            1.0
        )

        correct_probabilities = probabilities[
            np.arange(len(labels)), labels
        ]

        return -np.mean(
            np.log(correct_probabilities)
        )

    # =================================================
    # BACKWARD PASS
    # =================================================

    def backward(self, probabilities, labels):

        cache = self.cache

        # OUTPUT LAYER
        d_logits = softmax_cross_entropy_backward(
            probabilities,
            labels
        )

        d_hidden_relu, d_output_weights, d_output_biases = (
            fully_connected_backward(
                cache["hidden_relu"],
                self.output_weights,
                d_logits
            )
        )

        # HIDDEN LAYER
        d_hidden = relu_backward(
            cache["hidden"],
            d_hidden_relu
        )

        d_head_input, d_hidden_weights, d_hidden_biases = (
            fully_connected_backward(
                cache["head_input"],
                self.hidden_weights,
                d_hidden
            )
        )

        # RETURN TO FEATURE MAPS
        if self.architecture == "flatten":

            d_pool2 = flatten_backward(
                d_head_input,
                cache["pool2"].shape
            )

        else:

            d_pool2 = global_average_pooling_backward(
                d_head_input,
                cache["pool2"].shape
            )

        # MAX POOLING 2
        d_relu2 = max_pool2d_backward(
            cache["relu2"],
            d_pool2
        )

        # RELU 2
        d_conv2 = relu_backward(
            cache["conv2"],
            d_relu2
        )

        # CONVOLUTION 2
        d_pool1, d_conv2_filters, d_conv2_biases = (
            conv_backward(
                cache["pool1"],
                self.conv2_filters,
                d_conv2
            )
        )

        # MAX POOLING 1
        d_relu1 = max_pool2d_backward(
            cache["relu1"],
            d_pool1
        )

        # RELU 1
        d_conv1 = relu_backward(
            cache["conv1"],
            d_relu1
        )

        # CONVOLUTION 1
        _, d_conv1_filters, d_conv1_biases = conv_backward(
            cache["inputs"],
            self.conv1_filters,
            d_conv1
        )

        gradients = {
            "conv1_filters": d_conv1_filters,
            "conv1_biases": d_conv1_biases,
            "conv2_filters": d_conv2_filters,
            "conv2_biases": d_conv2_biases,
            "hidden_weights": d_hidden_weights,
            "hidden_biases": d_hidden_biases,
            "output_weights": d_output_weights,
            "output_biases": d_output_biases
        }

        return gradients

    # =================================================
    # UPDATE PARAMETERS
    # =================================================

    def update(self, gradients, learning_rate):

        self.conv1_filters -= (
            learning_rate * gradients["conv1_filters"]
        )

        self.conv1_biases -= (
            learning_rate * gradients["conv1_biases"]
        )

        self.conv2_filters -= (
            learning_rate * gradients["conv2_filters"]
        )

        self.conv2_biases -= (
            learning_rate * gradients["conv2_biases"]
        )

        self.hidden_weights -= (
            learning_rate * gradients["hidden_weights"]
        )

        self.hidden_biases -= (
            learning_rate * gradients["hidden_biases"]
        )

        self.output_weights -= (
            learning_rate * gradients["output_weights"]
        )

        self.output_biases -= (
            learning_rate * gradients["output_biases"]
        )

    # =================================================
    # TRAIN ONE BATCH
    # =================================================

    def train_batch(self, inputs, labels, learning_rate):

        probabilities = self.forward(inputs)

        loss = self.calculate_loss(
            probabilities,
            labels
        )

        gradients = self.backward(
            probabilities,
            labels
        )

        self.update(
            gradients,
            learning_rate
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        accuracy = np.mean(
            predictions == labels
        )

        return loss, accuracy

    # =================================================
    # PREDICTION
    # =================================================

    def predict(self, inputs):

        probabilities = self.forward(inputs)

        return np.argmax(
            probabilities,
            axis=1
        )

    # =================================================
    # PARAMETER COUNT
    # =================================================

    def count_parameters(self):

        parameter_arrays = [
            self.conv1_filters,
            self.conv1_biases,
            self.conv2_filters,
            self.conv2_biases,
            self.hidden_weights,
            self.hidden_biases,
            self.output_weights,
            self.output_biases
        ]

        return sum(
            parameter.size for parameter in parameter_arrays
        )

    # =================================================
    # SAVE MODEL
    # =================================================

    def save(self, file_path):

        np.savez(
            file_path,
            conv1_filters=self.conv1_filters,
            conv1_biases=self.conv1_biases,
            conv2_filters=self.conv2_filters,
            conv2_biases=self.conv2_biases,
            hidden_weights=self.hidden_weights,
            hidden_biases=self.hidden_biases,
            output_weights=self.output_weights,
            output_biases=self.output_biases,
            architecture=np.array(self.architecture)
        )

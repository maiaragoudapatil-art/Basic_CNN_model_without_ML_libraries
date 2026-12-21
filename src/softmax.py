
import numpy as np


def softmax(inputs):
    """
    Convert logits into probabilities.

    Input shape:  (N, 10)
    Output shape: (N, 10)
    """

    # Subtract maximum for numerical stability
    shifted_inputs = inputs - np.max(
        inputs, axis=1, keepdims=True
    )

    # Exponential of each score
    exp_values = np.exp(shifted_inputs)

    # Normalize to get probabilities
    probabilities = exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )

    return probabilities

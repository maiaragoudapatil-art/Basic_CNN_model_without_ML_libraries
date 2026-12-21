
import numpy as np


def relu(inputs):
    """
    ReLU activation function.

    Positive values remain unchanged.
    Negative values become zero.
    """

    return np.maximum(0, inputs)

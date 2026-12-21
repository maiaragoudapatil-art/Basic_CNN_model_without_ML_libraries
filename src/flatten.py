
import numpy as np


def flatten(inputs):
    """
    Flatten feature maps into one-dimensional
    feature vectors for each image.

    Input shape:  (N, C, H, W)
    Output shape: (N, C * H * W)
    """

    N = inputs.shape[0]

    return inputs.reshape(N, -1)

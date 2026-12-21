
import numpy as np


def preprocess_images(images):
    """
    Normalize images and add the channel dimension.

    Input shape:  (N, 28, 28)
    Output shape: (N, 1, 28, 28)
    """

    # Convert pixel values from uint8 to float32
    images = images.astype(np.float32)

    # Normalize pixel values from 0-255 to 0-1
    images = images / 255.0

    # Add channel dimension for grayscale images
    images = images[:, np.newaxis, :, :]

    return images


def preprocess_labels(labels):
    """
    Keep labels as integer class IDs from 0 to 9.
    """
    return labels.astype(np.int64)

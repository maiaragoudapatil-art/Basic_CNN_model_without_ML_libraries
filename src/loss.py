
import numpy as np


def cross_entropy_loss(probabilities, labels):
    """
    Calculate average cross-entropy loss.

    probabilities shape: (N, 10)
    labels shape:        (N,)
    """

    # Prevent log(0)
    probabilities = np.clip(
        probabilities, 1e-12, 1.0
    )

    # Select probability of the correct class
    correct_probabilities = probabilities[
        np.arange(len(labels)), labels
    ]

    # Calculate loss
    loss = -np.mean(np.log(correct_probabilities))

    return loss

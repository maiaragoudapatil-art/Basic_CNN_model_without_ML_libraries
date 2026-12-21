
import numpy as np


def conv2d(images, filters, biases, stride=1, padding=0):
    """
    Perform a 2D convolution operation.

    images shape:  (N, C_in, H, W)
    filters shape: (C_out, C_in, K, K)
    biases shape:  (C_out,)

    Returns:
        output shape: (N, C_out, H_out, W_out)
    """

    N, C_in, H, W = images.shape
    C_out, filter_channels, K, _ = filters.shape

    if C_in != filter_channels:
        raise ValueError("Input channels and filter channels must match.")

    # Add zero padding around image boundaries
    if padding > 0:
        images = np.pad(
            images,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant"
        )

    # Calculate output dimensions
    H_out = (H + 2 * padding - K) // stride + 1
    W_out = (W + 2 * padding - K) // stride + 1

    # Initialize output feature maps
    output = np.zeros((N, C_out, H_out, W_out), dtype=np.float32)

    # Slide each filter across each image
    for n in range(N):
        for f in range(C_out):
            for i in range(H_out):
                for j in range(W_out):

                    h_start = i * stride
                    w_start = j * stride

                    # Extract image region
                    region = images[
                        n,
                        :,
                        h_start:h_start + K,
                        w_start:w_start + K
                    ]

                    # Multiply and sum
                    output[n, f, i, j] = (
                        np.sum(region * filters[f]) + biases[f]
                    )

    return output

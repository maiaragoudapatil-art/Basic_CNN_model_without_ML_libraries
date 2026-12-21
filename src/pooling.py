
import numpy as np


def max_pool2d(inputs, pool_size=2, stride=2):
    """
    Perform max pooling.

    Input shape:  (N, C, H, W)
    Output shape: (N, C, H_out, W_out)
    """

    N, C, H, W = inputs.shape

    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    output = np.zeros(
        (N, C, H_out, W_out),
        dtype=inputs.dtype
    )

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):

                    h_start = i * stride
                    w_start = j * stride

                    region = inputs[
                        n,
                        c,
                        h_start:h_start + pool_size,
                        w_start:w_start + pool_size
                    ]

                    output[n, c, i, j] = np.max(region)

    return output

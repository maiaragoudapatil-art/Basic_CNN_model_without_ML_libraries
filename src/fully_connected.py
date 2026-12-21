
import numpy as np


class FullyConnected:

    def __init__(self, input_size, output_size):

        # Initialize weights using small random values
        self.weights = (
            np.random.randn(input_size, output_size)
            * np.sqrt(2.0 / input_size)
        ).astype(np.float32)

        # Initialize biases with zeros
        self.biases = np.zeros(
            (1, output_size),
            dtype=np.float32
        )

    def forward(self, inputs):

        # Store input for future backpropagation
        self.inputs = inputs

        # Matrix multiplication + bias
        output = np.dot(inputs, self.weights) + self.biases

        return output

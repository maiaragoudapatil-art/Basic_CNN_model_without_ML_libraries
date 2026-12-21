
import numpy as np
import struct


def load_images(file_path):
    with open(file_path, "rb") as file:

        magic_number, num_images, rows, cols = struct.unpack(">IIII", file.read(16))

        if magic_number != 2051:
            raise ValueError("Invalid MNIST image file")

        image_data = file.read()

        images = np.frombuffer(image_data, dtype=np.uint8)
        images = images.reshape(num_images, rows, cols)

        return images


def load_labels(file_path):
    with open(file_path, "rb") as file:

        magic_number, num_labels = struct.unpack(">II", file.read(8))

        if magic_number != 2049:
            raise ValueError("Invalid MNIST label file")

        labels = np.frombuffer(file.read(), dtype=np.uint8)

        return labels


def load_mnist(dataset_path="dataset"):

    train_images = load_images(
        f"{dataset_path}/train-images.idx3-ubyte"
    )

    train_labels = load_labels(
        f"{dataset_path}/train-labels.idx1-ubyte"
    )

    test_images = load_images(
        f"{dataset_path}/t10k-images.idx3-ubyte"
    )

    test_labels = load_labels(
        f"{dataset_path}/t10k-labels.idx1-ubyte"
    )

    return train_images, train_labels, test_images, test_labels

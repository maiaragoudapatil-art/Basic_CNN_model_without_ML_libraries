
import os
import csv
import numpy as np

from src.data_loader import load_mnist
from src.preprocessing import preprocess_images
from src.cnn_model import CNN


# =====================================================
# TRAINING CONFIGURATION
# =====================================================

EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 0.01

TRAIN_LIMIT = 20000
TEST_LIMIT = 10000

OUTPUT_DIR = "output"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# =====================================================
# LOAD DATASET
# =====================================================

def load_dataset():

    print("Loading MNIST dataset...")

    train_images, train_labels, test_images, test_labels = (
        load_mnist()
    )

    train_images = preprocess_images(train_images)
    test_images = preprocess_images(test_images)

    train_labels = train_labels.astype(np.int64)
    test_labels = test_labels.astype(np.int64)

    if TRAIN_LIMIT is not None:
        train_images = train_images[:TRAIN_LIMIT]
        train_labels = train_labels[:TRAIN_LIMIT]

    if TEST_LIMIT is not None:
        test_images = test_images[:TEST_LIMIT]
        test_labels = test_labels[:TEST_LIMIT]

    print("Training images:", train_images.shape)
    print("Training labels:", train_labels.shape)

    print("Testing images:", test_images.shape)
    print("Testing labels:", test_labels.shape)

    return (
        train_images,
        train_labels,
        test_images,
        test_labels
    )


# =====================================================
# EVALUATE MODEL
# =====================================================

def evaluate_model(model, images, labels):

    total_loss = 0.0
    correct_predictions = 0
    total_samples = len(labels)

    for start in range(0, total_samples, 128):

        end = min(start + 128, total_samples)

        batch_images = images[start:end]
        batch_labels = labels[start:end]

        probabilities = model.forward(batch_images)

        loss = model.calculate_loss(
            probabilities,
            batch_labels
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        batch_count = len(batch_labels)

        total_loss += loss * batch_count

        correct_predictions += np.sum(
            predictions == batch_labels
        )

    average_loss = total_loss / total_samples

    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# =====================================================
# SAVE TRAINING HISTORY
# =====================================================

def save_history(architecture, history):

    file_path = os.path.join(
        OUTPUT_DIR,
        f"{architecture}_history.csv"
    )

    with open(file_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "training_loss",
                "training_accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    print("Training history saved:", file_path)


# =====================================================
# TRAIN ONE MODEL
# =====================================================

def train_model(
    architecture,
    train_images,
    train_labels,
    test_images,
    test_labels
):

    print("\n" + "=" * 55)
    print("TRAINING:", architecture.upper(), "MODEL")
    print("=" * 55)

    model = CNN(architecture=architecture)

    print(
        "Trainable parameters:",
        model.count_parameters()
    )

    history = []

    for epoch in range(EPOCHS):

        # Shuffle training samples
        indices = np.random.permutation(
            len(train_labels)
        )

        shuffled_images = train_images[indices]
        shuffled_labels = train_labels[indices]

        total_loss = 0.0
        total_accuracy = 0.0
        total_samples = 0

        # Mini-batch training
        for start in range(0, len(shuffled_labels), BATCH_SIZE):

            end = min(
                start + BATCH_SIZE,
                len(shuffled_labels)
            )

            batch_images = shuffled_images[start:end]
            batch_labels = shuffled_labels[start:end]

            loss, accuracy = model.train_batch(
                batch_images,
                batch_labels,
                LEARNING_RATE
            )

            batch_count = len(batch_labels)

            total_loss += loss * batch_count
            total_accuracy += accuracy * batch_count

            total_samples += batch_count

        epoch_loss = total_loss / total_samples
        epoch_accuracy = total_accuracy / total_samples

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Training Accuracy: {epoch_accuracy * 100:.2f}%"
        )

        history.append({
            "epoch": epoch + 1,
            "training_loss": epoch_loss,
            "training_accuracy": epoch_accuracy
        })

    # Evaluate on test dataset
    print("\nEvaluating on test dataset...")

    test_loss, test_accuracy = evaluate_model(
        model,
        test_images,
        test_labels
    )

    print(f"Test Loss: {test_loss:.4f}")

    print(
        f"Test Accuracy: {test_accuracy * 100:.2f}%"
    )

    # Save trained model
    model_path = os.path.join(
        MODEL_DIR,
        f"{architecture}_model.npz"
    )

    model.save(model_path)

    print("Model saved:", model_path)

    # Save training history
    save_history(architecture, history)

    return {
        "architecture": architecture,
        "parameters": model.count_parameters(),
        "training_loss": history[-1]["training_loss"],
        "training_accuracy": history[-1]["training_accuracy"],
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    }


# =====================================================
# SAVE MODEL COMPARISON
# =====================================================

def save_comparison(results):

    file_path = os.path.join(
        OUTPUT_DIR,
        "comparison.csv"
    )

    fieldnames = [
        "architecture",
        "parameters",
        "training_loss",
        "training_accuracy",
        "test_loss",
        "test_accuracy"
    ]

    with open(file_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nComparison saved:", file_path)


# =====================================================
# MAIN PROGRAM
# =====================================================

if __name__ == "__main__":

    np.random.seed(42)

    (
        train_images,
        train_labels,
        test_images,
        test_labels
    ) = load_dataset()

    # MODEL A: WITH FLATTEN
    flatten_result = train_model(
        "flatten",
        train_images,
        train_labels,
        test_images,
        test_labels
    )

    # MODEL B: WITHOUT FLATTEN
    # Uses Global Average Pooling
    gap_result = train_model(
        "gap",
        train_images,
        train_labels,
        test_images,
        test_labels
    )

    # Compare results
    print("\n")
    print("=" * 65)
    print("FINAL CNN COMPARISON")
    print("=" * 65)

    print(
        f"{'Metric':<25}"
        f"{'Flatten':>18}"
        f"{'GAP':>18}"
    )

    print("-" * 65)

    print(
        f"{'Parameters':<25}"
        f"{flatten_result['parameters']:>18,}"
        f"{gap_result['parameters']:>18,}"
    )

    print(
        f"{'Training Loss':<25}"
        f"{flatten_result['training_loss']:>18.4f}"
        f"{gap_result['training_loss']:>18.4f}"
    )

    print(
        f"{'Training Accuracy':<25}"
        f"{flatten_result['training_accuracy'] * 100:>17.2f}%"
        f"{gap_result['training_accuracy'] * 100:>17.2f}%"
    )

    print(
        f"{'Test Loss':<25}"
        f"{flatten_result['test_loss']:>18.4f}"
        f"{gap_result['test_loss']:>18.4f}"
    )

    print(
        f"{'Test Accuracy':<25}"
        f"{flatten_result['test_accuracy'] * 100:>17.2f}%"
        f"{gap_result['test_accuracy'] * 100:>17.2f}%"
    )

    print("=" * 65)

    if (
        flatten_result["test_accuracy"]
        > gap_result["test_accuracy"]
    ):
        print("Flatten model achieved higher test accuracy.")

    elif (
        gap_result["test_accuracy"]
        > flatten_result["test_accuracy"]
    ):
        print("GAP model achieved higher test accuracy.")

    else:
        print("Both models achieved equal test accuracy.")

    save_comparison([
        flatten_result,
        gap_result
    ])

    print("\nTraining and comparison completed!")

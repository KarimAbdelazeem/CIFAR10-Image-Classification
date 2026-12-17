
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent / "dataset" / "cifar-10-batches-py"

def load_batch(filename):
    with open(filename, "rb") as file:
        batch = pickle.load(file, encoding="bytes")

    images = batch[b"data"]
    labels = np.array(batch[b"labels"])

    images = images.reshape(-1, 3, 32, 32)
    images = images.transpose(0, 2, 3, 1)

    return images, labels


def load_dataset():
    train_images = []
    train_labels = []

    for i in range(1, 6):
        images, labels = load_batch(
            DATASET_PATH / f"data_batch_{i}"
        )

        train_images.append(images)
        train_labels.append(labels)

    X_train = np.concatenate(train_images)
    y_train = np.concatenate(train_labels)

    X_test, y_test = load_batch(
        DATASET_PATH / "test_batch"
    )

    return X_train, y_train, X_test, y_test


CLASS_NAMES = [
    "Airplane", "Automobile", "Bird",
    "Cat", "Deer", "Dog", "Frog",
    "Horse", "Ship", "Truck"
]


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_dataset()

    print("Dataset loaded successfully!")
    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", X_test.shape)
    print("Testing labels:", y_test.shape)

    plt.figure(figsize=(12, 6))

    for i in range(10):
        index = np.where(y_train == i)[0][0]

        plt.subplot(2, 5, i + 1)
        plt.imshow(X_train[index])
        plt.title(CLASS_NAMES[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()



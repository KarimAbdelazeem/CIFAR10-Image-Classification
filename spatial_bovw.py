
import numpy as np
import joblib
import time
from pathlib import Path

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from load_dataset import load_dataset, CLASS_NAMES
from sift_features import extract_sift
from train_svm import select_samples

N_CLUSTERS = 200
IMAGE_SIZE = 128
TRAIN_PER_CLASS = 1000

def spatial_histogram(image, kmeans):

    keypoints, descriptors = extract_sift(image)

    histograms = np.zeros(
        (5, N_CLUSTERS),
        dtype=np.float32
    )

    if len(descriptors) == 0:
        return histograms.flatten()

    words = kmeans.predict(descriptors)

    for kp, word in zip(keypoints, words):

        x, y = kp.pt

        histograms[0, word] += 1

        col = int(x >= IMAGE_SIZE / 2)
        row = int(y >= IMAGE_SIZE / 2)

        region = 1 + row * 2 + col

        histograms[region, word] += 1

    vector = histograms.flatten()

    total = vector.sum()

    if total > 0:
        vector /= total

    vector = np.sqrt(vector)

    return vector


def extract_features(images, kmeans):

    features = []

    for i, image in enumerate(images):

        vector = spatial_histogram(
            image, kmeans
        )

        features.append(vector)

        if (i + 1) % 500 == 0:

            print(
                f"Processed "
                f"{i + 1}/{len(images)} images"
            )

    return np.array(features)


if __name__ == "__main__":

    start_time = time.time()

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    X_train, y_train, _, _ = load_dataset()

    X_train, y_train = select_samples(
        X_train,
        y_train,
        TRAIN_PER_CLASS
    )

    kmeans = joblib.load(
        "models/kmeans.pkl"
    )

    print("Extracting Spatial BoVW features...")

    features = extract_features(
        X_train, kmeans
    )

    print("Feature shape:", features.shape)

    np.savez_compressed(
        "results/spatial_features.npz",
        X=features,
        y=y_train
    )

    X_fit, X_val, y_fit, y_val = train_test_split(
        features,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train
    )

    print("Training samples:", len(X_fit))
    print("Validation samples:", len(X_val))

    best_accuracy = -1
    best_c = None

    for c in [1, 10, 50]:

        print(f"\nTraining SVM with C={c}")

        model = SVC(
            kernel="rbf",
            C=c,
            gamma="scale"
        )

        model.fit(X_fit, y_fit)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(
            y_val, predictions
        )

        print(
            f"Validation accuracy: "
            f"{accuracy * 100:.2f}%"
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_c = c
            best_predictions = predictions

    print("\nTraining final spatial model...")

    final_model = SVC(
        kernel="rbf",
        C=best_c,
        gamma="scale"
    )

    final_model.fit(features, y_train)

    joblib.dump(
        final_model,
        "models/spatial_svm.pkl"
    )

    print("\n" + "=" * 50)
    print("SPATIAL BOVW RESULTS")
    print("=" * 50)

    print("Visual words:", N_CLUSTERS)
    print("Feature vector size:", features.shape[1])
    print("Best C:", best_c)

    print(
        f"Best validation accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    report = classification_report(
        y_val,
        best_predictions,
        labels=range(10),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print(report)

    with open(
        "results/spatial_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"Best C: {best_c}\n")
        file.write(
            f"Validation accuracy: "
            f"{best_accuracy * 100:.2f}%\n"
        )
        file.write(report)

    print("Spatial SVM model saved!")

    print(
        f"Total time: "
        f"{time.time() - start_time:.2f} seconds"
    )

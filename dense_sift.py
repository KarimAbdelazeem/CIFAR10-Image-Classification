
import cv2
import numpy as np
import joblib
import time
from pathlib import Path

from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import accuracy_score, classification_report

from load_dataset import load_dataset, CLASS_NAMES
from preprocessing import preprocess_image

N_CLUSTERS = 500
IMAGE_SIZE = 128
STEP = 12
TRAIN_PER_CLASS = 2000
VAL_PER_CLASS = 200

sift = cv2.SIFT_create()

def extract_dense_sift(image):

    gray = preprocess_image(image)

    keypoints = [
        cv2.KeyPoint(float(x), float(y), float(size))
        for size in [16, 24]
        for y in range(16, IMAGE_SIZE - 16, STEP)
        for x in range(16, IMAGE_SIZE - 16, STEP)
    ]

    keypoints, descriptors = sift.compute(
        gray, keypoints
    )

    if descriptors is None:
        return [], np.empty(
            (0, 128), dtype=np.float32
        )

    descriptors /= (
        descriptors.sum(axis=1, keepdims=True) + 1e-7
    )

    descriptors = np.sqrt(descriptors)

    return keypoints, descriptors


def spatial_histogram(keypoints, descriptors, kmeans):

    hist = np.zeros(
        (5, N_CLUSTERS),
        dtype=np.float32
    )

    if len(descriptors) == 0:
        return hist.flatten()

    words = kmeans.predict(descriptors)

    for kp, word in zip(keypoints, words):

        hist[0, word] += 1

        x, y = kp.pt

        row = int(y >= IMAGE_SIZE / 2)
        col = int(x >= IMAGE_SIZE / 2)

        region = 1 + row * 2 + col

        hist[region, word] += 1

    vector = hist.flatten()

    vector /= vector.sum() + 1e-7

    return np.sqrt(vector)


def extract_features(images, kmeans, name):

    features = []

    for i, image in enumerate(images):

        kp, des = extract_dense_sift(image)

        vector = spatial_histogram(
            kp, des, kmeans
        )

        features.append(vector)

        if (i + 1) % 500 == 0:

            print(
                f"{name}: {i + 1}/{len(images)}",
                flush=True
            )

    return np.array(features, dtype=np.float32)


if __name__ == "__main__":

    start = time.time()

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    X, y, _, _ = load_dataset()

    rng = np.random.default_rng(42)

    train_indices = []
    val_indices = []

    for label in range(10):

        indices = np.where(y == label)[0]

        rng.shuffle(indices)

        train_indices.extend(
            indices[:TRAIN_PER_CLASS]
        )

        val_indices.extend(
            indices[
                TRAIN_PER_CLASS:
                TRAIN_PER_CLASS + VAL_PER_CLASS
            ]
        )

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    X_train = X[train_indices]
    y_train = y[train_indices]

    X_val = X[val_indices]
    y_val = y[val_indices]

    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))

    print("\nBuilding Dense SIFT vocabulary...")

    dictionary_indices = rng.choice(
        len(X_train),
        size=4000,
        replace=False
    )

    descriptor_list = []

    for i, index in enumerate(dictionary_indices):

        _, des = extract_dense_sift(
            X_train[index]
        )

        if len(des) > 0:
            descriptor_list.append(des)

        if (i + 1) % 500 == 0:

            print(
                f"Vocabulary: {i + 1}/4000",
                flush=True
            )

    all_descriptors = np.vstack(descriptor_list)

    del descriptor_list

    print("Descriptors:", all_descriptors.shape)

    print("\nTraining K-Means...")

    kmeans = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=4096,
        random_state=42,
        n_init=3
    )

    kmeans.fit(all_descriptors)

    del all_descriptors

    joblib.dump(
        kmeans,
        "models/dense_kmeans.pkl"
    )

    print("\nExtracting training features...")

    train_features = extract_features(
        X_train, kmeans, "Training"
    )

    print("\nExtracting validation features...")

    val_features = extract_features(
        X_val, kmeans, "Validation"
    )

    np.savez_compressed(
        "results/dense_features.npz",
        X_train=train_features,
        y_train=y_train,
        X_val=val_features,
        y_val=y_val,
        train_indices=train_indices,
        val_indices=val_indices
    )

    print("Training shape:", train_features.shape)
    print("Validation shape:", val_features.shape)

    models = {
        "Linear SVM C=1": LinearSVC(
            C=1, max_iter=5000
        ),

        "Linear SVM C=10": LinearSVC(
            C=10, max_iter=5000
        ),

        "RBF SVM C=1": SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            cache_size=512
        ),

        "RBF SVM C=10": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            cache_size=512
        )
    }

    best_accuracy = -1
    best_model = None
    best_name = None

    scores = {}

    for name, model in models.items():

        print(f"\nTraining {name}...", flush=True)

        model.fit(train_features, y_train)

        predictions = model.predict(val_features)

        accuracy = accuracy_score(
            y_val, predictions
        )

        scores[name] = accuracy

        print(
            f"Validation accuracy: "
            f"{accuracy * 100:.2f}%",
            flush=True
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model = model
            best_name = name

    joblib.dump(
        best_model,
        "models/dense_svm.pkl"
    )

    predictions = best_model.predict(val_features)

    report = classification_report(
        y_val,
        predictions,
        labels=range(10),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print("\n" + "=" * 50)
    print("DENSE SIFT FINAL RESULTS")
    print("=" * 50)

    for name, accuracy in scores.items():

        print(f"{name}: {accuracy * 100:.2f}%")

    print("\nBest model:", best_name)

    print(
        f"Best validation accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print(report)

    with open(
        "results/dense_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for name, accuracy in scores.items():
            file.write(
                f"{name}: {accuracy * 100:.2f}%\n"
            )

        file.write(f"\nBest model: {best_name}\n")
        file.write(report)

    print("Dense SIFT models saved successfully!")

    print(
        f"Total time: {time.time() - start:.2f} seconds"
    )

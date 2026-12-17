
import numpy as np
import joblib
import time
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from load_dataset import load_dataset
from sift_features import extract_sift
from bovw import create_histogram

TRAIN_PER_CLASS = 1000
TEST_PER_CLASS = 200

def select_samples(images, labels, samples_per_class):

    rng = np.random.default_rng(42)
    indices = []

    for label in range(10):

        class_indices = np.where(labels == label)[0]

        selected = rng.choice(
            class_indices,
            size=samples_per_class,
            replace=False
        )

        indices.extend(selected)

    indices = np.array(indices)
    rng.shuffle(indices)

    return images[indices], labels[indices]


def extract_bovw_features(images, kmeans, name):

    features = []

    for i, image in enumerate(images):

        _, descriptors = extract_sift(image)

        histogram = create_histogram(
            descriptors, kmeans
        )

        features.append(histogram)

        if (i + 1) % 500 == 0:
            print(
                f"{name}: "
                f"{i + 1}/{len(images)} images"
            )

    return np.array(features)


if __name__ == "__main__":

    start_time = time.time()

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    X_train, y_train, X_test, y_test = load_dataset()

    X_train, y_train = select_samples(
        X_train, y_train, TRAIN_PER_CLASS
    )

    X_test, y_test = select_samples(
        X_test, y_test, TEST_PER_CLASS
    )

    print("Training images:", len(X_train))
    print("Testing images:", len(X_test))

    kmeans = joblib.load("models/kmeans.pkl")

    print("\nExtracting training features...")

    train_features = extract_bovw_features(
        X_train, kmeans, "Training"
    )

    print("\nExtracting testing features...")

    test_features = extract_bovw_features(
        X_test, kmeans, "Testing"
    )

    print("\nTraining feature shape:", train_features.shape)
    print("Testing feature shape:", test_features.shape)

    np.savez_compressed(
        "results/bovw_features.npz",
        X_train=train_features,
        y_train=y_train,
        X_test=test_features,
        y_test=y_test
    )

    print("\nTraining SVM classifier...")

    svm = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        random_state=42
    )

    svm.fit(train_features, y_train)

    print("SVM training completed!")

    predictions = svm.predict(test_features)

    accuracy = accuracy_score(
        y_test, predictions
    )

    joblib.dump(svm, "models/svm_model.pkl")

    np.savez_compressed(
        "results/predictions.npz",
        y_test=y_test,
        predictions=predictions
    )

    print("\n" + "=" * 45)
    print("FINAL RESULTS")
    print("=" * 45)
    print(f"Testing Accuracy: {accuracy * 100:.2f}%")
    print("SVM model saved successfully!")
    print(f"Total time: {(time.time() - start_time):.2f} seconds")

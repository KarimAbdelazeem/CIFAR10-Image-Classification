
import numpy as np
import joblib
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from load_dataset import load_dataset
from sift_features import extract_sift

N_CLUSTERS = 200

def create_histogram(descriptors, kmeans):

    histogram = np.zeros(N_CLUSTERS, dtype=np.float32)

    if len(descriptors) > 0:

        words = kmeans.predict(descriptors)

        histogram = np.bincount(
            words,
            minlength=N_CLUSTERS
        ).astype(np.float32)

        histogram /= histogram.sum()

    return histogram


if __name__ == "__main__":

    X_train, y_train, X_test, y_test = load_dataset()

    Path("models").mkdir(exist_ok=True)

    rng = np.random.default_rng(42)

    indices = []

    for label in range(10):

        class_indices = np.where(y_train == label)[0]

        selected = rng.choice(
            class_indices,
            size=500,
            replace=False
        )

        indices.extend(selected)

    all_descriptors = []

    print("Extracting SIFT descriptors...")

    for i, index in enumerate(indices):

        _, descriptors = extract_sift(X_train[index])

        if len(descriptors) > 0:
            all_descriptors.append(descriptors)

        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1}/{len(indices)} images")

    all_descriptors = np.vstack(all_descriptors)

    print("Total descriptors:", all_descriptors.shape)

    print("Training K-Means...")

    kmeans = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=4096,
        random_state=42,
        n_init=3
    )

    kmeans.fit(all_descriptors)

    joblib.dump(kmeans, "models/kmeans.pkl")

    _, descriptors = extract_sift(X_train[0])

    histogram = create_histogram(descriptors, kmeans)

    print("Visual vocabulary created successfully!")
    print("Number of visual words:", N_CLUSTERS)
    print("Histogram shape:", histogram.shape)
    print("K-Means model saved successfully!")

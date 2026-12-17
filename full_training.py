
import numpy as np
import joblib
import time

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

from load_dataset import load_dataset, CLASS_NAMES
from dense_sift import extract_features


if __name__ == "__main__":

    start = time.time()

    X, y, _, _ = load_dataset()

    saved = np.load("results/dense_features.npz")

    old_features = saved["X_train"]
    old_labels = saved["y_train"]

    val_features = saved["X_val"]
    val_labels = saved["y_val"]

    train_indices = saved["train_indices"]
    val_indices = saved["val_indices"]

    used_indices = np.concatenate([
        train_indices,
        val_indices
    ])

    remaining_indices = np.setdiff1d(
        np.arange(len(X)),
        used_indices
    )

    print("Previous training images:", len(old_features))
    print("Additional training images:", len(remaining_indices))

    kmeans = joblib.load(
        "models/dense_kmeans.pkl"
    )

    print("\nExtracting additional features...")

    new_features = extract_features(
        X[remaining_indices],
        kmeans,
        "Additional training"
    )

    new_labels = y[remaining_indices]

    train_features = np.concatenate([
        old_features,
        new_features
    ])

    train_labels = np.concatenate([
        old_labels,
        new_labels
    ])

    print("Total training images:", len(train_features))
    print("Feature shape:", train_features.shape)

    np.savez_compressed(
        "results/full_features.npz",
        X_train=train_features,
        y_train=train_labels,
        X_val=val_features,
        y_val=val_labels
    )

    best_accuracy = -1
    best_model = None
    best_c = None

    for c in [0.1, 0.5, 1, 2, 5]:

        print(f"\nTraining Linear SVM C={c}", flush=True)

        model = LinearSVC(
            C=c,
            max_iter=10000,
            random_state=42
        )

        model.fit(
            train_features,
            train_labels
        )

        predictions = model.predict(val_features)

        accuracy = accuracy_score(
            val_labels,
            predictions
        )

        print(
            f"Validation accuracy: {accuracy * 100:.2f}%",
            flush=True
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model = model
            best_c = c

            joblib.dump(
                best_model,
                "models/full_svm.pkl"
            )

    predictions = best_model.predict(val_features)

    report = classification_report(
        val_labels,
        predictions,
        labels=range(10),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print("\n" + "=" * 50)
    print("FULL TRAINING RESULTS")
    print("=" * 50)

    print("Training images:", len(train_features))
    print("Best C:", best_c)
    print("Previous validation accuracy: 53.80%")

    print(
        f"New validation accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print(
        f"Difference: "
        f"{best_accuracy * 100 - 53.80:+.2f} pp"
    )

    print(report)

    with open(
        "results/full_training_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"Best C: {best_c}\n")

        file.write(
            f"Validation accuracy: "
            f"{best_accuracy * 100:.2f}%\n"
        )

        file.write(report)

    print("Best model saved successfully!")

    print(
        f"Total time: {time.time() - start:.2f} seconds"
    )

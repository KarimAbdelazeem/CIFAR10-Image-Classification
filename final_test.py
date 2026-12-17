
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from load_dataset import load_dataset, CLASS_NAMES
from dense_sift import extract_features


if __name__ == "__main__":

    start = time.time()

    Path("results/final").mkdir(
        parents=True,
        exist_ok=True
    )

    _, _, X_test, y_test = load_dataset()

    # Exclude the 2000 previously tested images

    rng = np.random.default_rng(42)

    previous_indices = []

    for label in range(10):

        indices = np.where(y_test == label)[0]

        selected = rng.choice(
            indices,
            size=200,
            replace=False
        )

        previous_indices.extend(selected)

    final_indices = np.setdiff1d(
        np.arange(len(X_test)),
        previous_indices
    )

    X_test = X_test[final_indices]
    y_test = y_test[final_indices]

    print("FINAL MODEL TESTING")
    print("=" * 50)

    print("Independent testing images:", len(X_test))

    kmeans = joblib.load(
        "models/dense_kmeans.pkl"
    )

    model = joblib.load(
        "models/full_svm.pkl"
    )

    print("\nExtracting final testing features...")

    features = extract_features(
        X_test,
        kmeans,
        "Final Testing"
    )

    predictions = model.predict(features)

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    correct = np.sum(y_test == predictions)
    incorrect = len(y_test) - correct

    summary = (
        f"Final testing images: {len(y_test)}\n"
        f"Accuracy: {accuracy*100:.2f}%\n"
        f"Precision: {precision*100:.2f}%\n"
        f"Recall: {recall*100:.2f}%\n"
        f"F1-score: {f1*100:.2f}%\n"
        f"Correct predictions: {correct}\n"
        f"Incorrect predictions: {incorrect}\n"
    )

    print("\n" + "=" * 50)
    print("FINAL TESTING RESULTS")
    print("=" * 50)
    print(summary)

    report = classification_report(
        y_test,
        predictions,
        labels=range(10),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print(report)

    with open(
        "results/final/final_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(summary + "\n" + report)

    np.savez_compressed(
        "results/final/final_predictions.npz",
        y_test=y_test,
        predictions=predictions,
        test_indices=final_indices
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=range(10)
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title("Final Model - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        "results/final/confusion_matrix.png",
        dpi=300
    )

    class_accuracy = (
        cm.diagonal() / cm.sum(axis=1)
    ) * 100

    plt.figure(figsize=(12, 6))

    bars = plt.bar(
        CLASS_NAMES,
        class_accuracy,
        color="royalblue"
    )

    for bar, value in zip(bars, class_accuracy):

        plt.text(
            bar.get_x() + bar.get_width()/2,
            value + 1,
            f"{value:.1f}%",
            ha="center"
        )

    plt.axhline(
        accuracy*100,
        color="red",
        linestyle="--",
        label="Overall Accuracy"
    )

    plt.title("Final Model - Accuracy Per Class")
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=45)
    plt.ylim(0, 110)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "results/final/class_accuracy.png",
        dpi=300
    )

    print("\nFinal testing completed successfully!")
    print("All final results saved!")

    print(
        f"Total time: {time.time()-start:.2f} seconds"
    )

    plt.show()

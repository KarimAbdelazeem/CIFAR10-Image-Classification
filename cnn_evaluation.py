import time
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from cnn_training import CIFAR10CNN
from load_dataset import load_dataset


def main():

    output = Path("results/cnn")
    output.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    test_dataset = datasets.CIFAR10(
        root="dataset",
        train=False,
        download=False,
        transform=transform
    )

    class_names = test_dataset.classes

    # Load the exact same test indices used by SIFT + SVM

    old_results = np.load(
        "results/final/final_predictions.npz"
    )

    test_indices = old_results["test_indices"]
    old_labels = old_results["y_test"].reshape(-1)
    old_predictions = old_results["predictions"].reshape(-1)

    # Verify that both dataset loaders use the same image order

    _, _, old_images, original_labels = load_dataset()

    if not np.array_equal(old_images, test_dataset.data):
        raise ValueError(
            "Original dataset image order or format differs."
        )

    del old_images

    # Verify the testing labels

    selected_labels = np.array(
        test_dataset.targets
    )[test_indices]

    if not np.array_equal(selected_labels, old_labels):
        raise ValueError("Test labels do not match!")

    print("Test dataset verified successfully!")
    print("Independent testing images:", len(test_indices))

    test_loader = DataLoader(
        Subset(test_dataset, test_indices),
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    model = CIFAR10CNN().to(device)

    model.load_state_dict(
        torch.load(
            "models/cnn_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    y_true = []
    y_pred = []

    print("\nTesting CNN model...")

    start = time.time()

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.numpy())
            y_pred.extend(predictions.cpu().numpy())

    testing_time = time.time() - start

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    correct = np.sum(y_true == y_pred)
    incorrect = len(y_true) - correct

    svm_accuracy = accuracy_score(
        old_labels, old_predictions
    )

    improvement = (accuracy - svm_accuracy) * 100

    summary = (
        "CNN FINAL TESTING RESULTS\n"
        "==============================\n"
        f"Testing Images: {len(y_true)}\n"
        f"Accuracy: {accuracy*100:.2f}%\n"
        f"Precision: {precision*100:.2f}%\n"
        f"Recall: {recall*100:.2f}%\n"
        f"F1-score: {f1*100:.2f}%\n"
        f"Correct Predictions: {correct}\n"
        f"Incorrect Predictions: {incorrect}\n"
        f"Testing Time: {testing_time:.2f} seconds\n"
        f"SIFT + SVM Accuracy: {svm_accuracy*100:.2f}%\n"
        f"Improvement: {improvement:.2f} percentage points\n"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=range(10),
        target_names=class_names,
        zero_division=0
    )

    print("\n" + summary)
    print(report)

    with open(
        output / "cnn_report.txt",
        "w",
        encoding="utf-8"
    ) as f:

        f.write(summary + "\n" + report)

    np.savez_compressed(
        output / "cnn_predictions.npz",
        y_test=y_true,
        predictions=y_pred,
        test_indices=test_indices
    )

    # Confusion Matrix

    cm = confusion_matrix(
        y_true, y_pred,
        labels=range(10)
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("CNN - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        output / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Accuracy Per Class

    class_accuracy = (
        cm.diagonal() / cm.sum(axis=1)
    ) * 100

    plt.figure(figsize=(12, 6))

    bars = plt.bar(
        class_names,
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
        accuracy * 100,
        color="red",
        linestyle="--",
        label="Overall Accuracy"
    )

    plt.title("CNN - Accuracy Per Class")
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=45)
    plt.ylim(0, 110)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / "class_accuracy.png",
        dpi=300
    )

    plt.close()

    # Load Training History

    with open(
        output / "training_history.csv",
        newline=""
    ) as f:

        history = list(csv.DictReader(f))

    epochs = [
        int(row["Epoch"]) for row in history
    ]

    train_acc = [
        float(row["Train Accuracy"]) for row in history
    ]

    val_acc = [
        float(row["Validation Accuracy"]) for row in history
    ]

    train_loss = [
        float(row["Train Loss"]) for row in history
    ]

    val_loss = [
        float(row["Validation Loss"]) for row in history
    ]

    # Accuracy Curve

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs, train_acc,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epochs, val_acc,
        marker="s",
        label="Validation Accuracy"
    )

    plt.title("CNN - Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.xticks(epochs)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / "accuracy_curve.png",
        dpi=300
    )

    plt.close()

    # Loss Curve

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs, train_loss,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs, val_loss,
        marker="s",
        label="Validation Loss"
    )

    plt.title("CNN - Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / "loss_curve.png",
        dpi=300
    )

    plt.close()

    # Model Comparison

    plt.figure(figsize=(8, 6))

    values = [
        svm_accuracy * 100,
        accuracy * 100
    ]

    bars = plt.bar(
        ["SIFT + SVM", "CNN"],
        values,
        color=["royalblue", "seagreen"],
        width=0.5
    )

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width()/2,
            value + 2,
            f"{value:.2f}%",
            ha="center",
            fontsize=13,
            fontweight="bold"
        )

    plt.title("Final Test Accuracy Comparison")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 110)
    plt.tight_layout()

    plt.savefig(
        output / "model_comparison.png",
        dpi=300
    )

    plt.close()

    print("\nCNN evaluation completed successfully!")
    print("All results and figures saved in results/cnn/")


if __name__ == "__main__":
    main()
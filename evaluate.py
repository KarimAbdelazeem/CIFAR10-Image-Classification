
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from load_dataset import CLASS_NAMES

Path("results").mkdir(exist_ok=True)

data = np.load("results/predictions.npz")

y_test = data["y_test"]
predictions = data["predictions"]

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    average="macro",
    zero_division=0
)

report = classification_report(
    y_test,
    predictions,
    labels=range(10),
    target_names=CLASS_NAMES,
    zero_division=0
)

summary = (
    f"Accuracy: {accuracy * 100:.2f}%\n"
    f"Precision: {precision * 100:.2f}%\n"
    f"Recall: {recall * 100:.2f}%\n"
    f"F1-score: {f1 * 100:.2f}%\n"
)

print("=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)
print(summary)
print(report)

with open(
    "results/classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary + "\n" + report)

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

plt.title("CIFAR-10 Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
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
    accuracy * 100,
    color="red",
    linestyle="--",
    label="Overall Accuracy"
)

plt.title("Accuracy Per Class")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=45)
plt.ylim(0, 110)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/class_accuracy.png",
    dpi=300
)

print("Evaluation completed successfully!")
print("All results saved!")

plt.show()

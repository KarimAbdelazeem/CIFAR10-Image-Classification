
import numpy as np
import joblib
import time
from pathlib import Path
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from load_dataset import CLASS_NAMES

start_time = time.time()

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

data = np.load("results/bovw_features.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_test = data["X_test"]
y_test = data["y_test"]

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

pipeline = Pipeline([
    ("root", FunctionTransformer(np.sqrt)),
    ("svm", SVC(kernel="rbf"))
])

param_grid = {
    "svm__C": [1, 10, 50, 100],
    "svm__gamma": ["scale", 1, 5]
}

print("\nStarting Hyperparameter Tuning...")

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=2,
    verbose=2
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n" + "=" * 50)
print("IMPROVED MODEL RESULTS")
print("=" * 50)

print("Best parameters:", grid.best_params_)

print(
    f"Cross-validation accuracy: "
    f"{grid.best_score_ * 100:.2f}%"
)

print("Baseline accuracy: 32.70%")

print(
    f"Improved model accuracy: "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Difference: "
    f"{accuracy * 100 - 32.70:+.2f} percentage points"
)

report = classification_report(
    y_test,
    predictions,
    labels=range(10),
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)

joblib.dump(
    best_model,
    "models/improved_svm.pkl"
)

np.savez_compressed(
    "results/improved_predictions.npz",
    y_test=y_test,
    predictions=predictions
)

with open(
    "results/improved_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(str(grid.best_params_))
    file.write(f"\nAccuracy: {accuracy * 100:.2f}%\n")
    file.write(report)

print("\nImproved model saved successfully!")

print(
    f"Total time: "
    f"{time.time() - start_time:.2f} seconds"
)

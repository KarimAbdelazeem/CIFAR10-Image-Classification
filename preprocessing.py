
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from load_dataset import load_dataset, CLASS_NAMES

IMAGE_SIZE = 128

def preprocess_image(image):

    resized = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_RGB2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    return enhanced


if __name__ == "__main__":

    X_train, y_train, X_test, y_test = load_dataset()

    Path("results").mkdir(exist_ok=True)

    plt.figure(figsize=(12, 12))

    for i in range(10):

        index = np.where(y_train == i)[0][0]

        original = X_train[index]
        processed = preprocess_image(original)

        plt.subplot(5, 4, 2*i + 1)
        plt.imshow(original)
        plt.title(CLASS_NAMES[i] + " - Original")
        plt.axis("off")

        plt.subplot(5, 4, 2*i + 2)
        plt.imshow(processed, cmap="gray")
        plt.title(CLASS_NAMES[i] + " - Processed")
        plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        "results/preprocessing_comparison.png",
        dpi=200
    )

    print("Preprocessing completed successfully!")
    print("Original image shape:", original.shape)
    print("Processed image shape:", processed.shape)

    plt.show()

    

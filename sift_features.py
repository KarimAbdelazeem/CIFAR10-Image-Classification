
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from load_dataset import load_dataset, CLASS_NAMES
from preprocessing import preprocess_image

sift = cv2.SIFT_create(
    nfeatures=150,
    contrastThreshold=0.02
)

def extract_sift(image):

    processed = preprocess_image(image)

    keypoints, descriptors = sift.detectAndCompute(
        processed, None
    )

    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)

    return keypoints, descriptors


if __name__ == "__main__":

    X_train, y_train, X_test, y_test = load_dataset()

    Path("results").mkdir(exist_ok=True)

    plt.figure(figsize=(15, 7))

    print("SIFT Feature Extraction")
    print("=" * 45)

    for i in range(10):

        index = np.where(y_train == i)[0][0]

        image = X_train[index]

        processed = preprocess_image(image)

        keypoints, descriptors = extract_sift(image)

        output = cv2.drawKeypoints(
            processed,
            keypoints,
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        print(
            f"{CLASS_NAMES[i]}: "
            f"{len(keypoints)} keypoints, "
            f"Descriptors: {descriptors.shape}"
        )

        plt.subplot(2, 5, i + 1)

        plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))

        plt.title(
            f"{CLASS_NAMES[i]}\n"
            f"{len(keypoints)} Keypoints"
        )

        plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        "results/sift_keypoints.png",
        dpi=200
    )

    print("=" * 45)
    print("SIFT extraction completed successfully!")

    plt.show()

import streamlit as st
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
import torch

from PIL import Image
from pathlib import Path
from torchvision import transforms

from load_dataset import load_dataset, CLASS_NAMES
from preprocessing import preprocess_image
from dense_sift import extract_dense_sift, spatial_histogram
from sift_features import extract_sift
from cnn_training import CIFAR10CNN


st.set_page_config(
    page_title="CIFAR-10 Classifier",
    page_icon="📷",
    layout="wide"
)

SVM = "SIFT + BoVW + SVM"
CNN = "CNN"

METRICS = {
    SVM: {
        "Accuracy": "54.09%",
        "Precision": "53.17%",
        "Recall": "54.09%",
        "F1-score": "53.16%",
        "Correct": "4,327",
        "Incorrect": "3,673"
    },
    CNN: {
        "Accuracy": "82.47%",
        "Precision": "82.36%",
        "Recall": "82.48%",
        "F1-score": "82.38%",
        "Correct": "6,598",
        "Incorrect": "1,402"
    }
}

st.title("CIFAR-10 Image Classification")
st.caption("Made by Karim Mohamed Hassan and Marwan Yehia")
st.markdown("### Classical Computer Vision vs. Deep Learning")

@st.cache_resource
def load_svm_models():
    kmeans = joblib.load("models/dense_kmeans.pkl")
    svm = joblib.load("models/full_svm.pkl")
    return kmeans, svm


@st.cache_resource
def load_cnn_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = CIFAR10CNN().to(device)
    cnn.load_state_dict(
        torch.load(
            "models/cnn_model.pth",
            map_location=device,
            weights_only=True
        )
    )
    cnn.eval()
    return cnn, device


@st.cache_data
def load_test_images():
    _, _, X_test, y_test = load_dataset()
    with np.load("results/final/final_predictions.npz") as saved:
        indices = saved["test_indices"]
    return X_test[indices], y_test[indices]


cnn_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])


@torch.inference_mode()
def predict_cnn(image):
    model, device = load_cnn_model()
    tensor = cnn_transform(image).unsqueeze(0).to(device)
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    prediction = int(np.argmax(probabilities))
    return prediction, probabilities


def show_prediction(prediction, actual_label):
    st.info(f"Predicted Class: {CLASS_NAMES[prediction]}")
    if actual_label is not None:
        if prediction == actual_label:
            st.success("Correct Prediction")
        else:
            st.error("Incorrect Prediction")


def show_histograms(features):
    st.subheader("Spatial Bag of Visual Words")
    h1, h2, h3 = st.columns(3)
    h1.metric("Visual Words", 500)
    h2.metric("Spatial Regions", 5)
    h3.metric("Feature Vector Size", len(features))

    fig, axes = plt.subplots(5, 1, figsize=(12, 8))
    region_names = [
        "Full Image", "Top Left", "Top Right",
        "Bottom Left", "Bottom Right"
    ]
    colors = [
        "royalblue", "seagreen", "darkorange",
        "purple", "crimson"
    ]
    histograms = features.reshape(5, 500)

    for i, ax in enumerate(axes):
        ax.bar(
            range(500), histograms[i],
            width=1, color=colors[i]
        )
        ax.set_title(region_names[i])
        ax.set_ylabel("Feature Value")
        ax.set_xlim(0, 500)
    axes[-1].set_xlabel("Visual Word Index")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_figure(path, title):
    st.subheader(title)
    if Path(path).is_file():
        st.image(str(path))
    else:
        st.warning(f"Figure not found: {path}")


def show_report(path):
    if Path(path).is_file():
        st.code(Path(path).read_text(encoding="utf-8"), language="text")
    else:
        st.warning(f"Report not found: {path}")


a, b, c, d = st.columns(4)
a.metric("CNN Test Accuracy", METRICS[CNN]["Accuracy"])
b.metric("SIFT + SVM Test Accuracy", METRICS[SVM]["Accuracy"])
c.metric("Independent Test Images", "8,000")
d.metric("Classes", "10")

st.sidebar.header("Project Information")
st.sidebar.write("Dataset: CIFAR-10")
st.sidebar.write("Training images per final model: 48,000")
st.sidebar.write("Independent test images: 8,000")

mode = st.sidebar.radio(
    "Classification Model",
    [CNN, SVM, "Compare both"],
    index=2
)
use_svm = mode in (SVM, "Compare both")
use_cnn = mode in (CNN, "Compare both")

if use_svm:
    st.sidebar.markdown("**Dense RootSIFT + Spatial BoVW**")
    st.sidebar.write("Visual words: 500")
    st.sidebar.write("Feature dimensions: 2,500")
    st.sidebar.write("Linear SVM: C = 2")

if use_cnn:
    st.sidebar.markdown("**Convolutional Neural Network**")
    st.sidebar.write("RGB input: 32 × 32 × 3")
    st.sidebar.write("Training epochs: 15")
    st.sidebar.write("Optimizer: AdamW")

st.sidebar.divider()
st.sidebar.header("SIFT Visualization")
show_sift = st.sidebar.checkbox(
    "Show SIFT preprocessing and keypoints",
    value=use_svm,
    key=f"sift_visibility_{mode}"
)
visualization = st.sidebar.radio(
    "Keypoint method",
    ["Traditional SIFT", "Dense SIFT"],
    disabled=not show_sift
)
st.sidebar.caption(
    "The visualization choice does not change either classifier. "
    "CNN learns features directly from RGB images."
)

tab1, tab2 = st.tabs(["Image Classification", "Model Performance"])

with tab1:
    source = st.radio(
        "Choose Image Source",
        ["CIFAR-10 Test Dataset", "Upload Your Image"],
        horizontal=True
    )

    original = None
    actual_label = None

    if source == "Upload Your Image":
        uploaded = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png"]
        )
        if uploaded is not None:
            try:
                original = np.array(Image.open(uploaded).convert("RGB"))
            except Exception as exc:
                st.error(f"Could not read image: {exc}")
    else:
        images, labels = load_test_images()
        index = st.number_input(
            "Select Test Image Index",
            min_value=0, max_value=len(images) - 1,
            value=0, step=1
        )
        original = images[int(index)]
        actual_label = int(labels[int(index)])

    if original is not None:
        input_image = cv2.resize(
            original, (32, 32), interpolation=cv2.INTER_AREA
        )

        dense_keypoints = dense_descriptors = None
        if use_svm or show_sift:
            dense_keypoints, dense_descriptors = extract_dense_sift(input_image)

        if show_sift:
            processed = preprocess_image(input_image)
            traditional_keypoints, _ = extract_sift(input_image)

            if visualization == "Traditional SIFT":
                displayed_keypoints = traditional_keypoints
                flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            else:
                displayed_keypoints = dense_keypoints
                flags = cv2.DRAW_MATCHES_FLAGS_DEFAULT

            sift_image = cv2.drawKeypoints(
                processed, displayed_keypoints, None,
                color=(0, 255, 0), flags=flags
            )
            sift_image = cv2.cvtColor(sift_image, cv2.COLOR_BGR2RGB)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.subheader("Original Image")
                st.image(original, width=250)
            with col2:
                st.subheader("SIFT Preprocessed Image")
                st.image(processed, width=250, clamp=True)
            with col3:
                st.subheader(visualization + " Keypoints")
                st.image(sift_image, width=250)

            k1, k2, k3 = st.columns(3)
            k1.metric("Traditional SIFT Keypoints", len(traditional_keypoints))
            k2.metric("Dense SIFT Keypoints", len(dense_keypoints))
            k3.metric("Descriptor Dimensions", 128)
            st.caption(
                "Traditional SIFT is for visualization. "
                "Dense RootSIFT descriptors are used by the classical classifier."
            )
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Image")
                st.image(original, width=250)
            with col2:
                st.subheader("Resized RGB Input")
                st.image(input_image, width=250)

        if use_cnn and show_sift:
            st.caption("CNN input: the RGB image resized to 32 × 32 and normalized, not the grayscale SIFT image.")

        st.divider()
        st.subheader("Classification Results")
        if actual_label is not None:
            st.write(f"**Actual Class:** {CLASS_NAMES[actual_label]}")

        features = None

        def svm_result():
            kmeans, svm = load_svm_models()
            if dense_descriptors is None or len(dense_descriptors) == 0:
                st.warning("No Dense SIFT descriptors extracted.")
                return None
            vector = spatial_histogram(
                dense_keypoints, dense_descriptors, kmeans
            )
            prediction = int(svm.predict(vector.reshape(1, -1))[0])
            show_prediction(prediction, actual_label)
            return vector

        def cnn_result():
            prediction, probabilities = predict_cnn(input_image)
            show_prediction(prediction, actual_label)
            st.metric(
                "CNN Confidence (Softmax)",
                f"{probabilities[prediction] * 100:.2f}%"
            )
            st.caption(
                "The softmax score is a model estimate, not a "
                "calibrated probability of correctness."
            )
            fig, ax = plt.subplots(figsize=(8, 4.5))
            probability_percent = probabilities * 100
            colors = [
                "seagreen" if i == prediction else "royalblue"
                for i in range(10)
            ]
            ax.barh(list(CLASS_NAMES), probability_percent, color=colors)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("Softmax score (%)")
            ax.set_title("CNN Class Scores")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if use_svm and use_cnn:
            left, right = st.columns(2)
            with left:
                st.markdown("#### SIFT + BoVW + SVM")
                features = svm_result()
            with right:
                st.markdown("#### CNN")
                cnn_result()
        elif use_svm:
            st.markdown("#### SIFT + BoVW + SVM")
            features = svm_result()
        else:
            st.markdown("#### CNN")
            cnn_result()

        if features is not None:
            st.divider()
            show_histograms(features)
    else:
        st.info("Upload an image to begin.")

    st.caption(
        "Both models support only the ten CIFAR-10 classes. "
        "Predictions may be incorrect, particularly for out-of-distribution images."
    )

with tab2:
    st.header("Final Model Performance")
    st.write("Both models evaluated on the same independent 8,000 test images.")

    rows = []
    for label in ["Accuracy", "Precision", "Recall", "F1-score", "Correct", "Incorrect"]:
        rows.append({
            "Metric": label,
            SVM: METRICS[SVM][label],
            CNN: METRICS[CNN][label]
        })
    st.table(rows)

    st.metric("CNN Accuracy Improvement", "28.39 percentage points")
    show_figure("results/cnn/model_comparison.png", "Final Test Accuracy Comparison")

    performance_model = st.radio(
        "Detailed Results", [CNN, SVM], horizontal=True
    )

    folder = Path("results/cnn" if performance_model == CNN else "results/final")
    values = METRICS[performance_model]
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Accuracy", values["Accuracy"])
    p2.metric("Precision", values["Precision"])
    p3.metric("Recall", values["Recall"])
    p4.metric("F1-score", values["F1-score"])

    if performance_model == CNN:
        q1, q2 = st.columns(2)
        q1.metric("Best Validation Accuracy", "83.80%")
        q2.metric("Training Time", "24.30 min")

    show_figure(folder / "confusion_matrix.png", "Confusion Matrix")
    show_figure(folder / "class_accuracy.png", "Accuracy Per Class")

    if performance_model == CNN:
        left, right = st.columns(2)
        with left:
            show_figure(folder / "accuracy_curve.png", "Training and Validation Accuracy")
        with right:
            show_figure(folder / "loss_curve.png", "Training and Validation Loss")

    st.subheader("Classification Report")
    show_report(folder / ("cnn_report.txt" if performance_model == CNN else "final_report.txt"))

st.divider()
st.caption("CIFAR-10 | Computer Vision and Machine Learning")

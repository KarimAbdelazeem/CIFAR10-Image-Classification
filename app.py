
import streamlit as st
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

from load_dataset import load_dataset, CLASS_NAMES
from preprocessing import preprocess_image
from dense_sift import extract_dense_sift, spatial_histogram
from sift_features import extract_sift


st.set_page_config(
    page_title="CIFAR-10 Classifier",
    page_icon="📷",
    layout="wide"
)

st.title("CIFAR-10 Image Classification")

st.markdown(
    "### Dense RootSIFT + Spatial BoVW + Linear SVM"
)

st.caption("Made by Karim Mohamed Hassan and Marwan Yehia")


@st.cache_resource
def load_models():

    kmeans = joblib.load(
        "models/dense_kmeans.pkl"
    )

    svm = joblib.load(
        "models/full_svm.pkl"
    )

    return kmeans, svm


@st.cache_data
def load_test_images():

    _, _, X_test, y_test = load_dataset()

    with np.load(
        "results/final/final_predictions.npz"
    ) as saved:

        indices = saved["test_indices"]

    return X_test[indices], y_test[indices]


kmeans, model = load_models()


a, b, c, d = st.columns(4)

a.metric("Testing Accuracy", "54.09%")
b.metric("Training Images", "48,000")
c.metric("Testing Images", "8,000")
d.metric("Classes", "10")


st.sidebar.header("Project Information")

st.sidebar.write("Dataset: CIFAR-10")
st.sidebar.write("Feature Extraction: Dense RootSIFT")
st.sidebar.write("Visual Words: 500")
st.sidebar.write("Feature Dimensions: 2500")
st.sidebar.write("Classifier: Linear SVM")
st.sidebar.write("SVM C: 2")

st.sidebar.divider()

st.sidebar.header("Model Performance")

st.sidebar.metric("Precision", "53.17%")
st.sidebar.metric("Recall", "54.09%")
st.sidebar.metric("F1-score", "53.16%")

st.sidebar.divider()

st.sidebar.header("Visualization Settings")

visualization = st.sidebar.radio(
    "SIFT Visualization",
    [
        "Traditional SIFT",
        "Dense SIFT"
    ]
)

st.sidebar.caption(
    "Visualization settings do not affect "
    "the classification model."
)


tab1, tab2 = st.tabs([
    "Image Classification",
    "Model Performance"
])


with tab1:

    source = st.radio(
        "Choose Image Source",
        [
            "CIFAR-10 Test Dataset",
            "Upload Your Image"
        ],
        horizontal=True
    )

    original = None
    actual_label = None

    if source == "Upload Your Image":

        uploaded = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded is not None:

            original = np.array(
                Image.open(uploaded).convert("RGB")
            )

    else:

        images, labels = load_test_images()

        index = st.number_input(
            "Select Test Image Index",
            min_value=0,
            max_value=len(images) - 1,
            value=0,
            step=1
        )

        original = images[int(index)]

        actual_label = int(
            labels[int(index)]
        )


    if original is not None:

        input_image = cv2.resize(
            original,
            (32, 32),
            interpolation=cv2.INTER_AREA
        )

        processed = preprocess_image(
            input_image
        )

        # Traditional SIFT for visualization

        traditional_keypoints, traditional_descriptors = (
            extract_sift(input_image)
        )

        # Dense RootSIFT for actual classification

        dense_keypoints, dense_descriptors = (
            extract_dense_sift(input_image)
        )

        # Select visualization method

        if visualization == "Traditional SIFT":

            displayed_keypoints = traditional_keypoints

            sift_image = cv2.drawKeypoints(
                processed,
                displayed_keypoints,
                None,
                color=(0, 255, 0),
                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            )

        else:

            displayed_keypoints = dense_keypoints

            sift_image = cv2.drawKeypoints(
                processed,
                displayed_keypoints,
                None,
                color=(0, 255, 0),
                flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT
            )

        sift_image = cv2.cvtColor(
            sift_image,
            cv2.COLOR_BGR2RGB
        )


        col1, col2, col3 = st.columns(3)

        with col1:

            st.subheader("Original Image")

            st.image(
                original,
                width=250
            )

        with col2:

            st.subheader("Preprocessed Image")

            st.image(
                processed,
                width=250,
                clamp=True
            )

        with col3:

            st.subheader(
                visualization + " Keypoints"
            )

            st.image(
                sift_image,
                width=250
            )


        st.divider()

        k1, k2, k3 = st.columns(3)

        k1.metric(
            "Traditional SIFT Keypoints",
            len(traditional_keypoints)
        )

        k2.metric(
            "Dense SIFT Keypoints",
            len(dense_keypoints)
        )

        k3.metric(
            "Descriptor Dimensions",
            128
        )

        st.caption(
            "Traditional SIFT is available for visualization. "
            "Dense RootSIFT is used for actual classification."
        )


        if len(dense_descriptors) > 0:

            features = spatial_histogram(
                dense_keypoints,
                dense_descriptors,
                kmeans
            )

            prediction = int(
                model.predict(
                    features.reshape(1, -1)
                )[0]
            )

            st.divider()

            st.subheader("Classification Result")

            st.info(
                f"Predicted Class: "
                f"{CLASS_NAMES[prediction]}"
            )

            if actual_label is not None:

                st.info(
                    f"Actual Class: "
                    f"{CLASS_NAMES[actual_label]}"
                )

                if prediction == actual_label:

                    st.success(
                        "Correct Prediction"
                    )

                else:

                    st.error(
                        "Incorrect Prediction"
                    )


            st.divider()

            st.subheader(
                "Spatial Bag of Visual Words"
            )

            h1, h2, h3 = st.columns(3)

            h1.metric(
                "Visual Words",
                500
            )

            h2.metric(
                "Spatial Regions",
                5
            )

            h3.metric(
                "Feature Vector Size",
                len(features)
            )


            fig, axes = plt.subplots(
                5, 1,
                figsize=(12, 8)
            )

            region_names = [
                "Full Image",
                "Top Left",
                "Top Right",
                "Bottom Left",
                "Bottom Right"
            ]

            colors = [
                "royalblue",
                "seagreen",
                "darkorange",
                "purple",
                "crimson"
            ]

            histograms = features.reshape(
                5, 500
            )

            for i, ax in enumerate(axes):

                ax.bar(
                    range(500),
                    histograms[i],
                    width=1,
                    color=colors[i]
                )

                ax.set_title(
                    region_names[i]
                )

                ax.set_ylabel(
                    "Feature Value"
                )

                ax.set_xlim(0, 500)

            axes[-1].set_xlabel(
                "Visual Word Index"
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

        else:

            st.warning(
                "No Dense SIFT descriptors extracted."
            )

    else:

        st.info(
            "Upload an image to begin."
        )

    st.caption(
        "The model supports only the ten CIFAR-10 "
        "categories. Predictions may be incorrect."
    )


with tab2:

    st.header("Final Model Performance")

    p1, p2, p3, p4 = st.columns(4)

    p1.metric("Accuracy", "54.09%")
    p2.metric("Precision", "53.17%")
    p3.metric("Recall", "54.09%")
    p4.metric("F1-score", "53.16%")

    st.write(
        "Independent test set: 8,000 images"
    )

    r1, r2 = st.columns(2)

    r1.metric(
        "Correct Predictions",
        "4,327"
    )

    r2.metric(
        "Incorrect Predictions",
        "3,673"
    )

    st.divider()

    st.subheader("Confusion Matrix")

    matrix_path = Path(
        "results/final/confusion_matrix.png"
    )

    if matrix_path.exists():

        st.image(str(matrix_path))

    st.divider()

    st.subheader("Accuracy Per Class")

    accuracy_path = Path(
        "results/final/class_accuracy.png"
    )

    if accuracy_path.exists():

        st.image(str(accuracy_path))

    st.divider()

    st.subheader("Classification Report")

    report_path = Path(
        "results/final/final_report.txt"
    )

    if report_path.exists():

        report = report_path.read_text(
            encoding="utf-8"
        )

        st.code(
            report,
            language="text"
        )


st.divider()

st.caption(
    "CIFAR-10 | Computer Vision and Machine Learning"
)

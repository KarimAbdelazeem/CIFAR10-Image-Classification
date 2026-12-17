
# CIFAR-10 Image Classification

A classical Computer Vision and Machine Learning project using Dense RootSIFT, Spatial Pyramid Bag of Visual Words (BoVW), and Support Vector Machines (SVM).

## Project Overview

The system classifies images into the 10 CIFAR-10 categories without using deep learning.

The project includes an interactive Streamlit interface for image classification, feature visualization, and performance evaluation.

## System Pipeline

1. CIFAR-10 Dataset
2. Image Preprocessing
   - Resizing to 128 x 128
   - Grayscale conversion
   - CLAHE contrast enhancement
3. Dense RootSIFT Feature Extraction
4. MiniBatch K-Means Clustering
5. Spatial Pyramid Bag of Visual Words
6. Linear SVM Classification
7. Performance Evaluation
8. Streamlit GUI

## Dataset

- Total images: 60,000
- Original image size: 32 x 32 RGB
- Training images: 48,000
- Validation images: 2,000
- Independent final testing images: 8,000
- Previously evaluated test images: 2,000

Download the Python version of CIFAR-10:

https://www.cs.toronto.edu/~kriz/cifar.html

Extract the dataset into:

dataset/cifar-10-batches-py/

## Model Configuration

| Parameter | Value |
|---|---|
| Feature Extraction | Dense RootSIFT |
| Descriptor Dimensions | 128 |
| Visual Words | 500 |
| Spatial Regions | 5 |
| Feature Vector Size | 2500 |
| Classifier | Linear SVM |
| C | 2 |

## Final Results

| Metric | Result |
|---|---|
| Testing Accuracy | 54.09% |
| Validation Accuracy | 54.40% |
| Macro Precision | 53.17% |
| Macro Recall | 54.09% |
| Macro F1-score | 53.16% |
| Correct Predictions | 4327 |
| Incorrect Predictions | 3673 |

## Model Development

| Experiment | Accuracy | Evaluation |
|---|---|---|
| Traditional SIFT + BoVW | 32.70% | Test |
| Hyperparameter Tuning | 34.15% | Test |
| Spatial Pyramid BoVW | 35.45% | Validation |
| Dense RootSIFT | 53.80% | Validation |
| Full Training Model | 54.40% | Validation |
| Final Model | 54.09% | Independent Test |

The experiments used different evaluation subsets, so the scores are not directly comparable.

## Confusion Matrix

![Confusion Matrix](results/final/confusion_matrix.png)

## Accuracy Per Class

![Class Accuracy](results/final/class_accuracy.png)

## Image Preprocessing

![Preprocessing](results/preprocessing_comparison.png)

## Traditional SIFT Features

![SIFT Features](results/sift_keypoints.png)

## Technologies

- Python
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Installation

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Download and extract the CIFAR-10 dataset as described above.

## Run the Application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

## GUI Features

- Image upload
- CIFAR-10 test image selection
- Traditional and Dense SIFT visualization
- Spatial BoVW histograms
- Actual and predicted classes
- Confusion matrix
- Classification report

Traditional SIFT is available for visualization.
The final classifier uses Dense RootSIFT.

## Limitations

The low resolution of CIFAR-10 images and the limitations of classical grayscale local features reduce classification performance, particularly for visually similar animal categories.

## Author

Karim Mohamed Hassan

Electronics and Communication Engineering

Arab Academy for Science, Technology and Maritime Transport (AASTMT)

## Purpose

Academic Computer Vision and Machine Learning Project.

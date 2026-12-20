
# CIFAR-10 Image Classification

A Computer Vision and Deep Learning university project comparing traditional image classification with modern deep learning techniques.

**Developed by Karim Mohamed Hassan**

## Project Overview

This project aims to classify CIFAR-10 images using two different approaches:

- Dense RootSIFT + Spatial Bag of Visual Words + Linear SVM.
- Convolutional Neural Network (CNN).

The project also provides an interactive Streamlit application for image classification, feature visualization, and model performance comparison.

## Dataset

The CIFAR-10 dataset contains:

- 60,000 RGB images
- Image size: 32 × 32 pixels
- 50,000 official training images
- 10,000 official testing images
- 10 image categories

### Classes

| Index | Class |
|---|---|
| 0 | Airplane |
| 1 | Automobile |
| 2 | Bird |
| 3 | Cat |
| 4 | Deer |
| 5 | Dog |
| 6 | Frog |
| 7 | Horse |
| 8 | Ship |
| 9 | Truck |

Both final models were evaluated using the same independent 8,000 testing images, with 800 images per class.

Dataset source:

https://www.cs.toronto.edu/~kriz/cifar.html

## Method 1: Traditional Computer Vision

### Image Preprocessing

- Image resizing to 128 × 128.
- Grayscale conversion.
- Contrast enhancement using CLAHE.

### Feature Extraction

- Traditional SIFT.
- Dense SIFT.
- RootSIFT descriptors.
- 128-dimensional feature descriptors.

### SIFT Visualization

![SIFT Keypoints](results/sift_keypoints.png)

### Bag of Visual Words

K-means clustering is used to construct a visual vocabulary.

- Vocabulary size: 500 visual words.
- Spatial regions: 5.
- Final feature vector: 2500 dimensions.

### Classification

Linear Support Vector Machine (SVM).

- Training images: 48,000
- C parameter: 2
- Independent testing images: 8,000
- Final accuracy: 54.09%

## Method 2: Convolutional Neural Network

A custom CNN was implemented using PyTorch to improve classification performance.

Unlike the traditional approach, the CNN learns features directly from RGB images.

### CNN Preprocessing

- RGB image representation.
- Tensor conversion.
- Image normalization.
- Random cropping.
- Random horizontal flipping.

### CNN Architecture

| Layer | Output Shape |
|---|---|
| Input Image | 3 × 32 × 32 |
| Conv + BatchNorm + ReLU + MaxPool | 32 × 16 × 16 |
| Conv + BatchNorm + ReLU + MaxPool | 64 × 8 × 8 |
| Two Convolutions + BatchNorm + ReLU + MaxPool | 128 × 4 × 4 |
| Flatten | 2048 |
| Fully Connected + ReLU + Dropout | 256 |
| Output Logits | 10 |

### CNN Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Training Images | 48,000 |
| Validation Images | 2,000 |
| Testing Images | 8,000 |
| Epochs | 15 |
| Batch Size | 128 |
| Initial Learning Rate | 0.001 |
| Optimizer | AdamW |
| Loss Function | Cross Entropy |
| Dropout | 0.4 |
| Learning Rate Scheduler | Cosine Annealing |
| Training Device | CPU |
| Training Time | 24.30 Minutes |
| Best Validation Accuracy | 83.80% |

The best CNN model is saved automatically based on validation accuracy.

The independent final testing images are not used during CNN training or model selection.

## Final Results

Both models were evaluated using the same independent test dataset containing 8,000 images.

Precision, Recall and F1-score are macro-averaged.

| Metric | Dense RootSIFT + BoVW + SVM | CNN |
|---|---:|---:|
| Accuracy | 54.09% | **82.47%** |
| Precision | 53.17% | **82.36%** |
| Recall | 54.09% | **82.48%** |
| F1-score | 53.16% | **82.38%** |
| Correct Predictions | 4327 | **6598** |
| Incorrect Predictions | 3673 | **1402** |
| Testing Images | 8000 | 8000 |

The CNN improved classification accuracy by 28.39 percentage points and correctly classified 2,271 additional images.

## Model Accuracy Comparison

![Model Comparison](results/cnn/model_comparison.png)

## Traditional Model Results

### Confusion Matrix

![SVM Confusion Matrix](results/final/confusion_matrix.png)

### Accuracy Per Class

![SVM Class Accuracy](results/final/class_accuracy.png)

## CNN Results

### Confusion Matrix

![CNN Confusion Matrix](results/cnn/confusion_matrix.png)

### Accuracy Per Class

![CNN Class Accuracy](results/cnn/class_accuracy.png)

### Training and Validation Accuracy

![Accuracy Curve](results/cnn/accuracy_curve.png)

### Training and Validation Loss

![Loss Curve](results/cnn/loss_curve.png)

### Classification Reports

- [SIFT + SVM Report](results/final/final_report.txt)
- [CNN Report](results/cnn/cnn_report.txt)

## Interactive Application

The project includes a Streamlit graphical user interface.

### Application Features

- Select images from the CIFAR-10 test dataset.
- Upload custom images.
- Traditional SIFT keypoint visualization.
- Dense SIFT keypoint visualization.
- Image preprocessing visualization.
- Spatial BoVW histogram visualization.
- SIFT + SVM classification.
- CNN classification.
- Side-by-side model comparison.
- CNN softmax confidence scores.
- Classification performance metrics.
- Confusion matrices.
- Accuracy and loss curves.

## Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- PyTorch
- Torchvision
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Pillow
- Git and GitHub

## Project Structure

```text
CIFAR10_Project/
├── app.py
├── load_dataset.py
├── preprocessing.py
├── sift_features.py
├── dense_sift.py
├── bovw.py
├── spatial_bovw.py
├── train_svm.py
├── improve_model.py
├── evaluate.py
├── full_training.py
├── final_test.py
├── cnn_training.py
├── cnn_evaluation.py
├── models/
│   ├── dense_kmeans.pkl
│   ├── full_svm.pkl
│   └── cnn_model.pth
├── results/
│   ├── final/
│   └── cnn/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/KarimAbdelazeem/CIFAR10-Image-Classification.git
cd CIFAR10-Image-Classification
```

### 2. Create a Virtual Environment

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

The original project environment uses Windows, Python 3.14 and PyTorch CPU. Other environments may require compatible package versions.

### 4. Download the Dataset

Download the CIFAR-10 Python version from:

https://www.cs.toronto.edu/~kriz/cifar.html

Extract the dataset into the following directory:

```text
dataset/
└── cifar-10-batches-py/
    ├── batches.meta
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

## Running the Project

### Run the Interactive Application

```bash
python -m streamlit run app.py
```

### Evaluate the Traditional Model

```bash
python final_test.py
```

### Train the CNN Model

```bash
python cnn_training.py
```

CNN retraining is optional because the trained model is included in the repository. Retraining replaces the saved CNN checkpoint and training history.

### Evaluate the CNN Model

```bash
python cnn_evaluation.py
```

CNN evaluation uses the same saved test indices as the traditional model. Run the traditional model evaluation first if its saved predictions are missing.

## Limitations

- The classifiers support only the ten CIFAR-10 categories.
- External images may produce inaccurate predictions.
- Low image resolution can affect classification performance.
- Similar object categories can be difficult to distinguish.
- CNN confidence scores are not calibrated probabilities.

## Future Improvements

- Deeper CNN architectures.
- Transfer learning using ResNet.
- Advanced data augmentation.
- Hyperparameter optimization.
- Probability calibration.
- Improved classification of visually similar categories.

## Conclusion

This project demonstrates the difference between traditional computer vision and deep learning approaches.

The traditional Dense RootSIFT + Spatial BoVW + SVM model achieved a final accuracy of 54.09%.

The CNN achieved a final accuracy of 82.47%, representing an improvement of 28.39 percentage points on the same independent testing dataset.

The results demonstrate the effectiveness of CNN-based automatic feature learning for CIFAR-10 image classification.

## Author

- Karim Mohamed Hassan

University Computer Vision Project

import os
import time
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split


SEED = 42
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class CIFAR10CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def main():

    torch.set_num_threads(
        min(6, os.cpu_count() or 1)
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device, flush=True)

    os.makedirs("models", exist_ok=True)
    os.makedirs("results/cnn", exist_ok=True)

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_dataset = datasets.CIFAR10(
        root="dataset",
        train=True,
        download=False,
        transform=train_transform
    )

    val_dataset = datasets.CIFAR10(
        root="dataset",
        train=True,
        download=False,
        transform=val_transform
    )

    train_indices, val_indices = train_test_split(
        np.arange(len(train_dataset)),
        test_size=2000,
        random_state=SEED,
        stratify=train_dataset.targets
    )

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training images:", len(train_indices))
    print("Validation images:", len(val_indices))

    model = CIFAR10CNN().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0005
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    best_accuracy = -1.0
    start_time = time.time()

    with open(
        "results/cnn/training_history.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Epoch",
            "Train Loss",
            "Train Accuracy",
            "Validation Loss",
            "Validation Accuracy"
        ])

        for epoch in range(EPOCHS):

            model.train()

            train_loss = 0
            train_correct = 0
            train_total = 0

            for batch, (images, labels) in enumerate(
                train_loader
            ):

                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * labels.size(0)

                train_correct += (
                    outputs.argmax(1) == labels
                ).sum().item()

                train_total += labels.size(0)

                if (batch + 1) % 50 == 0:
                    print(
                        f"Epoch {epoch + 1}/{EPOCHS} | "
                        f"Batch {batch + 1}/{len(train_loader)}",
                        flush=True
                    )

            train_accuracy = (
                100 * train_correct / train_total
            )

            train_loss /= train_total

            model.eval()

            val_loss = 0
            val_correct = 0
            val_total = 0

            with torch.no_grad():

                for images, labels in val_loader:

                    images = images.to(device)
                    labels = labels.to(device)

                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_loss += (
                        loss.item() * labels.size(0)
                    )

                    val_correct += (
                        outputs.argmax(1) == labels
                    ).sum().item()

                    val_total += labels.size(0)

            val_accuracy = (
                100 * val_correct / val_total
            )

            val_loss /= val_total

            scheduler.step()

            writer.writerow([
                epoch + 1,
                train_loss,
                train_accuracy,
                val_loss,
                val_accuracy
            ])

            f.flush()

            print(
                f"\nEpoch {epoch + 1}/{EPOCHS}"
                f" | Train Loss: {train_loss:.4f}"
                f" | Train Accuracy: {train_accuracy:.2f}%"
                f" | Val Loss: {val_loss:.4f}"
                f" | Val Accuracy: {val_accuracy:.2f}%",
                flush=True
            )

            if val_accuracy > best_accuracy:

                best_accuracy = val_accuracy

                torch.save(
                    model.state_dict(),
                    "models/cnn_model.pth"
                )

                print("Best CNN model saved!")

    print("\nTraining Completed!")
    print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
    print(f"Training Time: {(time.time() - start_time)/60:.2f} minutes")


if __name__ == "__main__":
    main()
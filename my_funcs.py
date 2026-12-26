from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


import numpy as np
import torch


def conver_to_tenser(X):
    return torch.tensor(np.asarray(X), dtype=torch.float32)


def data_split(X, y, stratify=None, scale=False):
    # X_train, X_test, y_train, y_test = to_tensor(X, y, stratify=None, scale=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape:  {y_test.shape}")

    if scale:
        print(
            "Scaling X_train and applying the same transformation to X_test,\n while keeping y_train and y_test unscaled because this is a classification problem."
        )
        scaler = StandardScaler()
        X_train_ = scaler.fit_transform(X_train)
        X_test_ = scaler.transform(X_test)
        return X_train_, X_test_, y_train, y_test
    else:
        return X_train, X_test, y_train, y_test


def to_tensor(X_train, X_test, y_train, y_test, reshape_n=1):
    # X_train, X_test, y_train, y_test = to_tensor(X_train, X_test, y_train, y_test, reshape_n=1)
    X_train = conver_to_tenser(X_train)
    X_test = conver_to_tenser(X_test)
    y_train = conver_to_tenser(y_train).reshape(-1, reshape_n)
    y_test = conver_to_tenser(y_test).reshape(-1, reshape_n)
    print("\n========== TENSOR CONVERSION ==========")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape:  {y_test.shape}")

    return X_train, X_test, y_train, y_test


def plot_losses(train_losses, test_losses):
    plt.figure(figsize=(8, 5))

    plt.plot(range(len(train_losses)), train_losses, label="Train Loss")
    plt.plot(range(len(test_losses)), test_losses, label="Test Loss")
    # plt.plot(range(1, epochs + 1), train_losses, label="Train Loss")
    # plt.plot(range(1, epochs + 1), test_losses, label="Test Loss")

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("MLP Training and Testing Loss")
    plt.legend()
    plt.grid()
    plt.show()


def classification_metrics(predition, y_test):
    # Accuracy, precision, recall, f1, roc_auc = classification_metrics(predition, y_test)
    Accuracy = accuracy_score(predition, y_test)
    precision = precision_score(predition, y_test)
    recall = recall_score(predition, y_test)
    f1 = f1_score(predition, y_test)
    roc_auc = roc_auc_score(predition, y_test)

    return Accuracy, precision, recall, f1, roc_auc

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from my_funcs import data_split, plot_losses, to_tensor, classification_metrics

# ==================================================
# 1. Load dataset
# ==================================================
df = pd.read_csv("titanic.csv")

X = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
y = df["Survived"]

# ==================================================
# 2. Split dataset
# ==================================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# ==================================================
# 3. Define numerical and categorical features
# ==================================================
num_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
cat_features = ["Sex", "Embarked"]

# ==================================================
# 4. Numerical preprocessing
# ==================================================
num_transformer = Pipeline(
    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
)

# ==================================================
# 5. Categorical preprocessing
# ==================================================
cat_transformer = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

# ==================================================
# 6. Combine preprocessing
# ==================================================
preprocessor = ColumnTransformer(
    [("num", num_transformer, num_features), ("cat", cat_transformer, cat_features)]
)

# ==================================================
# 7. Fit and transform
# ==================================================
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# ==================================================
# 8. Convert to PyTorch tensors
# ==================================================
X_train, X_val, y_train, y_val = to_tensor(
    X_train_processed, X_val_processed, y_train, y_val, reshape_n=1
)

_, X_test, _, y_test = to_tensor(
    X_train_processed,
    X_test_processed,
    y_train if False else y_test,
    y_test,
    reshape_n=1,
)

# ==================================================
# 9. Create DataLoader
# ==================================================
train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# ==================================================
# 10. Define neural network
# ==================================================
model = nn.Sequential(
    nn.Linear(X_train.shape[1], 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.Tanh(),
    nn.Linear(16, 1),
    nn.Sigmoid(),
)

# ==================================================
# 11. Loss and optimizer
# ==================================================
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# ==================================================
# Early Stopping settings
# ==================================================
patience = 20
best_val_loss = float("inf")
counter = 0
best_model_state = None

# ==================================================
# 12. Training with Early Stopping
# ==================================================
epochs = 2000
train_losses = []
val_losses = []

for epoch in range(epochs):

    model.train()
    running_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        output = model(X_batch)
        loss = criterion(output, y_batch)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)

    train_loss = running_loss / len(train_dataset)
    train_losses.append(train_loss)

    # Validation
    model.eval()

    with torch.no_grad():
        val_output = model(X_val)
        val_loss = criterion(val_output, y_val).item()

    val_losses.append(val_loss)

    # Early Stopping
    if val_loss < best_val_loss - 0.0001:

        best_val_loss = val_loss
        counter = 0

        best_model_state = {
            key: value.clone() for key, value in model.state_dict().items()
        }

        best_epoch = epoch + 1

    else:
        counter += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

    if counter >= patience:
        print(f"\nEarly stopping at epoch {epoch + 1}")
        break

# Restore best model
model.load_state_dict(best_model_state)

print(f"Best Epoch: {best_epoch}")
print(f"Best Validation Loss: {best_val_loss:.4f}")

# ==================================================
# 13. Plot Training and Validation Loss
# ==================================================
plt.figure(figsize=(12, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.axvline(
    best_epoch - 1, color="red", linestyle="--", label=f"Best Epoch: {best_epoch}"
)

plt.xlabel("Epoch")
plt.ylabel("BCE Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==================================================
# 14. Final Test Evaluation
# ==================================================
model.eval()

with torch.no_grad():
    probabilities = model(X_test).numpy().ravel()
    predictions = (probabilities >= 0.5).astype(int)

y_true = y_test.numpy().ravel()

print("\nTest Accuracy:")
print(f"{accuracy_score(y_true, predictions):.4f}")

print("\nClassification Report:")
print(classification_report(y_true, predictions))

# ==================================================
# 15. Predicted Probabilities
# ==================================================
results = pd.DataFrame(
    {
        "Actual": y_true.astype(int),
        "Prediction": predictions,
        "Probability": probabilities,
    }
)

print("\nPredicted Probabilities:")
print(results.to_string(index=False))

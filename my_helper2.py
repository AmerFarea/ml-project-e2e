# ============================================================
# MACHINE LEARNING & PYTHON COMPLETE REFERENCE
# Descriptions + practical callable examples
#
# The examples are illustrative code snippets.
# They are printed as documentation; they are not executed.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. PYTHON & SCIKIT-LEARN
# ============================================================


def helper_func():

    print("""
============================================================
PYTHON & SCIKIT-LEARN REFERENCE
============================================================

1. PYTHON INTROSPECTION
------------------------------------------------------------

help(object)
    Displays documentation for an object.

    Example:
        help(list)
        help(pd.DataFrame)
        help(train_test_split)

dir(object)
    Lists available attributes and methods.

    Example:
        dir(pd.DataFrame)
        dir(model)

type(object)
    Returns the object's type.

    Example:
        X = np.array([1, 2, 3])
        print(type(X))             # numpy.ndarray

isinstance(object, type)
    Checks whether an object belongs to a class.

    Example:
        isinstance(X, np.ndarray)
        isinstance(X, list)
        isinstance(model, object)

callable(object)
    Checks whether an object can be called.

    Example:
        callable(train_test_split)    # True
        callable(model.fit)            # True
        callable(X)                    # False

2. SCIKIT-LEARN MODEL INSPECTION
------------------------------------------------------------

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

model = SVC(C=1.0, kernel="rbf")

model.get_params()
    Returns model hyperparameters.

    Example:
        model.get_params()

model.get_params().keys()
    Lists available hyperparameter names.

    Example:
        print(model.get_params().keys())

model.set_params(C=10)
    Changes model hyperparameters.

    Example:
        model.set_params(C=10, kernel="linear")

model.get_params(deep=True)
    Returns parameters of nested estimators too.

    Example:
        pipeline.get_params(deep=True)

IMPORTANT:
    model._parameter_constraints is an internal attribute.
    Example:
            SVC._parameter_constraints["kernal][0].options


    It is not a stable public API. Avoid depending on it.

3. MODEL SELECTION AND DATA SPLITTING
------------------------------------------------------------

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    cross_validate,
    StratifiedKFold,
    KFold,
    TimeSeriesSplit,
    GridSearchCV,
    RandomizedSearchCV
)

train_test_split(X, y)
    Splits features and targets into training and testing sets.

    Example:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    stratify=y preserves class proportions in classification.

cross_val_score(model, X, y)
    Evaluates a model using cross-validation.

    Example:
        scores = cross_val_score(
            LogisticRegression(max_iter=1000),
            X,
            y,
            cv=5,
            scoring="accuracy"
        )

        print(scores)
        print("Mean accuracy:", scores.mean())

cross_validate(model, X, y)
    Evaluates multiple metrics and returns timing information.

    Example:
        results = cross_validate(
            model,
            X,
            y,
            cv=5,
            scoring=["accuracy", "precision", "recall", "f1"],
            return_train_score=True
        )

        print(results["test_accuracy"])
        print(results["test_f1"])
        print(results["fit_time"])

StratifiedKFold()
    Preserves class proportions across folds.

    Example:
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

KFold()
    Splits data into folds without preserving class proportions.

    Example:
        cv = KFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        for train_idx, val_idx in cv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]

TimeSeriesSplit()
    Preserves temporal ordering.

    Example:
        cv = TimeSeriesSplit(n_splits=5)

        for train_idx, test_idx in cv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]

GridSearchCV()
    Tests all specified hyperparameter combinations.

    Example:
        param_grid = {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"]
        }

        search = GridSearchCV(
            estimator=SVC(),
            param_grid=param_grid,
            cv=5,
            scoring="accuracy",
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        print(search.best_params_)
        print(search.best_score_)
        best_model = search.best_estimator_

RandomizedSearchCV()
    Tests randomly selected hyperparameter combinations.

    Example:
        param_distributions = {
            "C": [0.01, 0.1, 1, 10, 100],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"]
        }

        search = RandomizedSearchCV(
            estimator=SVC(),
            param_distributions=param_distributions,
            n_iter=10,
            cv=5,
            scoring="accuracy",
            random_state=42,
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        print(search.best_params_)

4. CLASSIFICATION EVALUATION
------------------------------------------------------------

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

accuracy_score(y_true, y_pred)
    Percentage of correctly classified observations.

    Example:
        accuracy = accuracy_score(y_test, y_pred)

precision_score(y_true, y_pred)
    TP / (TP + FP)

    Example:
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )

recall_score(y_true, y_pred)
    TP / (TP + FN)

    Example:
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

f1_score(y_true, y_pred)
    Harmonic mean of precision and recall.

    Example:
        f1 = f1_score(y_test, y_pred, zero_division=0)

classification_report(y_true, y_pred)
    Displays precision, recall, F1-score and support.

    Example:
        print(classification_report(
            y_test,
            y_pred,
            target_names=["Normal", "Anomaly"],
            zero_division=0
        ))

confusion_matrix(y_true, y_pred)
    Displays classification errors.

    Example:
        cm = confusion_matrix(y_test, y_pred)
        print(cm)

roc_auc_score(y_true, y_probability)
    Measures discrimination using ROC-AUC.

    Example:
        probabilities = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)

average_precision_score(y_true, y_probability)
    Summarizes the precision-recall curve.

    Example:
        ap = average_precision_score(
            y_test,
            model.predict_proba(X_test)[:, 1]
        )

5. IMPORTANT SCIKIT-LEARN CONCEPTS
------------------------------------------------------------

Estimator:
    An object implementing fit().

Transformer:
    An object implementing fit() and transform().

Predictor:
    An object implementing predict().

fit(X, y):
    Learns model parameters from training data.

    Example:
        model.fit(X_train, y_train)

transform(X):
    Applies a previously learned transformation.

    Example:
        X_test_scaled = scaler.transform(X_test)

fit_transform(X):
    Learns and applies a transformation.

    Example:
        X_train_scaled = scaler.fit_transform(X_train)

predict(X):
    Generates predictions.

    Example:
        y_pred = model.predict(X_test)

predict_proba(X):
    Returns predicted class probabilities when supported.

    Example:
        y_probability = model.predict_proba(X_test)

score(X, y):
    Returns the estimator's default evaluation score.

    Example:
        test_score = model.score(X_test, y_test)

IMPORTANT:
    Fit preprocessing on training data only.
    Apply the learned transformation to test data.
    This prevents data leakage.

============================================================
""")


# ============================================================
# 2. NUMPY
# ============================================================


def numpy_helper():

    print("""
============================================================
NUMPY COMPLETE REFERENCE
============================================================

IMPORT:
    import numpy as np

1. ARRAY CREATION
------------------------------------------------------------

np.array()
    Creates an array.

    Example:
        arr = np.array([1, 2, 3])
        matrix = np.array([[1, 2], [3, 4]])

np.zeros()
    Creates an array filled with zeros.

    Example:
        np.zeros((3, 3))
        np.zeros((5, 2))

np.ones()
    Creates an array filled with ones.

    Example:
        np.ones((2, 3))

np.full()
    Creates an array filled with a constant.

    Example:
        np.full((2, 2), 5)

np.eye()
    Creates an identity matrix.

    Example:
        np.eye(3)

np.arange()
    Creates values using a step size.

    Example:
        np.arange(0, 10, 2)
        np.arange(0, 5, 0.5)

np.linspace()
    Creates equally spaced values.

    Example:
        np.linspace(0, 1, 5)
        np.linspace(0, 10, 100)

np.random.rand()
    Generates random values between 0 and 1.

    Example:
        np.random.rand(3, 2)

np.random.randint()
    Generates random integers.

    Example:
        np.random.randint(0, 10, size=5)

np.random.normal()
    Generates normally distributed values.

    Example:
        np.random.normal(
            loc=0,
            scale=1,
            size=(100, 3)
        )

2. ARRAY INFORMATION
------------------------------------------------------------

arr.shape
    Returns array dimensions.

    Example:
        arr.shape

arr.ndim
    Returns number of dimensions.

    Example:
        arr.ndim

arr.size
    Returns total number of elements.

    Example:
        arr.size

arr.dtype
    Returns the data type.

    Example:
        arr.dtype

arr.astype()
    Changes the data type.

    Example:
        arr_float = arr.astype(float)
        arr_int = arr.astype(np.int32)

3. INDEXING AND SLICING
------------------------------------------------------------

arr[0]
    First row or first element.

    Example:
        arr[0]

arr[-1]
    Last row or last element.

    Example:
        arr[-1]

arr[0, 1]
    Element in row 0, column 1.

    Example:
        matrix[0, 1]

arr[:, 0]
    First column.

    Example:
        matrix[:, 0]

arr[:, 1:]
    All rows, columns from index 1 onward.

    Example:
        matrix[:, 1:]

arr[arr > 3]
    Boolean filtering.

    Example:
        arr[arr > 3]

np.where()
    Conditional selection or replacement.

    Example:
        np.where(arr > 3, 1, 0)

4. RESHAPING AND COMBINING
------------------------------------------------------------

reshape()
    Changes array dimensions.

    Example:
        arr = np.arange(12)
        arr.reshape(3, 4)

flatten()
    Returns a flattened copy.

    Example:
        matrix.flatten()

ravel()
    Returns a flattened view when possible.

    Example:
        matrix.ravel()

T
    Transposes the array.

    Example:
        matrix.T

np.concatenate()
    Joins arrays along an existing axis.

    Example:
        a = np.array([[1, 2]])
        b = np.array([[3, 4]])
        np.concatenate([a, b], axis=0)

np.vstack()
    Combines arrays vertically.

    Example:
        np.vstack([a, b])

np.hstack()
    Combines arrays horizontally.

    Example:
        np.hstack([a, b])

np.expand_dims()
    Adds a dimension.

    Example:
        np.expand_dims(arr, axis=0)

np.squeeze()
    Removes dimensions of size 1.

    Example:
        np.squeeze(np.array([[[1, 2, 3]]]))

5. MATHEMATICAL OPERATIONS
------------------------------------------------------------

np.add(a, b)
    Element-wise addition.

    Example:
        np.add([1, 2], [3, 4])

np.subtract(a, b)
    Element-wise subtraction.

    Example:
        np.subtract([5, 6], [1, 2])

np.multiply(a, b)
    Element-wise multiplication.

    Example:
        np.multiply([2, 3], [4, 5])

np.divide(a, b)
    Element-wise division.

    Example:
        np.divide([10, 20], [2, 5])

np.power(a, 2)
    Raises elements to a power.

    Example:
        np.power(arr, 2)

np.sqrt(a)
    Calculates square roots.

    Example:
        np.sqrt([4, 9, 16])

np.exp(a)
    Calculates exponential values.

    Example:
        np.exp([0, 1, 2])

np.log(a)
    Calculates natural logarithms.

    Example:
        np.log([1, 2, 10])

np.abs(a)
    Calculates absolute values.

    Example:
        np.abs([-2, 0, 3])

Matrix multiplication:
    Example:
        A = np.array([[1, 2], [3, 4]])
        B = np.array([[5, 6], [7, 8]])
        C = A @ B
        C = np.matmul(A, B)

6. STATISTICS
------------------------------------------------------------

np.mean(arr)
    Arithmetic mean.

    Example:
        np.mean(arr)

np.median(arr)
    Median.

    Example:
        np.median(arr)

np.std(arr)
    Standard deviation.

    Example:
        np.std(arr, ddof=1)

np.var(arr)
    Variance.

    Example:
        np.var(arr, ddof=1)

np.percentile(arr, 75)
    75th percentile.

    Example:
        np.percentile(arr, 75)

np.min(arr)
np.max(arr)
np.sum(arr)
np.unique(arr)

    Examples:
        np.min(arr)
        np.max(arr)
        np.sum(arr)
        np.unique(arr)

Axis:
    axis=0: operate down rows, producing column results.
    axis=1: operate across columns, producing row results.

    Example:
        np.mean(matrix, axis=0)
        np.mean(matrix, axis=1)
        np.sum(matrix, axis=0)

7. LINEAR ALGEBRA
------------------------------------------------------------

np.dot(a, b)
    Dot product.

    Example:
        np.dot([1, 2], [3, 4])

np.linalg.inv(a)
    Matrix inverse.

    Example:
        A = np.array([[2, 1], [1, 2]])
        np.linalg.inv(A)

np.linalg.det(a)
    Determinant.

    Example:
        np.linalg.det(A)

np.linalg.eig(a)
    Eigenvalues and eigenvectors.

    Example:
        eigenvalues, eigenvectors = np.linalg.eig(A)

np.linalg.norm(a)
    Vector or matrix norm.

    Example:
        np.linalg.norm([3, 4])

np.linalg.solve(a, b)
    Solves Ax = b.

    Example:
        A = np.array([[3, 1], [1, 2]])
        b = np.array([9, 8])
        solution = np.linalg.solve(A, b)

8. MISSING AND INVALID VALUES
------------------------------------------------------------

np.isnan(arr)
    Detects NaN.

    Example:
        np.isnan(arr)

np.isinf(arr)
    Detects infinity.

    Example:
        np.isinf(arr)

np.nanmean(arr)
    Mean ignoring NaN.

    Example:
        np.nanmean([1, np.nan, 3])

np.nan_to_num(arr)
    Replaces NaN and infinite values.

    Example:
        np.nan_to_num(
            [1, np.nan, np.inf, -np.inf],
            nan=0,
            posinf=100,
            neginf=-100
        )

IMPORTANT:
    np.nan and None are not identical.
    Check numerical arrays for NaN and infinity.

============================================================
""")


# ============================================================
# 3. REGRESSION METRICS
# ============================================================


def regression_metrics_helper():

    print("""
============================================================
REGRESSION EVALUATION
============================================================

Regression predicts continuous numerical values.

Example applications:
    Predicting temperature, blood measurements,
    prices, or numerical time-dependent outcomes.

IMPORT:
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        root_mean_squared_error,
        r2_score,
        median_absolute_error,
        mean_absolute_percentage_error,
        max_error,
        explained_variance_score
    )

1. ERROR METRICS
------------------------------------------------------------

mean_absolute_error(y_true, y_pred)
    MAE = mean(|y_true - y_pred|)

    Easy to interpret in original target units.

    Example:
        mae = mean_absolute_error(y_test, y_pred)

mean_squared_error(y_true, y_pred)
    MSE = mean((y_true - y_pred)^2)

    Penalizes large errors more strongly.

    Example:
        mse = mean_squared_error(y_test, y_pred)

root_mean_squared_error(y_true, y_pred)
    RMSE = sqrt(MSE)

    Expressed in original target units.

    Example:
        rmse = root_mean_squared_error(y_test, y_pred)

    For older scikit-learn versions:
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

mean_absolute_percentage_error(y_true, y_pred)
    Percentage-based error.

    Example:
        mape = mean_absolute_percentage_error(
            y_test, y_pred
        )

    CAUTION:
        MAPE can be problematic when actual values are
        zero or close to zero.

median_absolute_error(y_true, y_pred)
    Robust to large outliers.

    Example:
        median_ae = median_absolute_error(
            y_test, y_pred
        )

max_error(y_true, y_pred)
    Largest absolute prediction error.

    Example:
        largest_error = max_error(y_test, y_pred)

2. MODEL PERFORMANCE
------------------------------------------------------------

r2_score(y_true, y_pred)
    Coefficient of determination.

    1.0 = perfect predictions.
    0.0 = equivalent to predicting the target mean.
    Negative = worse than that baseline.

    Example:
        r2 = r2_score(y_test, y_pred)

explained_variance_score(y_true, y_pred)
    Measures the proportion of target variance explained.

    Example:
        evs = explained_variance_score(
            y_test, y_pred
        )

3. CROSS-VALIDATION
------------------------------------------------------------

cross_val_score(
    model, X, y,
    cv=5,
    scoring="neg_mean_squared_error"
)

    Example:
        scores = cross_val_score(
            Ridge(alpha=1.0),
            X,
            y,
            cv=5,
            scoring="neg_mean_squared_error"
        )

        mse_scores = -scores
        rmse_scores = np.sqrt(-scores)

cross_validate(
    model, X, y,
    cv=5,
    scoring=["r2", "neg_mean_absolute_error"],
    return_train_score=True
)

    Example:
        results = cross_validate(
            Ridge(),
            X,
            y,
            cv=5,
            scoring=["r2", "neg_mean_absolute_error"],
            return_train_score=True
        )

        print(results["test_r2"])
        print(-results["test_neg_mean_absolute_error"])

IMPORTANT:
    Scikit-learn uses negative values for loss scorers
    because its search procedures maximize scores.

4. CHOOSING A METRIC
------------------------------------------------------------

MAE:
    When typical absolute error matters.

RMSE:
    When large errors are especially costly.

R²:
    When measuring explained variation.

MAPE:
    When percentage errors are meaningful and targets
    are safely away from zero.

MULTI-OUTPUT REGRESSION:
    Example:
        mae_per_output = mean_absolute_error(
            y_test,
            y_pred,
            multioutput="raw_values"
        )

        rmse_per_output = np.sqrt(
            mean_squared_error(
                y_test,
                y_pred,
                multioutput="raw_values"
            )
        )

============================================================
""")


# ============================================================
# 4. PYTORCH
# ============================================================


def pytorch_helper():

    print("""
============================================================
PYTORCH COMPLETE REFERENCE
============================================================

IMPORT:
    import torch
    import torch.nn as nn
    import torch.optim as optim

1. TENSOR CREATION
------------------------------------------------------------

torch.tensor()
    Creates a tensor from existing data.

    Example:
        x = torch.tensor([1, 2, 3])
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

torch.zeros()
    Creates zeros.

    Example:
        torch.zeros(3, 3)

torch.ones()
    Creates ones.

    Example:
        torch.ones(2, 3)

torch.randn()
    Samples from a standard normal distribution.

    Example:
        torch.randn(3, 3)

torch.arange()
    Creates a range.

    Example:
        torch.arange(0, 10)

torch.linspace()
    Creates equally spaced values.

    Example:
        torch.linspace(0, 1, 5)

2. TENSOR INFORMATION
------------------------------------------------------------

x.shape
    Tensor dimensions.

    Example:
        x.shape

x.ndim
    Number of dimensions.

    Example:
        x.ndim

x.dtype
    Tensor data type.

    Example:
        x.dtype

x.device
    CPU or GPU.

    Example:
        x.device

x.numel()
    Number of elements.

    Example:
        x.numel()

x.requires_grad
    Indicates whether autograd tracks operations.

    Example:
        x.requires_grad

3. SHAPE OPERATIONS
------------------------------------------------------------

x.reshape()
    Changes shape.

    Example:
        x = torch.arange(6)
        x.reshape(2, 3)

x.view()
    Returns a view when memory layout allows.

    Example:
        x.view(2, 3)

x.squeeze()
    Removes dimensions of size 1.

    Example:
        x = torch.randn(1, 3, 1)
        x.squeeze()

x.unsqueeze()
    Adds a dimension.

    Example:
        x = torch.tensor([1, 2, 3])
        x.unsqueeze(0)

x.transpose()
    Swaps two dimensions.

    Example:
        x = torch.randn(2, 3)
        x.transpose(0, 1)

x.permute()
    Reorders dimensions.

    Example:
        x = torch.randn(2, 3, 4)
        x.permute(2, 0, 1)

torch.cat()
    Concatenates tensors.

    Example:
        a = torch.ones(2, 3)
        b = torch.zeros(2, 3)
        torch.cat([a, b], dim=0)

torch.stack()
    Creates a new dimension.

    Example:
        torch.stack([a, b], dim=0)

4. AUTOGRAD
------------------------------------------------------------

x.requires_grad_(True)
    Enables gradient tracking.

    Example:
        x = torch.tensor(2.0, requires_grad=True)

loss.backward()
    Computes gradients.

    Example:
        loss = x ** 2
        loss.backward()
        print(x.grad)          # 4

x.grad
    Accesses gradients.

    Example:
        print(x.grad)

optimizer.zero_grad()
    Clears old gradients.

    Example:
        optimizer.zero_grad()

torch.no_grad()
    Disables gradient tracking.

    Example:
        with torch.no_grad():
            predictions = model(X_test)

torch.inference_mode()
    Optimized context for inference.

    Example:
        model.eval()
        with torch.inference_mode():
            predictions = model(X_test)

IMPORTANT:
    Gradients accumulate by default.
    Clear them before each training step.

5. NEURAL NETWORK LAYERS
------------------------------------------------------------

nn.Linear(in_features, out_features)
    Fully connected layer.

    Example:
        layer = nn.Linear(10, 5)
        output = layer(torch.randn(4, 10))

nn.ReLU()
    Rectified linear activation.

    Example:
        activation = nn.ReLU()
        output = activation(torch.tensor([-1.0, 2.0]))

nn.Sigmoid()
    Maps values to [0, 1].

    Example:
        sigmoid = nn.Sigmoid()
        probabilities = sigmoid(torch.tensor([0.0, 2.0]))

nn.Tanh()
    Maps values to [-1, 1].

    Example:
        tanh = nn.Tanh()

nn.Dropout(0.2)
    Randomly disables neurons during training.

    Example:
        dropout = nn.Dropout(p=0.2)

nn.BatchNorm1d(features)
    Normalizes batches of features.

    Example:
        batch_norm = nn.BatchNorm1d(10)

nn.Conv2d()
    Two-dimensional convolution.

    Example:
        conv = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

nn.LSTM()
    Recurrent neural network layer.

    Example:
        lstm = nn.LSTM(
            input_size=10,
            hidden_size=32,
            num_layers=2,
            batch_first=True
        )

6. LOSS FUNCTIONS
------------------------------------------------------------

nn.MSELoss()
    Regression.

    Example:
        criterion = nn.MSELoss()
        loss = criterion(predictions, targets)

nn.L1Loss()
    Absolute-error regression.

    Example:
        criterion = nn.L1Loss()

nn.SmoothL1Loss()
    Smooth combination of L1 and L2 behavior.

    Example:
        criterion = nn.SmoothL1Loss()

nn.BCEWithLogitsLoss()
    Binary classification with logits.

    Example:
        criterion = nn.BCEWithLogitsLoss()
        logits = model(X).squeeze(1)
        loss = criterion(logits, y.float())

nn.CrossEntropyLoss()
    Multiclass classification with logits.

    Example:
        criterion = nn.CrossEntropyLoss()
        logits = model(X)
        loss = criterion(logits, y.long())

IMPORTANT:
    CrossEntropyLoss expects raw logits.
    Do not apply Softmax before CrossEntropyLoss.

7. OPTIMIZERS
------------------------------------------------------------

optim.SGD()
    Stochastic gradient descent.

    Example:
        optimizer = optim.SGD(
            model.parameters(),
            lr=0.01,
            momentum=0.9
        )

optim.Adam()
    Adaptive moment estimation.

    Example:
        optimizer = optim.Adam(
            model.parameters(),
            lr=0.001
        )

optim.AdamW()
    Adam with decoupled weight decay.

    Example:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=0.001,
            weight_decay=1e-4
        )

optim.RMSprop()
    Adaptive learning-rate optimizer.

    Example:
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=0.001
        )

8. TRAINING WORKFLOW
------------------------------------------------------------

model.train()
    Enables training behavior.

    Example:
        model.train()

optimizer.zero_grad()
    Clears gradients.

    Example:
        optimizer.zero_grad()

outputs = model(X_train)
    Forward pass.

    Example:
        outputs = model(X_batch)

loss = criterion(outputs, y_train)
    Calculates loss.

    Example:
        loss = criterion(outputs, y_batch)

loss.backward()
    Backpropagation.

    Example:
        loss.backward()

optimizer.step()
    Updates model parameters.

    Example:
        optimizer.step()

COMPLETE TRAINING STEP:

    model.train()

    optimizer.zero_grad()

    predictions = model(X_batch)
    loss = criterion(predictions, y_batch)

    loss.backward()
    optimizer.step()

9. EVALUATION
------------------------------------------------------------

model.eval()
    Enables evaluation behavior.

    Example:
        model.eval()

torch.inference_mode()
    Disables gradient tracking for inference.

    Example:
        model.eval()

        with torch.inference_mode():
            predictions = model(X_test)

IMPORTANT:
    eval() does not disable autograd.
    Use eval() together with inference_mode()
    for normal inference.

10. GPU
------------------------------------------------------------

torch.cuda.is_available()
    Checks CUDA availability.

    Example:
        torch.cuda.is_available()

torch.device()
    Selects CPU or GPU.

    Example:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

model.to(device)
    Moves model to device.

    Example:
        model = model.to(device)

x.to(device)
    Moves tensor to device.

    Example:
        X_train = X_train.to(device)

IMPORTANT:
    Moving a tensor to a device returns a tensor.
    Assign the result.

11. SAVING AND LOADING
------------------------------------------------------------

torch.save()
    Saves model parameters.

    Example:
        torch.save(
            model.state_dict(),
            "model.pth"
        )

model.load_state_dict()
    Loads model parameters.

    Example:
        model.load_state_dict(
            torch.load(
                "model.pth",
                map_location=device,
                weights_only=True
            )
        )

Prefer state_dict for model persistence.

============================================================
""")


# ============================================================
# 5. ADVANCED PYTORCH
# ============================================================


def pytorch_advanced_helper():

    print("""
============================================================
ADVANCED PYTORCH REFERENCE
============================================================

1. DATASET AND DATALOADER
------------------------------------------------------------

from torch.utils.data import Dataset, DataLoader, TensorDataset

Dataset:
    Defines how individual samples are retrieved.

DataLoader:
    Creates batches, optionally shuffles samples,
    and supports parallel data loading.

TensorDataset:
    Wraps tensors into a dataset.

    Example:
        X = torch.randn(100, 5)
        y = torch.randn(100, 1)

        dataset = TensorDataset(X, y)

        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=True
        )

Custom Dataset example:

        class CustomDataset(Dataset):

            def __init__(self, X, y):
                self.X = X
                self.y = y

            def __len__(self):
                return len(self.X)

            def __getitem__(self, index):
                return self.X[index], self.y[index]

        dataset = CustomDataset(X, y)

        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=True
        )

Iterating through batches:

        for X_batch, y_batch in loader:
            predictions = model(X_batch)

2. TRAINING CONTROL
------------------------------------------------------------

model.train()
    Activates training behavior.

    Example:
        model.train()

model.eval()
    Activates evaluation behavior.

    Example:
        model.eval()

torch.no_grad()
    Disables gradient calculation.

    Example:
        with torch.no_grad():
            output = model(X_test)

torch.inference_mode()
    Optimized inference context.

    Example:
        with torch.inference_mode():
            output = model(X_test)

3. LEARNING RATE SCHEDULING
------------------------------------------------------------

StepLR:
    Reduces learning rate after a fixed number of epochs.

    Example:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.5
        )

        for epoch in range(50):
            train_one_epoch()
            scheduler.step()

ReduceLROnPlateau:
    Reduces learning rate when validation performance
    stops improving.

    Example:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5
        )

        scheduler.step(validation_loss)

CosineAnnealingLR:
    Applies cosine-shaped learning-rate decay.

    Example:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=50
        )

OneCycleLR:
    Changes learning rate according to a one-cycle policy.

    Example:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=0.01,
            epochs=20,
            steps_per_epoch=len(train_loader)
        )

        # Call scheduler.step() after every optimizer step.

4. GRADIENT MANAGEMENT
------------------------------------------------------------

clip_grad_norm_()
    Limits the global gradient norm.

    Example:
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

clip_grad_value_()
    Clips individual gradient values.

    Example:
        torch.nn.utils.clip_grad_value_(
            model.parameters(),
            clip_value=0.5
        )

zero_grad(set_to_none=True)
    Clears gradients efficiently.

    Example:
        optimizer.zero_grad(set_to_none=True)

5. MODEL INSPECTION
------------------------------------------------------------

model.parameters()
    Returns model parameters.

    Example:
        for parameter in model.parameters():
            print(parameter.shape)

model.named_parameters()
    Returns parameter names and values.

    Example:
        for name, parameter in model.named_parameters():
            print(name, parameter.shape)

model.named_modules()
    Returns model modules and their names.

    Example:
        for name, module in model.named_modules():
            print(name, module)

Number of parameters:

        total = sum(
            p.numel()
            for p in model.parameters()
        )

Trainable parameters:

        trainable = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

6. REGULARIZATION
------------------------------------------------------------

L1:
    Encourages sparse parameter values.

    Example:
        l1_lambda = 1e-5

        l1_penalty = sum(
            parameter.abs().sum()
            for parameter in model.parameters()
        )

        loss = data_loss + l1_lambda * l1_penalty

L2:
    Penalizes large squared parameter values.

    Example:
        l2_lambda = 1e-4

        l2_penalty = sum(
            (parameter ** 2).sum()
            for parameter in model.parameters()
        )

        loss = data_loss + l2_lambda * l2_penalty

Dropout:
    Randomly disables activations during training.

    Example:
        nn.Dropout(p=0.3)

Weight decay:
    Regularizes model parameters during optimization.

    Example:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.001,
            weight_decay=1e-4
        )

7. MIXED PRECISION
------------------------------------------------------------

torch.amp.autocast()
    Runs eligible operations using lower precision.

    Example:
        with torch.amp.autocast("cuda"):
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

torch.amp.GradScaler()
    Helps prevent gradient underflow in FP16 training.

    Example:
        scaler = torch.amp.GradScaler("cuda")

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

8. PERFORMANCE
------------------------------------------------------------

torch.compile(model)
    Compiles model operations for potential acceleration.

    Example:
        model = torch.compile(model)

torch.profiler.profile()
    Profiles computational performance.

    Example:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA
            ]
        ) as profiler:
            output = model(X)

        print(profiler.key_averages().table(
            sort_by="cpu_time_total"
        ))

9. REPRODUCIBILITY
------------------------------------------------------------

torch.manual_seed(42)
    Sets CPU random seed.

    Example:
        torch.manual_seed(42)

torch.cuda.manual_seed_all(42)
    Sets CUDA random seeds.

    Example:
        torch.cuda.manual_seed_all(42)

Deterministic algorithms:

        torch.use_deterministic_algorithms(True)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

NOTE:
    Deterministic settings may reduce performance or
    make some operations unavailable.

============================================================
""")


# ============================================================
# 6. TENSORFLOW / KERAS
# ============================================================


def tensorflow_helper():

    print("""
============================================================
TENSORFLOW / KERAS REFERENCE
============================================================

IMPORT:

    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

1. TENSOR CREATION
------------------------------------------------------------

tf.constant()
    Creates a constant tensor.

    Example:
        x = tf.constant([1, 2, 3])

tf.zeros()
    Creates zeros.

    Example:
        tf.zeros((3, 3))

tf.ones()
    Creates ones.

    Example:
        tf.ones((2, 3))

tf.random.normal()
    Generates normally distributed values.

    Example:
        tf.random.normal((100, 5))

tf.range()
    Creates a range.

    Example:
        tf.range(0, 10)

tf.linspace()
    Creates equally spaced values.

    Example:
        tf.linspace(0.0, 1.0, 5)

2. TENSOR INFORMATION
------------------------------------------------------------

x.shape
    Tensor dimensions.

    Example:
        x.shape

x.dtype
    Tensor data type.

    Example:
        x.dtype

tf.rank(x)
    Number of dimensions.

    Example:
        tf.rank(x)

tf.size(x)
    Number of elements.

    Example:
        tf.size(x)

3. TENSOR OPERATIONS
------------------------------------------------------------

tf.reshape()
    Changes shape.

    Example:
        tf.reshape(x, (2, 3))

tf.transpose()
    Transposes dimensions.

    Example:
        tf.transpose(x)

tf.expand_dims()
    Adds a dimension.

    Example:
        tf.expand_dims(x, axis=0)

tf.squeeze()
    Removes dimensions of size 1.

    Example:
        tf.squeeze(x)

tf.concat()
    Concatenates tensors.

    Example:
        tf.concat([x, x], axis=0)

tf.stack()
    Creates a new dimension.

    Example:
        tf.stack([x, x], axis=0)

tf.reduce_mean()
    Calculates mean.

    Example:
        tf.reduce_mean(x, axis=0)

tf.reduce_sum()
    Calculates sum.

    Example:
        tf.reduce_sum(x, axis=0)

tf.reduce_max()
    Calculates maximum.

    Example:
        tf.reduce_max(x)

tf.reduce_min()
    Calculates minimum.

    Example:
        tf.reduce_min(x)

4. NEURAL NETWORK LAYERS
------------------------------------------------------------

layers.Dense(64, activation="relu")
    Fully connected layer.

    Example:
        layers.Dense(64, activation="relu")

layers.Dense(1)
    Single output layer.

    Example:
        layers.Dense(1, activation="linear")

layers.Dropout(0.2)
    Regularization.

    Example:
        layers.Dropout(0.2)

layers.BatchNormalization()
    Batch normalization.

    Example:
        layers.BatchNormalization()

layers.Conv2D()
    Convolutional layer.

    Example:
        layers.Conv2D(
            filters=32,
            kernel_size=3,
            activation="relu"
        )

layers.MaxPooling2D()
    Downsampling.

    Example:
        layers.MaxPooling2D(pool_size=2)

layers.LSTM()
    Recurrent neural network.

    Example:
        layers.LSTM(
            units=64,
            return_sequences=True
        )

5. MODEL CREATION
------------------------------------------------------------

keras.Sequential()
    Creates a sequential model.

    Example:
        model = keras.Sequential([
            layers.Input(shape=(10,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(1)
        ])

6. COMPILATION
------------------------------------------------------------

model.compile()
    Configures optimizer, loss and metrics.

    Example:
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=0.001
            ),
            loss="mse",
            metrics=["mae"]
        )

7. TRAINING
------------------------------------------------------------

model.fit()
    Trains the model.

    Example:
        history = model.fit(
            X_train,
            y_train,
            epochs=100,
            batch_size=32,
            validation_data=(X_val, y_val),
            verbose=1
        )

Using early stopping:

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=100,
            callbacks=[early_stop]
        )

8. EVALUATION AND PREDICTION
------------------------------------------------------------

model.evaluate()
    Evaluates the model.

    Example:
        test_loss, test_mae = model.evaluate(
            X_test, y_test
        )

model.predict()
    Generates predictions.

    Example:
        predictions = model.predict(X_test)

history.history
    Returns training history.

    Example:
        print(history.history.keys())
        plt.plot(history.history["loss"])
        plt.plot(history.history["val_loss"])
        plt.show()

model.summary()
    Displays architecture.

    Example:
        model.summary()

model.get_config()
    Returns model configuration.

    Example:
        config = model.get_config()

model.get_weights()
    Returns model weights.

    Example:
        weights = model.get_weights()

9. CALLBACKS
------------------------------------------------------------

EarlyStopping:
    Stops training when validation performance
    stops improving.

    Example:
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

ModelCheckpoint:
    Saves model checkpoints.

    Example:
        keras.callbacks.ModelCheckpoint(
            filepath="best_model.keras",
            monitor="val_loss",
            save_best_only=True
        )

ReduceLROnPlateau:
    Reduces learning rate when performance plateaus.

    Example:
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5
        )

TensorBoard:
    Visualizes training metrics.

    Example:
        keras.callbacks.TensorBoard(
            log_dir="logs"
        )

10. SAVING AND LOADING
------------------------------------------------------------

model.save()
    Saves a complete Keras model.

    Example:
        model.save("model.keras")

keras.models.load_model()
    Loads a saved model.

    Example:
        loaded_model = keras.models.load_model(
            "model.keras"
        )

11. GPU
------------------------------------------------------------

tf.config.list_physical_devices("GPU")
    Lists available GPUs.

    Example:
        print(tf.config.list_physical_devices("GPU"))

============================================================
""")


# ============================================================
# 7. ADVANCED TENSORFLOW
# ============================================================


def tensorflow_advanced_helper():

    print("""
============================================================
ADVANCED TENSORFLOW / KERAS
============================================================

1. AUTOMATIC DIFFERENTIATION
------------------------------------------------------------

tf.GradientTape()
    Records operations for differentiation.

    Example:
        with tf.GradientTape() as tape:
            predictions = model(X_train, training=True)
            loss = loss_fn(y_train, predictions)

        gradients = tape.gradient(
            loss,
            model.trainable_variables
        )

2. DATA PIPELINES
------------------------------------------------------------

tf.data.Dataset.from_tensor_slices()
    Creates a dataset from tensors or arrays.

    Example:
        dataset = tf.data.Dataset.from_tensor_slices(
            (X_train, y_train)
        )

dataset.shuffle()
    Randomizes observations.

    Example:
        dataset = dataset.shuffle(
            buffer_size=1000,
            seed=42
        )

dataset.batch()
    Creates batches.

    Example:
        dataset = dataset.batch(32)

dataset.cache()
    Caches dataset elements.

    Example:
        dataset = dataset.cache()

dataset.prefetch()
    Prefetches batches.

    Example:
        dataset = dataset.prefetch(
            tf.data.AUTOTUNE
        )

Complete pipeline:

        train_dataset = (
            tf.data.Dataset
            .from_tensor_slices((X_train, y_train))
            .shuffle(1000)
            .batch(32)
            .prefetch(tf.data.AUTOTUNE)
        )

3. CALLBACKS
------------------------------------------------------------

keras.callbacks.EarlyStopping()

    Example:
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

keras.callbacks.ModelCheckpoint()

    Example:
        checkpoint = keras.callbacks.ModelCheckpoint(
            "best_model.keras",
            monitor="val_loss",
            save_best_only=True
        )

keras.callbacks.ReduceLROnPlateau()

    Example:
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5
        )

keras.callbacks.TensorBoard()

    Example:
        tensorboard = keras.callbacks.TensorBoard(
            log_dir="logs"
        )

4. MODEL INSPECTION
------------------------------------------------------------

model.summary()
    Displays model architecture.

    Example:
        model.summary()

model.layers
    Lists model layers.

    Example:
        for layer in model.layers:
            print(layer.name, layer.output_shape)

model.trainable_variables
    Returns trainable variables.

    Example:
        for variable in model.trainable_variables:
            print(variable.name, variable.shape)

model.count_params()
    Counts model parameters.

    Example:
        print(model.count_params())

model.get_weights()
    Returns model weights.

    Example:
        weights = model.get_weights()

5. REPRODUCIBILITY
------------------------------------------------------------

keras.utils.set_random_seed(42)
    Sets random seeds.

    Example:
        keras.utils.set_random_seed(42)

tf.config.experimental.enable_op_determinism()
    Requests deterministic TensorFlow operations.

    Example:
        tf.config.experimental.enable_op_determinism()

6. PERFORMANCE
------------------------------------------------------------

@tf.function
    Compiles TensorFlow functions into graph execution.

    Example:
        @tf.function
        def calculate_loss(y_true, y_pred):
            return tf.reduce_mean(
                tf.square(y_true - y_pred)
            )

tf.profiler.experimental.start()
    Starts profiling.

    Example:
        tf.profiler.experimental.start("logs/profile")

tf.profiler.experimental.stop()
    Stops profiling.

    Example:
        tf.profiler.experimental.stop()

7. CUSTOM TRAINING
------------------------------------------------------------

A custom training loop provides control over:

    Forward propagation
    Loss calculation
    Gradient computation
    Optimizer updates
    Training metrics

Example:

        optimizer = keras.optimizers.Adam(0.001)

        for X_batch, y_batch in train_dataset:

            with tf.GradientTape() as tape:

                predictions = model(
                    X_batch,
                    training=True
                )

                loss = loss_fn(y_batch, predictions)

            gradients = tape.gradient(
                loss,
                model.trainable_variables
            )

            optimizer.apply_gradients(
                zip(gradients, model.trainable_variables)
            )

Use custom loops when model.fit() is insufficient.

============================================================
""")


# ============================================================
# 8. DATA PREPROCESSING
# ============================================================


def preprocessing_helper():

    print("""
============================================================
DATA PREPROCESSING & FEATURE ENGINEERING
============================================================

Preprocessing transforms raw data into a representation
suitable for machine learning algorithms.

IMPORT:

    from sklearn.impute import SimpleImputer, KNNImputer
    from sklearn.preprocessing import (
        StandardScaler,
        MinMaxScaler,
        RobustScaler,
        Normalizer,
        PowerTransformer,
        OneHotEncoder,
        OrdinalEncoder,
        LabelEncoder
    )
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline, make_pipeline

1. MISSING VALUES
------------------------------------------------------------

df.isna().sum()
    Counts missing values in each column.

    Example:
        df.isna().sum()

df.dropna()
    Removes rows containing missing values.

    Example:
        df_clean = df.dropna()

df.fillna(0)
    Replaces missing values with zero.

    Example:
        df_filled = df.fillna(0)

SimpleImputer(strategy="mean")
    Replaces missing numerical values with the mean.

    Example:
        imputer = SimpleImputer(strategy="mean")

        X_train_imputed = imputer.fit_transform(X_train)
        X_test_imputed = imputer.transform(X_test)

SimpleImputer(strategy="median")
    Replaces missing values with the median.

    Example:
        imputer = SimpleImputer(strategy="median")

        X_train_imputed = imputer.fit_transform(X_train)
        X_test_imputed = imputer.transform(X_test)

SimpleImputer(strategy="most_frequent")
    Uses the most frequent value.

    Example:
        imputer = SimpleImputer(
            strategy="most_frequent"
        )

        X_train_imputed = imputer.fit_transform(X_train)

KNNImputer(n_neighbors=5)
    Uses neighboring observations to estimate missing values.

    Example:
        imputer = KNNImputer(n_neighbors=5)

        X_train_imputed = imputer.fit_transform(X_train)
        X_test_imputed = imputer.transform(X_test)

2. SCALING
------------------------------------------------------------

StandardScaler:
    z = (x - mean) / standard deviation

    Example:
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

MinMaxScaler:
    Scales values into a specified interval.

    Example:
        scaler = MinMaxScaler(
            feature_range=(0, 1)
        )

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

RobustScaler:
    Uses median and interquartile range.

    Example:
        scaler = RobustScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

Normalizer:
    Normalizes individual samples.

    Example:
        normalizer = Normalizer(norm="l2")

        X_train_normalized = normalizer.fit_transform(
            X_train
        )

PowerTransformer:
    Applies power transformations to reduce skewness.

    Example:
        transformer = PowerTransformer(
            method="yeo-johnson"
        )

        X_train_transformed = transformer.fit_transform(
            X_train
        )

IMPORTANT:
    Scaling is especially useful for:
        SVM
        KNN
        Logistic Regression
        Neural Networks
        PCA

    Tree-based models generally do not require scaling.

3. ENCODING
------------------------------------------------------------

OneHotEncoder:
    Converts categories into binary columns.

    Example:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        X_train_encoded = encoder.fit_transform(
            X_train_cat
        )

        X_test_encoded = encoder.transform(
            X_test_cat
        )

    For older scikit-learn versions, use sparse=False.

OrdinalEncoder:
    Encodes categories as integer values.

    Example:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

        X_train_encoded = encoder.fit_transform(
            X_train_cat
        )

LabelEncoder:
    Encodes target labels.

    Example:
        encoder = LabelEncoder()

        y_train_encoded = encoder.fit_transform(
            y_train
        )

IMPORTANT:
    Do not use arbitrary integer encoding for nominal
    input features when it introduces artificial ordering.

4. FEATURE ENGINEERING
------------------------------------------------------------

PolynomialFeatures(degree=2)
    Generates polynomial combinations.

    Example:
        from sklearn.preprocessing import PolynomialFeatures

        poly = PolynomialFeatures(
            degree=2,
            include_bias=False
        )

        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)

pd.get_dummies(df)
    Performs one-hot encoding.

    Example:
        df_encoded = pd.get_dummies(
            df,
            columns=["protocol"],
            dtype=int
        )

df.select_dtypes(include="number")
    Selects numerical columns.

    Example:
        numeric_df = df.select_dtypes(
            include="number"
        )

df.select_dtypes(include="object")
    Selects object columns.

    Example:
        categorical_df = df.select_dtypes(
            include="object"
        )

5. PIPELINES
------------------------------------------------------------

Pipeline:
    Combines sequential preprocessing and estimation.

    Example:
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

ColumnTransformer:
    Applies different preprocessing to different columns.

    Example:
        numeric_features = ["age", "income"]
        categorical_features = ["city", "protocol"]

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ])

        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline,
             categorical_features)
        ])

        X_train_processed = preprocessor.fit_transform(
            X_train
        )

        X_test_processed = preprocessor.transform(
            X_test
        )

make_pipeline:
    Creates a pipeline without manually naming steps.

    Example:
        pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000)
        )

        pipeline.fit(X_train, y_train)

6. IMPORTANT FITTING RULES
------------------------------------------------------------

fit():
    Learns parameters.

    Example:
        scaler.fit(X_train)

transform():
    Applies learned parameters.

    Example:
        X_test_scaled = scaler.transform(X_test)

fit_transform():
    Learns parameters and transforms data.

    Example:
        X_train_scaled = scaler.fit_transform(X_train)

CORRECT WORKFLOW:

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

Never fit the scaler separately on the test data.

============================================================
""")


# ============================================================
# 9. FEATURE SELECTION & PCA
# ============================================================


def feature_selection_helper():

    print("""
============================================================
FEATURE SELECTION & DIMENSIONALITY REDUCTION
============================================================

IMPORT:

    from sklearn.feature_selection import (
        VarianceThreshold,
        SelectKBest,
        RFE,
        RFECV,
        SelectFromModel,
        f_classif,
        mutual_info_classif,
        f_regression,
        mutual_info_regression
    )

    from sklearn.decomposition import PCA

1. FEATURE SELECTION
------------------------------------------------------------

VarianceThreshold:
    Removes features with low variance.

    Example:
        selector = VarianceThreshold(threshold=0.01)

        X_train_selected = selector.fit_transform(
            X_train
        )

        X_test_selected = selector.transform(
            X_test
        )

SelectKBest:
    Selects the K best features according to a statistical
    scoring function.

    Example for classification:
        selector = SelectKBest(
            score_func=f_classif,
            k=5
        )

        X_train_selected = selector.fit_transform(
            X_train, y_train
        )

        X_test_selected = selector.transform(X_test)

    Example for regression:
        selector = SelectKBest(
            score_func=f_regression,
            k=5
        )

        X_train_selected = selector.fit_transform(
            X_train, y_train
        )

RFE:
    Recursive Feature Elimination.

    Example:
        from sklearn.linear_model import LogisticRegression

        estimator = LogisticRegression(max_iter=1000)

        selector = RFE(
            estimator=estimator,
            n_features_to_select=5
        )

        X_train_selected = selector.fit_transform(
            X_train, y_train
        )

        X_test_selected = selector.transform(X_test)

RFECV:
    Recursive Feature Elimination with cross-validation.

    Example:
        selector = RFECV(
            estimator=LogisticRegression(max_iter=1000),
            step=1,
            cv=5,
            scoring="accuracy"
        )

        selector.fit(X_train, y_train)

        print(selector.n_features_)
        print(selector.support_)

SelectFromModel:
    Selects features using model importance or coefficients.

    Example:
        from sklearn.ensemble import RandomForestClassifier

        estimator = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        selector = SelectFromModel(estimator)

        X_train_selected = selector.fit_transform(
            X_train, y_train
        )

        X_test_selected = selector.transform(X_test)

2. FEATURE SCORING
------------------------------------------------------------

f_classif:
    ANOVA F-statistic for classification.

    Example:
        selector = SelectKBest(
            f_classif,
            k=5
        )

        selector.fit(X_train, y_train)

mutual_info_classif:
    Estimates mutual information for classification.

    Example:
        scores = mutual_info_classif(
            X_train,
            y_train,
            random_state=42
        )

f_regression:
    F-statistic for regression.

    Example:
        scores = f_regression(
            X_train,
            y_train
        )

mutual_info_regression:
    Estimates mutual information for regression.

    Example:
        scores = mutual_info_regression(
            X_train,
            y_train,
            random_state=42
        )

IMPORTANT:
    Select the scoring function according to the task.
    Classification and regression are not interchangeable.

3. PCA
------------------------------------------------------------

Principal Component Analysis reduces dimensionality
by projecting data onto orthogonal components.

PCA(n_components=2)

    Example:
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        pca = PCA(n_components=2)

        X_train_pca = pca.fit_transform(
            X_train_scaled
        )

        X_test_pca = pca.transform(
            X_test_scaled
        )

explained_variance_ratio_:
    Percentage of variance explained by each component.

    Example:
        print(pca.explained_variance_ratio_)

components_:
    Principal component directions.

    Example:
        print(pca.components_)

n_components_:
    Number of retained components.

    Example:
        print(pca.n_components_)

Selecting components by explained variance:

        pca = PCA(n_components=0.95)

        X_train_pca = pca.fit_transform(
            X_train_scaled
        )

        print(pca.n_components_)

IMPORTANT:
    PCA is sensitive to feature scales.
    Standardize features first when their scales differ.

4. OTHER DIMENSIONALITY REDUCTION
------------------------------------------------------------

TruncatedSVD:
    Dimensionality reduction without requiring centered data.

    Example:
        from sklearn.decomposition import TruncatedSVD

        svd = TruncatedSVD(n_components=2)

        X_reduced = svd.fit_transform(X_train)

NMF:
    Non-negative Matrix Factorization.

    Example:
        from sklearn.decomposition import NMF

        nmf = NMF(
            n_components=2,
            random_state=42
        )

        X_reduced = nmf.fit_transform(X_train)

    IMPORTANT:
        NMF requires non-negative input values.

TSNE:
    Nonlinear embedding primarily useful for visualization.

    Example:
        from sklearn.manifold import TSNE

        embedding = TSNE(
            n_components=2,
            random_state=42,
            perplexity=30
        ).fit_transform(X_scaled)

UMAP:
    Nonlinear dimensionality reduction.

    Example:
        import umap

        reducer = umap.UMAP(
            n_components=2,
            random_state=42
        )

        embedding = reducer.fit_transform(X_scaled)

5. FEATURE IMPORTANCE
------------------------------------------------------------

model.feature_importances_
    Tree-based feature importance.

    Example:
        importance = model.feature_importances_

model.coef_
    Linear model coefficients.

    Example:
        coefficients = model.coef_

permutation_importance()
    Measures the effect of randomly permuting features.

    Example:
        from sklearn.inspection import permutation_importance

        result = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=42,
            scoring="accuracy"
        )

        print(result.importances_mean)
        print(result.importances_std)

============================================================
""")


# ============================================================
# 10. IMBALANCED CLASSIFICATION
# ============================================================


def imbalance_helper():

    print("""
============================================================
IMBALANCED CLASSIFICATION
============================================================

An imbalanced dataset contains significantly different
numbers of observations in its classes.

Example:

    Normal:  9500
    Anomaly:  500

Accuracy alone may be misleading.

1. CLASS DISTRIBUTION
------------------------------------------------------------

y.value_counts()
    Counts observations in each class.

    Example:
        print(pd.Series(y_train).value_counts())

y.value_counts(normalize=True)
    Returns class proportions.

    Example:
        print(
            pd.Series(y_train).value_counts(
                normalize=True
            )
        )

2. CLASS WEIGHTS
------------------------------------------------------------

LogisticRegression(class_weight="balanced")

    Example:
        model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        )

SVC(class_weight="balanced")

    Example:
        model = SVC(
            class_weight="balanced",
            probability=True
        )

RandomForestClassifier(class_weight="balanced")

    Example:
        model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        )

compute_class_weight()

    Example:
        from sklearn.utils.class_weight import compute_class_weight

        classes = np.unique(y_train)

        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train
        )

        class_weights = dict(zip(classes, weights))

Class weights increase the importance of minority classes
during training.

3. RESAMPLING
------------------------------------------------------------

RandomOverSampler:
    Duplicates minority-class observations.

    Example:
        from imblearn.over_sampling import RandomOverSampler

        sampler = RandomOverSampler(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
            X_train, y_train
        )

RandomUnderSampler:
    Removes majority-class observations.

    Example:
        from imblearn.under_sampling import RandomUnderSampler

        sampler = RandomUnderSampler(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
            X_train, y_train
        )

SMOTE:
    Creates synthetic minority observations.

    Example:
        from imblearn.over_sampling import SMOTE

        sampler = SMOTE(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
            X_train, y_train
        )

ADASYN:
    Generates synthetic observations based on
    local learning difficulty.

    Example:
        from imblearn.over_sampling import ADASYN

        sampler = ADASYN(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
            X_train, y_train
        )

SMOTETomek:
    Combines oversampling with Tomek link cleaning.

    Example:
        from imblearn.combine import SMOTETomek

        sampler = SMOTETomek(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
            X_train, y_train
        )

IMPORTANT:
    Resampling must occur only inside the training folds.
    Use an imbalanced-learn pipeline to avoid leakage.

    Example:
        from imblearn.pipeline import Pipeline
        from imblearn.over_sampling import SMOTE
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000))
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

4. ALTERNATIVE METRICS
------------------------------------------------------------

Balanced Accuracy:

    Example:
        from sklearn.metrics import balanced_accuracy_score

        balanced_accuracy_score(y_test, y_pred)

MCC:

    Example:
        from sklearn.metrics import matthews_corrcoef

        matthews_corrcoef(y_test, y_pred)

Cohen's Kappa:

    Example:
        from sklearn.metrics import cohen_kappa_score

        cohen_kappa_score(y_test, y_pred)

Average Precision:

    Example:
        from sklearn.metrics import average_precision_score

        probabilities = model.predict_proba(X_test)[:, 1]

        average_precision_score(
            y_test,
            probabilities
        )

5. ANOMALY DETECTION
------------------------------------------------------------

IsolationForest:
    Isolates unusual observations.

    Example:
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(
            contamination=0.05,
            random_state=42
        )

        model.fit(X_train)

        anomaly_predictions = model.predict(X_test)

        # -1 = anomaly
        #  1 = normal

LocalOutlierFactor:
    Detects observations with unusual local density.

    Example:
        from sklearn.neighbors import LocalOutlierFactor

        model = LocalOutlierFactor(
            n_neighbors=20,
            contamination=0.05,
            novelty=True
        )

        model.fit(X_train)

        predictions = model.predict(X_test)

OneClassSVM:
    Learns a boundary around normal observations.

    Example:
        from sklearn.svm import OneClassSVM

        model = OneClassSVM(
            kernel="rbf",
            nu=0.05,
            gamma="scale"
        )

        model.fit(X_train)

        predictions = model.predict(X_test)

IMPORTANT:
    Anomaly detection and ordinary imbalanced classification
    are related but different learning problems.

============================================================
""")


# ============================================================
# 11. MODEL EXPLAINABILITY
# ============================================================


def explainability_helper():

    print("""
============================================================
MODEL INTERPRETATION AND EXPLAINABILITY
============================================================

Explainability helps understand why a model produces
a particular prediction.

1. BUILT-IN IMPORTANCE
------------------------------------------------------------

model.feature_importances_
    Tree-based importance.

    Example:
        importance = model.feature_importances_

        feature_importance = pd.Series(
            importance,
            index=X_train.columns
        ).sort_values(ascending=False)

        print(feature_importance)

model.coef_
    Linear model coefficients.

    Example:
        coefficients = model.coef_

        print(coefficients)

2. PERMUTATION IMPORTANCE
------------------------------------------------------------

from sklearn.inspection import permutation_importance

permutation_importance()
    Measures the effect of randomly permuting features.

    Example:
        result = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=42,
            scoring="accuracy"
        )

        importance = result.importances_mean
        uncertainty = result.importances_std

        print(importance)
        print(uncertainty)

Interpretation:
    A large decrease in model performance after permutation
    indicates that the feature is important to the model.

3. PARTIAL DEPENDENCE
------------------------------------------------------------

PartialDependenceDisplay.from_estimator()
    Shows the average relationship between selected features
    and model predictions.

    Example:
        from sklearn.inspection import PartialDependenceDisplay

        PartialDependenceDisplay.from_estimator(
            model,
            X_test,
            features=[0, 1]
        )

        plt.tight_layout()
        plt.show()

4. SHAP
------------------------------------------------------------

SHAP explains predictions using Shapley values.

    Example:
        import shap

        explainer = shap.Explainer(
            model,
            X_train
        )

        shap_values = explainer(X_test)

        shap.plots.beeswarm(shap_values)

        shap.plots.waterfall(
            shap_values[0]
        )

5. LIME
------------------------------------------------------------

LIME explains individual predictions using
locally approximated models.

    Example:
        from lime.lime_tabular import LimeTabularExplainer

        explainer = LimeTabularExplainer(
            training_data=np.asarray(X_train),
            feature_names=list(X_train.columns),
            class_names=["Normal", "Anomaly"],
            mode="classification"
        )

        explanation = explainer.explain_instance(
            data_row=np.asarray(X_test.iloc[0]),
            predict_fn=model.predict_proba
        )

        explanation.show_in_notebook()

6. IMPORTANT DISTINCTIONS
------------------------------------------------------------

Global explanation:
    Explains general model behavior.

Local explanation:
    Explains one prediction.

Feature importance:
    Measures model dependence on features.

Causality:
    Explains causal relationships.

IMPORTANT:
    Feature importance does not establish causation.
    Explanations describe model behavior, not necessarily
    biological or physical causal mechanisms.

============================================================
""")


# ============================================================
# 12. HYPERPARAMETER OPTIMIZATION
# ============================================================


def hyperparameter_helper():

    print("""
============================================================
HYPERPARAMETER OPTIMIZATION
============================================================

Hyperparameters control model configuration and training.

Examples:
    Learning rate
    Number of estimators
    Maximum tree depth
    Regularization strength
    Number of neighbors

IMPORT:

    from sklearn.model_selection import (
        GridSearchCV,
        RandomizedSearchCV,
        KFold,
        StratifiedKFold,
        RepeatedKFold,
        RepeatedStratifiedKFold,
        TimeSeriesSplit
    )

1. GRID SEARCH
------------------------------------------------------------

GridSearchCV:
    Evaluates every specified combination.

Example:

    param_grid = {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"]
    }

    search = GridSearchCV(
        estimator=SVC(),
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    print(search.best_params_)
    print(search.best_score_)
    print(search.best_estimator_)

2. RANDOM SEARCH
------------------------------------------------------------

RandomizedSearchCV:
    Samples combinations from specified distributions.

    Example:
        from scipy.stats import loguniform

        param_distributions = {
            "C": loguniform(0.001, 100),
            "gamma": loguniform(0.0001, 1),
            "kernel": ["rbf", "linear"]
        }

        search = RandomizedSearchCV(
            estimator=SVC(),
            param_distributions=param_distributions,
            n_iter=30,
            cv=5,
            scoring="accuracy",
            random_state=42,
            n_jobs=-1
        )

        search.fit(X_train, y_train)

Useful when the search space is large.

3. SUCCESSIVE HALVING
------------------------------------------------------------

HalvingGridSearchCV:
    Starts with many candidates and progressively
    allocates more resources to promising candidates.

    Example:
        from sklearn.experimental import enable_halving_search_cv
        from sklearn.model_selection import HalvingGridSearchCV

        search = HalvingGridSearchCV(
            estimator=RandomForestClassifier(),
            param_grid={
                "max_depth": [3, 5, 10, None],
                "n_estimators": [50, 100, 200]
            },
            cv=5,
            scoring="accuracy"
        )

        search.fit(X_train, y_train)

HalvingRandomSearchCV:
    Randomized equivalent.

    Example:
        from sklearn.model_selection import HalvingRandomSearchCV

        search = HalvingRandomSearchCV(
            estimator=RandomForestClassifier(),
            param_distributions={
                "max_depth": [3, 5, 10, None],
                "n_estimators": [50, 100, 200]
            },
            factor=3,
            cv=5,
            random_state=42
        )

        search.fit(X_train, y_train)

4. CROSS-VALIDATION
------------------------------------------------------------

KFold:
    Standard regression or general-purpose folds.

    Example:
        cv = KFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

StratifiedKFold:
    Preserves class proportions.

    Example:
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

RepeatedKFold:
    Repeats K-fold validation.

    Example:
        cv = RepeatedKFold(
            n_splits=5,
            n_repeats=3,
            random_state=42
        )

RepeatedStratifiedKFold:
    Repeats stratified validation.

    Example:
        cv = RepeatedStratifiedKFold(
            n_splits=5,
            n_repeats=3,
            random_state=42
        )

TimeSeriesSplit:
    Respects chronological order.

    Example:
        cv = TimeSeriesSplit(n_splits=5)

5. SEARCH RESULTS
------------------------------------------------------------

grid.best_estimator_
    Best fitted estimator.

    Example:
        best_model = search.best_estimator_

grid.best_params_
    Best hyperparameters.

    Example:
        print(search.best_params_)

grid.best_score_
    Best cross-validation score.

    Example:
        print(search.best_score_)

grid.cv_results_
    Detailed search results.

    Example:
        results = pd.DataFrame(search.cv_results_)
        print(results.sort_values("rank_test_score"))

6. IMPORTANT PRACTICES
------------------------------------------------------------

Use pipelines to prevent preprocessing leakage.

Choose a metric appropriate for the problem.

Keep the test set separate from hyperparameter tuning.

Use nested cross-validation when an unbiased estimate
of the complete model-selection procedure is needed.

============================================================
""")


# ============================================================
# 13. STATISTICS & VISUALIZATION
# ============================================================


def statistics_visualization_helper():

    print("""
============================================================
STATISTICS & VISUALIZATION
============================================================

IMPORT:

    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

1. SEABORN
------------------------------------------------------------

sns.histplot()
    Distribution histogram.

    Example:
        sns.histplot(
            data=df,
            x="age",
            bins=20,
            kde=True
        )

sns.kdeplot()
    Kernel density estimation.

    Example:
        sns.kdeplot(
            data=df,
            x="age"
        )

sns.boxplot()
    Distribution and outliers.

    Example:
        sns.boxplot(
            data=df,
            x="group",
            y="measurement"
        )

sns.violinplot()
    Distribution density.

    Example:
        sns.violinplot(
            data=df,
            x="group",
            y="measurement"
        )

sns.scatterplot()
    Relationship between two variables.

    Example:
        sns.scatterplot(
            data=df,
            x="time",
            y="blast",
            hue="patient"
        )

sns.pairplot()
    Pairwise feature relationships.

    Example:
        sns.pairplot(
            df[["age", "blast", "neutrophils"]]
        )

sns.heatmap()
    Matrix visualization.

    Example:
        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm"
        )

sns.countplot()
    Categorical frequency.

    Example:
        sns.countplot(
            data=df,
            x="diagnosis"
        )

sns.regplot()
    Scatter plot with regression fit.

    Example:
        sns.regplot(
            data=df,
            x="time",
            y="measurement"
        )

2. MATPLOTLIB
------------------------------------------------------------

plt.figure()
    Creates a figure.

    Example:
        plt.figure(figsize=(8, 5))

plt.subplots()
    Creates figure and axes.

    Example:
        fig, ax = plt.subplots(figsize=(8, 5))

ax.plot()
    Line plot.

    Example:
        ax.plot(time, measurements, label="Observed")

ax.scatter()
    Scatter plot.

    Example:
        ax.scatter(time, measurements)

ax.hist()
    Histogram.

    Example:
        ax.hist(measurements, bins=20)

ax.bar()
    Bar chart.

    Example:
        ax.bar(["A", "B", "C"], [10, 20, 15])

ax.set_xlabel()
    Sets x-axis label.

    Example:
        ax.set_xlabel("Time")

ax.set_ylabel()
    Sets y-axis label.

    Example:
        ax.set_ylabel("Measurement")

ax.set_title()
    Sets chart title.

    Example:
        ax.set_title("Measurement over time")

ax.legend()
    Displays legend.

    Example:
        ax.legend()

plt.tight_layout()
    Adjusts spacing.

    Example:
        plt.tight_layout()

plt.show()
    Displays plot.

    Example:
        plt.show()

3. STATISTICAL TESTS
------------------------------------------------------------

ttest_ind:
    Independent-samples t-test.

    Example:
        result = stats.ttest_ind(
            group_a,
            group_b,
            equal_var=False
        )

        print(result.statistic, result.pvalue)

ttest_rel:
    Paired-samples t-test.

    Example:
        result = stats.ttest_rel(
            before,
            after
        )

        print(result.pvalue)

mannwhitneyu:
    Independent nonparametric comparison.

    Example:
        result = stats.mannwhitneyu(
            group_a,
            group_b,
            alternative="two-sided"
        )

wilcoxon:
    Paired nonparametric comparison.

    Example:
        result = stats.wilcoxon(
            before,
            after
        )

chi2_contingency:
    Chi-square test of independence.

    Example:
        contingency_table = pd.crosstab(
            df["group"],
            df["outcome"]
        )

        result = stats.chi2_contingency(
            contingency_table
        )

pearsonr:
    Linear correlation.

    Example:
        correlation, p_value = stats.pearsonr(
            df["time"],
            df["measurement"]
        )

spearmanr:
    Rank-based correlation.

    Example:
        correlation, p_value = stats.spearmanr(
            df["time"],
            df["measurement"]
        )

shapiro:
    Shapiro-Wilk normality test.

    Example:
        statistic, p_value = stats.shapiro(
            measurements
        )

4. PROBABILITY DISTRIBUTIONS
------------------------------------------------------------

stats.norm()
    Normal distribution.

    Example:
        distribution = stats.norm(
            loc=0,
            scale=1
        )

        samples = distribution.rvs(size=100)
        probability = distribution.pdf(0)

stats.binom()
    Binomial distribution.

    Example:
        distribution = stats.binom(
            n=10,
            p=0.5
        )

        probability = distribution.pmf(5)

stats.poisson()
    Poisson distribution.

    Example:
        distribution = stats.poisson(mu=3)

        probability = distribution.pmf(2)

stats.uniform()
    Uniform distribution.

    Example:
        distribution = stats.uniform(
            loc=0,
            scale=10
        )

        samples = distribution.rvs(size=100)

5. INTERPRETATION
------------------------------------------------------------

p-value:
    Measures compatibility of observed data with a
    specified null hypothesis.

Confidence interval:
    Gives an interval procedure for estimating a parameter.

    Example:
        stats.t.interval(
            confidence=0.95,
            df=len(measurements) - 1,
            loc=np.mean(measurements),
            scale=stats.sem(measurements)
        )

Correlation:
    Measures association, not necessarily causation.

============================================================
""")


# ============================================================
# 14. ADVANCED CLASSIFICATION
# ============================================================


def classification_advanced_helper():

    print("""
============================================================
ADVANCED CLASSIFICATION EVALUATION
============================================================

IMPORT:

    from sklearn.metrics import (
        roc_curve,
        precision_recall_curve,
        roc_auc_score,
        average_precision_score,
        brier_score_loss
    )

1. PREDICTED PROBABILITIES
------------------------------------------------------------

model.predict(X)
    Predicts class labels.

    Example:
        y_pred = model.predict(X_test)

model.predict_proba(X)
    Returns class probabilities.

    Example:
        probabilities = model.predict_proba(X_test)

        # Probability of positive class:
        positive_probability = probabilities[:, 1]

model.decision_function(X)
    Returns decision scores when supported.

    Example:
        scores = model.decision_function(X_test)

2. CLASSIFICATION THRESHOLD
------------------------------------------------------------

The default binary classification threshold is often 0.5
when using predict_proba.

Changing the threshold changes the trade-off between
precision and recall.

Example:

    probabilities = model.predict_proba(X_test)[:, 1]

    threshold = 0.30

    y_pred_custom = (
        probabilities >= threshold
    ).astype(int)

3. ROC CURVE
------------------------------------------------------------

roc_curve(y_true, y_score)

ROC plots:
    True Positive Rate
    against
    False Positive Rate

Example:

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.show()

ROC-AUC:

    auc = roc_auc_score(
        y_test,
        probabilities
    )

4. PRECISION-RECALL CURVE
------------------------------------------------------------

precision_recall_curve(y_true, y_score)

Particularly useful for imbalanced classification.

Example:

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        probabilities
    )

    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.show()

Average precision:

    ap = average_precision_score(
        y_test,
        probabilities
    )

5. PROBABILITY CALIBRATION
------------------------------------------------------------

CalibratedClassifierCV:
    Calibrates predicted probabilities.

    Example:
        from sklearn.calibration import CalibratedClassifierCV

        calibrated_model = CalibratedClassifierCV(
            estimator=SVC(),
            method="sigmoid",
            cv=5
        )

        calibrated_model.fit(X_train, y_train)

        calibrated_probabilities = (
            calibrated_model.predict_proba(X_test)[:, 1]
        )

CalibrationDisplay:
    Visualizes calibration.

    Example:
        from sklearn.calibration import CalibrationDisplay

        CalibrationDisplay.from_estimator(
            calibrated_model,
            X_test,
            y_test
        )

brier_score_loss:
    Measures probability prediction error.

    Example:
        score = brier_score_loss(
            y_test,
            calibrated_probabilities
        )

6. THRESHOLD OPTIMIZATION
------------------------------------------------------------

TunedThresholdClassifierCV:
    Tunes classification thresholds using cross-validation.

    Example:
        from sklearn.model_selection import TunedThresholdClassifierCV
        from sklearn.linear_model import LogisticRegression

        threshold_model = TunedThresholdClassifierCV(
            estimator=LogisticRegression(max_iter=1000),
            scoring="f1",
            cv=5
        )

        threshold_model.fit(X_train, y_train)

        predictions = threshold_model.predict(X_test)

IMPORTANT:
    Availability depends on scikit-learn version.
    Optimize thresholds on validation data or within
    cross-validation, not on the final test set.

7. MULTICLASS CLASSIFICATION
------------------------------------------------------------

One-vs-Rest:
    One classifier per class against all other classes.

    Example:
        from sklearn.multiclass import OneVsRestClassifier

        model = OneVsRestClassifier(
            LogisticRegression(max_iter=1000)
        )

        model.fit(X_train, y_train)

One-vs-One:
    Classifiers for pairs of classes.

    Example:
        from sklearn.multiclass import OneVsOneClassifier

        model = OneVsOneClassifier(
            LogisticRegression(max_iter=1000)
        )

        model.fit(X_train, y_train)

Macro average:
    Equal importance to every class.

    Example:
        f1_score(
            y_test,
            y_pred,
            average="macro"
        )

Weighted average:
    Accounts for class support.

    Example:
        f1_score(
            y_test,
            y_pred,
            average="weighted"
        )

Micro average:
    Aggregates contributions across classes.

    Example:
        f1_score(
            y_test,
            y_pred,
            average="micro"
        )

============================================================
""")


# ============================================================
# 15. ADVANCED PYTHON & DEBUGGING
# ============================================================


def python_advanced_helper():

    print("""
============================================================
ADVANCED PYTHON & DEBUGGING
============================================================

1. DEBUGGING
------------------------------------------------------------

print(variable)
    Displays a value.

    Example:
        print(X_train.shape)

type(variable)
    Checks its type.

    Example:
        print(type(X_train))

assert condition
    Checks an assumption.

    Example:
        assert len(X_train) == len(y_train)
        assert not np.isnan(X_train).any()

breakpoint()
    Starts the Python debugger.

    Example:
        breakpoint()
        predictions = model.predict(X_test)

help(object)
    Displays documentation.

    Example:
        help(pd.DataFrame)
        help(model.fit)

2. PERFORMANCE
------------------------------------------------------------

%timeit function()
    Repeated timing in Jupyter.

    Example:
        %timeit np.mean(X_train)

%time function()
    Timing in Jupyter.

    Example:
        %time model.fit(X_train, y_train)

timeit()
    Measures execution time.

    Example:
        import timeit

        execution_time = timeit.timeit(
            "np.mean(data)",
            globals={
                "np": np,
                "data": np.random.rand(1000)
            },
            number=100
        )

cProfile:
    Profiles function execution.

    Example:
        import cProfile

        cProfile.run(
            "model.fit(X_train, y_train)"
        )

3. REPRODUCIBILITY
------------------------------------------------------------

random.seed(42)
    Sets Python random seed.

    Example:
        import random
        random.seed(42)

np.random.seed(42)
    Sets NumPy random seed.

    Example:
        np.random.seed(42)

For PyTorch:

        torch.manual_seed(42)

For TensorFlow:

        keras.utils.set_random_seed(42)

4. FILE MANAGEMENT
------------------------------------------------------------

os.getcwd()
    Current working directory.

    Example:
        import os
        print(os.getcwd())

os.listdir()
    Lists directory contents.

    Example:
        os.listdir(".")

os.path.exists("file.csv")
    Checks file existence.

    Example:
        os.path.exists("data.csv")

pd.read_csv()
    Reads CSV data.

    Example:
        df = pd.read_csv("data.csv")

df.to_csv()
    Saves CSV data.

    Example:
        df.to_csv(
            "processed_data.csv",
            index=False
        )

5. USEFUL PYTHON FUNCTIONS
------------------------------------------------------------

enumerate()
    Iterates with index and value.

    Example:
        for index, value in enumerate(
            ["A", "B", "C"]
        ):
            print(index, value)

zip()
    Iterates over multiple iterables.

    Example:
        names = ["A", "B", "C"]
        scores = [10, 20, 30]

        for name, score in zip(names, scores):
            print(name, score)

map()
    Applies a function to iterable elements.

    Example:
        values = list(map(
            lambda x: x * 2,
            [1, 2, 3]
        ))

filter()
    Filters iterable elements.

    Example:
        even = list(filter(
            lambda x: x % 2 == 0,
            [1, 2, 3, 4]
        ))

sorted()
    Sorts values.

    Example:
        sorted_values = sorted(
            [3, 1, 2],
            reverse=True
        )

lambda
    Creates anonymous functions.

    Example:
        square = lambda x: x ** 2
        square(5)

any()
    True if any element is true.

    Example:
        any([False, True, False])

all()
    True if all elements are true.

    Example:
        all([True, True, True])

isinstance()
    Checks type membership.

    Example:
        isinstance(X_train, np.ndarray)

getattr()
    Retrieves an attribute.

    Example:
        getattr(model, "coef_", None)

vars()
    Returns an object's __dict__ when available.

    Example:
        vars(model)

6. DATA STRUCTURES
------------------------------------------------------------

list:
    Ordered and mutable.

    Example:
        values = [1, 2, 3]
        values.append(4)

tuple:
    Ordered and immutable.

    Example:
        dimensions = (100, 5)

set:
    Unique elements.

    Example:
        classes = set([0, 1, 1, 0])

dict:
    Key-value mapping.

    Example:
        parameters = {
            "learning_rate": 0.001,
            "epochs": 100
        }

7. EXCEPTIONS
------------------------------------------------------------

try:
    # Code
except Exception as error:
    print(error)
else:
    # Runs when no exception occurs
finally:
    # Runs regardless of exceptions

Example:

    try:
        df = pd.read_csv("data.csv")

    except FileNotFoundError as error:
        print("File not found:", error)

    except Exception as error:
        print("Unexpected error:", error)

    else:
        print("Data loaded successfully.")

    finally:
        print("Loading operation completed.")

8. OBJECT-ORIENTED PROGRAMMING
------------------------------------------------------------

class:
    Defines a class.

    Example:
        class Patient:
            pass

__init__:
    Initializes an instance.

    Example:
        class Patient:

            def __init__(self, patient_id, age):
                self.patient_id = patient_id
                self.age = age

self:
    References the current instance.

    Example:
        patient = Patient("P001", 45)
        print(patient.age)

Inheritance:
    Reuses and extends existing classes.

    Example:
        class ResearchPatient(Patient):
            pass

Encapsulation:
    Organizes access to object data and behavior.

============================================================
""")


# ============================================================
# 16. REGRESSION WORKFLOW
# ============================================================


def regression_workflow_helper():

    print("""
============================================================
COMPLETE REGRESSION WORKFLOW
============================================================

A typical regression project follows these stages:

1. Load dataset.
2. Inspect columns and data types.
3. Identify target variable.
4. Check missing values.
5. Check duplicate rows.
6. Separate features and target.
7. Split training and testing data.
8. Build preprocessing pipeline.
9. Train regression model.
10. Evaluate using regression metrics.
11. Tune hyperparameters.
12. Compare models.
13. Inspect residuals.
14. Save the final pipeline.

IMPORTANT:
    For time-series or longitudinal data, use a
    chronological or group-aware split where appropriate.

EXAMPLE:

1. LOAD DATA
------------------------------------------------------------

    df = pd.read_csv("regression_data.csv")

2. INSPECT DATA
------------------------------------------------------------

    print(df.head())
    print(df.info())
    print(df.describe())

3. CHECK MISSING VALUES AND DUPLICATES
------------------------------------------------------------

    print(df.isna().sum())
    print("Duplicates:", df.duplicated().sum())

    df = df.drop_duplicates()

4. SEPARATE FEATURES AND TARGET
------------------------------------------------------------

    X = df.drop(columns=["target"])
    y = df["target"]

5. SPLIT DATA
------------------------------------------------------------

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

6. BUILD PIPELINE
------------------------------------------------------------

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=1.0)
    )

7. TRAIN MODEL
------------------------------------------------------------

    model.fit(X_train, y_train)

8. PREDICT
------------------------------------------------------------

    predictions = model.predict(X_test)

9. EVALUATE
------------------------------------------------------------

    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

10. RESIDUAL ANALYSIS
------------------------------------------------------------

    residuals = y_test - predictions

    plt.scatter(predictions, residuals)
    plt.axhline(0)
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    plt.show()

11. SAVE MODEL
------------------------------------------------------------

    import joblib

    joblib.dump(model, "regression_pipeline.pkl")

    loaded_model = joblib.load(
        "regression_pipeline.pkl"
    )

============================================================
""")


# ============================================================
# 17. CLASSIFICATION WORKFLOW
# ============================================================


def classification_workflow_helper():

    print("""
============================================================
COMPLETE CLASSIFICATION WORKFLOW
============================================================

1. Load and inspect dataset.
2. Identify target variable.
3. Inspect class distribution.
4. Handle missing values.
5. Identify numerical and categorical features.
6. Split data using stratification when appropriate.
7. Build preprocessing pipeline.
8. Train classifier.
9. Evaluate classification metrics.
10. Inspect confusion matrix.
11. Analyze probability predictions.
12. Tune hyperparameters.
13. Select decision threshold if necessary.
14. Save model and preprocessing pipeline.

IMPORTANT:
    Do not use the test set for model selection.

EXAMPLE:

1. LOAD DATA
------------------------------------------------------------

    df = pd.read_csv("classification_data.csv")

2. INSPECT DATA
------------------------------------------------------------

    print(df.head())
    print(df.info())
    print(df["target"].value_counts())

3. CHECK DATA QUALITY
------------------------------------------------------------

    print(df.isna().sum())
    print("Duplicates:", df.duplicated().sum())

    df = df.drop_duplicates()

4. SEPARATE FEATURES AND TARGET
------------------------------------------------------------

    X = df.drop(columns=["target"])
    y = df["target"]

5. SPLIT WITH STRATIFICATION
------------------------------------------------------------

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

6. BUILD MODEL
------------------------------------------------------------

    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

7. TRAIN
------------------------------------------------------------

    model.fit(X_train, y_train)

8. PREDICT
------------------------------------------------------------

    predictions = model.predict(X_test)

9. EVALUATE
------------------------------------------------------------

    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
        roc_auc_score
    )

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print(confusion_matrix(y_test, predictions))

10. PROBABILITY PREDICTIONS
------------------------------------------------------------

    probabilities = model.predict_proba(X_test)

    positive_probability = probabilities[:, 1]

    print(roc_auc_score(
        y_test,
        positive_probability
    ))

11. SAVE MODEL
------------------------------------------------------------

    import joblib

    joblib.dump(model, "classification_pipeline.pkl")

    loaded_model = joblib.load(
        "classification_pipeline.pkl"
    )

============================================================
""")


# ============================================================
# 18. TIME SERIES & LONGITUDINAL DATA
# ============================================================


def time_series_helper():

    print("""
============================================================
TIME SERIES & LONGITUDINAL MACHINE LEARNING
============================================================

This section is important for temporal, biological,
medical and mechanistic-model datasets.

1. TIME REPRESENTATION
------------------------------------------------------------

Time may be represented as:

    Seconds
    Minutes
    Hours
    Days
    Normalized time
    Irregular observation timestamps

Example:

    time = np.array([
        0,
        0.1,
        0.7,
        2,
        2.01,
        5
    ])

IMPORTANT:
    Time is a continuous numerical variable.
    Do not automatically treat it as a categorical variable.

2. TIME-DEPENDENT FEATURES
------------------------------------------------------------

Possible features:

    t
    t^2
    t^3
    log(1+t)
    sin(t)
    cos(t)

Examples:

    time_squared = time ** 2

    time_cubed = time ** 3

    log_time = np.log1p(time)

    sin_time = np.sin(time)

    cos_time = np.cos(time)

Create a feature matrix:

    X_time = np.column_stack([
        time,
        time ** 2,
        np.log1p(time)
    ])

3. TEMPORAL SPLITTING
------------------------------------------------------------

TimeSeriesSplit:
    Splits observations while preserving temporal order.

    Example:
        from sklearn.model_selection import TimeSeriesSplit

        cv = TimeSeriesSplit(n_splits=5)

        for train_idx, test_idx in cv.split(X):

            X_train = X[train_idx]
            X_test = X[test_idx]

            y_train = y[train_idx]
            y_test = y[test_idx]

Chronological train/test split:

    split_index = int(len(X) * 0.8)

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

Do not randomly shuffle sequential observations when
that would allow future information to enter training.

4. IRREGULAR TIME INTERVALS
------------------------------------------------------------

For observations at irregular intervals, preserve
the actual timestamps.

Example:

    time = np.array([0, 0.1, 0.7, 2, 2.01, 5])

    time_difference = np.diff(time)

    print(time_difference)

Do not assume equally spaced measurements.

5. SCALING
------------------------------------------------------------

StandardScaler:
    Useful for numerical optimization and neural networks.

    Example:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()

        time_train_scaled = scaler.fit_transform(
            time_train.reshape(-1, 1)
        )

        time_test_scaled = scaler.transform(
            time_test.reshape(-1, 1)
        )

MinMaxScaler:
    Useful when a bounded input representation is needed.

    Example:
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()

        time_train_scaled = scaler.fit_transform(
            time_train.reshape(-1, 1)
        )

        time_test_scaled = scaler.transform(
            time_test.reshape(-1, 1)
        )

Important:
    Scaling time does not change the underlying order,
    but changes its numerical representation.

    Always fit scaling parameters on training data only.

6. BIOLOGICAL MEASUREMENTS
------------------------------------------------------------

For multiple outputs, for example:

    Blast percentage
    Neutrophil measurements
    Other blood or marrow measurements

Use multi-output regression when appropriate.

Example:

    # X contains time.
    X = df[["time"]]

    # y contains multiple output measurements.
    y = df[["blast", "neutrophils"]]

    from sklearn.model_selection import train_test_split
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.ensemble import RandomForestRegressor

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

Evaluate each output separately:

    from sklearn.metrics import mean_absolute_error

    mae_per_output = mean_absolute_error(
        y_test,
        predictions,
        multioutput="raw_values"
    )

    print("MAE per output:", mae_per_output)

Do not assume all outputs have the same scale.

7. MULTIPLE PATIENTS OR SUBJECTS
------------------------------------------------------------

GroupKFold:
    Keeps observations from the same group together.

    Example:
        from sklearn.model_selection import GroupKFold

        groups = df["patient_id"]

        cv = GroupKFold(n_splits=5)

        for train_idx, test_idx in cv.split(
            X, y, groups=groups
        ):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

GroupShuffleSplit:
    Splits groups rather than individual observations.

    Example:
        from sklearn.model_selection import GroupShuffleSplit

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=42
        )

        train_idx, test_idx = next(
            splitter.split(X, y, groups=groups)
        )

8. IMPORTANT
------------------------------------------------------------

A mechanistic model and a purely predictive ML model
are not necessarily equivalent.

Consider domain constraints, biological plausibility,
measurement uncertainty and extrapolation behavior.

============================================================
""")


# ============================================================
# 19. ML EXPERIMENT TRACKING WITH MLFLOW
# ============================================================


def mlflow_helper():

    print("""
============================================================
MLFLOW REFERENCE
============================================================

MLflow helps manage machine learning experiments.

IMPORT:

    import mlflow

1. TRACKING
------------------------------------------------------------

mlflow.set_experiment()
    Selects or creates an experiment.

    Example:
        mlflow.set_experiment("My Experiment")

mlflow.start_run()
    Starts a tracking run.

    Example:
        with mlflow.start_run():

            mlflow.log_param(
                "learning_rate",
                0.001
            )

            mlflow.log_param(
                "epochs",
                100
            )

            mlflow.log_metric(
                "train_loss",
                0.25
            )

            mlflow.log_metric(
                "test_loss",
                0.30
            )

2. LOGGING
------------------------------------------------------------

mlflow.log_param()
    Logs one hyperparameter.

    Example:
        mlflow.log_param("batch_size", 32)

mlflow.log_params()
    Logs multiple hyperparameters.

    Example:
        mlflow.log_params({
            "learning_rate": 0.001,
            "epochs": 100,
            "batch_size": 32
        })

mlflow.log_metric()
    Logs one metric.

    Example:
        mlflow.log_metric("accuracy", 0.95)

mlflow.log_metrics()
    Logs multiple metrics.

    Example:
        mlflow.log_metrics({
            "accuracy": 0.95,
            "precision": 0.92,
            "recall": 0.90
        })

mlflow.log_artifact()
    Logs a file.

    Example:
        mlflow.log_artifact("confusion_matrix.png")

mlflow.log_artifacts()
    Logs a directory.

    Example:
        mlflow.log_artifacts("model_outputs")

3. MODEL LOGGING
------------------------------------------------------------

mlflow.sklearn.log_model()
    Logs a scikit-learn model.

    Example:
        import mlflow.sklearn

        with mlflow.start_run():
            model.fit(X_train, y_train)

            mlflow.sklearn.log_model(
                model,
                name="sklearn_model"
            )

mlflow.pytorch.log_model()
    Logs a PyTorch model.

    Example:
        import mlflow.pytorch

        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="pytorch_model"
        )

mlflow.tensorflow.log_model()
    Logs a TensorFlow model.

    Example:
        import mlflow.tensorflow

        mlflow.tensorflow.log_model(
            model,
            name="tensorflow_model"
        )

4. EXPERIMENT COMPARISON
------------------------------------------------------------

Compare:
    Hyperparameters
    Training metrics
    Validation metrics
    Test metrics
    Artifacts
    Model versions

Search runs:

    runs = mlflow.search_runs(
        experiment_names=["My Experiment"]
    )

    print(runs)

5. MLFLOW UI
------------------------------------------------------------

Start the local tracking interface:

    mlflow server --host 127.0.0.1 --port 5000

Open:

    http://127.0.0.1:5000

6. REPRODUCIBILITY
------------------------------------------------------------

Log:
    Model configuration
    Dataset version
    Random seed
    Preprocessing configuration
    Software versions
    Evaluation metrics

Example:

    mlflow.log_params({
        "random_state": 42,
        "model": "RandomForest",
        "n_estimators": 200
    })

    mlflow.log_metric("test_accuracy", 0.95)

IMPORTANT:
    Do not log sensitive patient information or
    personally identifiable data.

============================================================
""")


# ============================================================
# 20. INTERACTIVE TERMINAL MENU
# ============================================================


def helper_summary():

    helpers = {
        1: ("Python & Scikit-learn", helper_func),
        2: ("NumPy", numpy_helper),
        3: ("Regression Metrics", regression_metrics_helper),
        4: ("PyTorch", pytorch_helper),
        5: ("Advanced PyTorch", pytorch_advanced_helper),
        6: ("TensorFlow / Keras", tensorflow_helper),
        7: ("Advanced TensorFlow", tensorflow_advanced_helper),
        8: ("Data Preprocessing", preprocessing_helper),
        9: ("Feature Selection & PCA", feature_selection_helper),
        10: ("Imbalanced Classification", imbalance_helper),
        11: ("Model Explainability", explainability_helper),
        12: ("Hyperparameter Optimization", hyperparameter_helper),
        13: ("Statistics & Visualization", statistics_visualization_helper),
        14: ("Advanced Classification", classification_advanced_helper),
        15: ("Advanced Python & Debugging", python_advanced_helper),
        16: ("Regression Workflow", regression_workflow_helper),
        17: ("Classification Workflow", classification_workflow_helper),
        18: ("Time Series & Longitudinal Data", time_series_helper),
        19: ("MLflow", mlflow_helper),
    }

    while True:

        print("\\n" + "=" * 65)
        print("             MACHINE LEARNING CHEAT SHEET")
        print("=" * 65)

        for number, (name, _) in helpers.items():
            print(f"{number:2}. {name}")

        print("\\n 0. Exit")
        print("=" * 65)

        choice = input("Select a topic: ").strip()

        if choice == "0":
            print("Goodbye!")
            break

        if not choice.isdigit() or int(choice) not in helpers:
            print("Invalid selection.")
            continue

        name, function = helpers[int(choice)]

        while True:

            print("\\n" + "=" * 65)
            print("TOPIC:", name)
            print("=" * 65)

            try:
                function()

            except ImportError as error:
                print("Missing dependency:", error)

            except Exception as error:
                print("Error:", error)

            print("\\n1. Explore another topic")
            print("2. Run this topic again")
            print("0. Exit")

            action = input("Your choice: ").strip()

            if action == "1":
                break

            elif action == "2":
                continue

            elif action == "0":
                return

            else:
                print("Invalid selection.")


# ============================================================
# 21. JUPYTER NOTEBOOK INTERFACE
# ============================================================


def helper_():

    import ipywidgets as widgets
    from IPython.display import display, clear_output

    helpers = {
        "Python & Scikit-learn": helper_func,
        "NumPy": numpy_helper,
        "Regression Metrics": regression_metrics_helper,
        "PyTorch": pytorch_helper,
        "Advanced PyTorch": pytorch_advanced_helper,
        "TensorFlow / Keras": tensorflow_helper,
        "Advanced TensorFlow": tensorflow_advanced_helper,
        "Data Preprocessing": preprocessing_helper,
        "Feature Selection & PCA": feature_selection_helper,
        "Imbalanced Classification": imbalance_helper,
        "Model Explainability": explainability_helper,
        "Hyperparameter Optimization": hyperparameter_helper,
        "Statistics & Visualization": statistics_visualization_helper,
        "Advanced Classification": classification_advanced_helper,
        "Advanced Python & Debugging": python_advanced_helper,
        "Regression Workflow": regression_workflow_helper,
        "Classification Workflow": classification_workflow_helper,
        "Time Series & Longitudinal Data": time_series_helper,
        "MLflow": mlflow_helper,
    }

    dropdown = widgets.Dropdown(
        options=list(helpers.keys()),
        description="Topic:",
        layout=widgets.Layout(width="500px"),
    )

    run_button = widgets.Button(
        description="Run Documentation",
        button_style="success",
        icon="book",
        layout=widgets.Layout(width="200px"),
    )

    output = widgets.Output(
        layout=widgets.Layout(width="100%", border="1px solid #cccccc", padding="12px")
    )

    def run_helper(_):

        with output:

            clear_output(wait=True)

            print("=" * 65)
            print("TOPIC:", dropdown.value)
            print("=" * 65)

            try:
                helpers[dropdown.value]()

            except ImportError as error:
                print("Missing dependency:", error)

            except Exception as error:
                print("Error:", error)

    run_button.on_click(run_helper)

    display(
        widgets.VBox(
            [
                widgets.HTML(
                    "<h2>Machine Learning Reference Library</h2>"
                    "<p>Select a topic to explore detailed "
                    "documentation and practical callable examples.</p>"
                ),
                dropdown,
                run_button,
                output,
            ]
        )
    )


# ============================================================
# HOW TO USE
# ============================================================

# In a Jupyter Notebook:
#
# 1. Run this entire cell.
#
# 2. Display the interactive reference:
#
#       helper_()
#
# 3. Alternatively, display one topic directly:
#
#       helper_func()
#       numpy_helper()
#       preprocessing_helper()
#       pytorch_helper()
#       time_series_helper()
#
# 4. To use the terminal menu:
#
#       helper_summary()
#
# ============================================================


import io
from contextlib import redirect_stdout

HELPERS = {
    "Python & Scikit-learn": helper_func,
    "NumPy": numpy_helper,
    "Regression Metrics": regression_metrics_helper,
    "PyTorch": pytorch_helper,
    "Advanced PyTorch": pytorch_advanced_helper,
    "TensorFlow": tensorflow_helper,
    "Advanced TensorFlow": tensorflow_advanced_helper,
    "Data Preprocessing": preprocessing_helper,
    "Feature Selection": feature_selection_helper,
    "Imbalanced Classification": imbalance_helper,
    "Explainability": explainability_helper,
    "Hyperparameter Optimization": hyperparameter_helper,
    "Statistics & Visualization": statistics_visualization_helper,
    "Advanced Classification": classification_advanced_helper,
    "Advanced Python": python_advanced_helper,
    "Regression Workflow": regression_workflow_helper,
    "Classification Workflow": classification_workflow_helper,
    "Time Series": time_series_helper,
    "MLflow": mlflow_helper,
}


def search_helpers(keyword, context_lines=8):
    """
    Search all existing helper documentation and examples.

    Supports:
      - Complete words: train_test_split
      - Partial words: train
      - Case-insensitive searches: pytorch, PyTorch, PYTORCH

    Displays matching examples without executing them.
    """

    keyword = str(keyword).strip().lower()

    if not keyword:
        print("Please enter a word or part of a word.")
        return

    if not HELPERS:
        print("No helper documentation is available.")
        return

    results_found = False

    print(f"\nSEARCH RESULTS FOR: '{keyword}'")
    print("=" * 75)

    for topic, helper_function in HELPERS.items():

        # Capture the documentation printed by the existing helper
        output_buffer = io.StringIO()

        try:
            with redirect_stdout(output_buffer):
                helper_function()

            documentation = output_buffer.getvalue()

        except Exception as error:
            print(f"\nCould not search {topic}: {error}")
            continue

        lines = documentation.splitlines()

        # Find every line containing the keyword
        matching_indices = [
            i for i, line in enumerate(lines) if keyword in line.lower()
        ]

        if not matching_indices:
            continue

        results_found = True

        # Combine nearby matches to avoid displaying duplicate sections
        ranges = []

        for index in matching_indices:
            start = max(0, index - context_lines)
            end = min(len(lines), index + context_lines + 1)

            if ranges and start <= ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
            else:
                ranges.append((start, end))

        print(f"\nTOPIC: {topic}")
        print("-" * 75)

        for start, end in ranges:
            for line in lines[start:end]:
                print(line)

            print("-" * 75)

    if not results_found:
        print(f"No examples found containing '{keyword}'.")

    print("\nSearch completed.")


# search_helpers("train_test_split")
# search_helpers("split")
# search_helpers("train")
# search_helpers("scaler")
# search_helpers("loss")
# search_helpers("optimizer")
# search_helpers("pca")
# search_helpers("cross")

# ============================================================
# MACHINE LEARNING & PYTHON COMPLETE REFERENCE
# Practical documentation, examples and useful commands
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

dir(object)
    Lists available attributes and methods.

type(object)
    Returns the object's type.

isinstance(object, type)
    Checks whether an object belongs to a class.

callable(object)
    Checks whether an object can be called.

Example:
""")

    x = [1, 2, 3]

    print("type(x):", type(x))
    print("isinstance(x, list):", isinstance(x, list))
    print("Length:", len(x))
    print("Methods:", [m for m in dir(x) if not m.startswith("_")])

    print("""
2. SCIKIT-LEARN MODEL INSPECTION
------------------------------------------------------------

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

model = SVC(C=1.0, kernel="rbf")

model.get_params()
    Returns all model hyperparameters.

model.get_params().keys()
    Lists parameter names.

model.set_params(C=10)
    Changes model hyperparameters.

model._parameter_constraints
    Internal implementation details.
    Not a stable public API; may change between versions.

model.get_params(deep=True)
    Also retrieves parameters of nested estimators.

Example:
""")

    from sklearn.svm import SVC

    model = SVC(C=1.0, kernel="rbf")

    print("Model parameters:")
    print(model.get_params())

    print("""
3. MODEL SELECTION
------------------------------------------------------------

train_test_split()
    Divides data into training and testing sets.

GridSearchCV()
    Tests all specified hyperparameter combinations.

RandomizedSearchCV()
    Tests randomly selected hyperparameter combinations.

cross_val_score()
    Evaluates a model using cross-validation.

cross_validate()
    Evaluates multiple metrics and returns timing information.

StratifiedKFold()
    Preserves class proportions across classification folds.

KFold()
    Divides observations into folds.

TimeSeriesSplit()
    Preserves temporal ordering.

Example:
""")

    from sklearn.model_selection import train_test_split

    X = np.arange(20).reshape(10, 2)
    y = np.array([0, 1] * 5)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("""
4. CLASSIFICATION EVALUATION
------------------------------------------------------------

accuracy_score()
    Percentage of correctly classified observations.

precision_score()
    TP / (TP + FP)

recall_score()
    TP / (TP + FN)

f1_score()
    Harmonic mean of precision and recall.

classification_report()
    Displays precision, recall, F1-score and support.

confusion_matrix()
    Displays classification errors.

roc_auc_score()
    Measures discrimination using ROC-AUC.

average_precision_score()
    Summarizes the precision-recall curve.

Example:
""")

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0]

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("""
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

transform(X):
    Applies a previously learned transformation.

fit_transform(X):
    Learns and applies a transformation.

predict(X):
    Generates predictions.

predict_proba(X):
    Returns predicted class probabilities when supported.

score(X, y):
    Returns the estimator's default evaluation score.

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

NumPy provides multidimensional arrays and efficient
numerical computation.

IMPORT:
    import numpy as np

1. ARRAY CREATION
------------------------------------------------------------

np.array([1, 2, 3])
    Creates an array.

np.zeros((3, 3))
    Creates an array filled with zeros.

np.ones((2, 3))
    Creates an array filled with ones.

np.full((2, 2), 5)
    Creates an array filled with a constant.

np.eye(3)
    Creates an identity matrix.

np.arange(0, 10, 2)
    Creates values using a step size.

np.linspace(0, 1, 5)
    Creates equally spaced values.

np.random.rand(3, 2)
    Generates random values between 0 and 1.

np.random.randint(0, 10, 5)
    Generates random integers.

Example:
""")

    arr = np.array([[1, 2, 3], [4, 5, 6]])

    print(arr)
    print("Shape:", arr.shape)
    print("Dimensions:", arr.ndim)
    print("Elements:", arr.size)
    print("Data type:", arr.dtype)

    print("""
2. INDEXING AND SLICING
------------------------------------------------------------

arr[0]
    First row.

arr[-1]
    Last row.

arr[0, 1]
    Element in row 0, column 1.

arr[:, 0]
    First column.

arr[:, 1:]
    All rows, columns from index 1 onward.

arr[arr > 3]
    Boolean filtering.

np.where(arr > 3, 1, 0)
    Conditional replacement.

Example:
""")

    print("First row:", arr[0])
    print("First column:", arr[:, 0])
    print("Values > 3:", arr[arr > 3])

    print("""
3. RESHAPING AND COMBINING
------------------------------------------------------------

reshape(rows, columns)
    Changes array dimensions.

flatten()
    Returns a flattened copy.

ravel()
    Returns a flattened view when possible.

T
    Transposes the array.

np.concatenate()
    Joins arrays along an existing axis.

np.vstack()
    Combines arrays vertically.

np.hstack()
    Combines arrays horizontally.

np.expand_dims()
    Adds a dimension.

np.squeeze()
    Removes dimensions of size 1.

Example:
""")

    print("Reshaped:", arr.reshape(3, 2))
    print("Transpose:", arr.T)

    print("""
4. MATHEMATICAL OPERATIONS
------------------------------------------------------------

np.add(a, b)
np.subtract(a, b)
np.multiply(a, b)
np.divide(a, b)
np.power(a, 2)
np.sqrt(a)
np.exp(a)
np.log(a)
np.abs(a)

These operations are generally element-wise.

Matrix multiplication:
    a @ b
    np.matmul(a, b)

5. STATISTICS
------------------------------------------------------------

np.mean(arr)
    Arithmetic mean.

np.median(arr)
    Median.

np.std(arr)
    Standard deviation.

np.var(arr)
    Variance.

np.percentile(arr, 75)
    75th percentile.

np.min(arr)
np.max(arr)
np.sum(arr)
np.unique(arr)

Axis:
    axis=0: operate down rows, producing column results.
    axis=1: operate across columns, producing row results.

Example:
""")

    print("Mean:", np.mean(arr))
    print("Column means:", np.mean(arr, axis=0))
    print("Row means:", np.mean(arr, axis=1))

    print("""
6. LINEAR ALGEBRA
------------------------------------------------------------

np.dot(a, b)
    Dot product.

np.linalg.inv(a)
    Matrix inverse.

np.linalg.det(a)
    Determinant.

np.linalg.eig(a)
    Eigenvalues and eigenvectors.

np.linalg.norm(a)
    Vector or matrix norm.

np.linalg.solve(a, b)
    Solves Ax = b.

7. MISSING AND INVALID VALUES
------------------------------------------------------------

np.isnan(arr)
    Detects NaN.

np.isinf(arr)
    Detects infinity.

np.nanmean(arr)
    Mean ignoring NaN.

np.nan_to_num(arr)
    Replaces NaN and infinite values.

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

Example:
    Predicting temperature, blood measurements,
    prices, or numerical time-dependent outcomes.

1. ERROR METRICS
------------------------------------------------------------

MAE:
    Mean Absolute Error.

    MAE = mean(|y_true - y_pred|)

    Easy to interpret in the original target units.

MSE:
    Mean Squared Error.

    MSE = mean((y_true - y_pred)^2)

    Penalizes large errors more strongly.

RMSE:
    Root Mean Squared Error.

    RMSE = sqrt(MSE)

    Expressed in the original target units.

MAPE:
    Mean Absolute Percentage Error.

    Percentage-based error.
    Can be problematic when actual values are zero
    or close to zero.

Median Absolute Error:
    Robust to large outliers.

Max Error:
    Largest absolute prediction error.

2. MODEL PERFORMANCE
------------------------------------------------------------

R²:
    Coefficient of determination.

    1.0 = perfect predictions.
    0.0 = equivalent to predicting the target mean
          on the evaluated data.
    Negative = worse than that baseline.

Explained Variance:
    Measures the proportion of target variance explained.

3. CROSS-VALIDATION
------------------------------------------------------------

cross_val_score(
    model, X, y,
    cv=5,
    scoring="neg_mean_squared_error"
)

cross_validate(
    model, X, y,
    cv=5,
    scoring=["r2", "neg_mean_absolute_error"],
    return_train_score=True
)

IMPORTANT:
    Scikit-learn uses negative values for loss scorers
    because its search procedures maximize scores.

    Convert negative MSE back using:
        mse = -scores

    For RMSE:
        rmse = np.sqrt(-scores)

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

============================================================
""")

    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        root_mean_squared_error,
        r2_score,
        median_absolute_error,
        mean_absolute_percentage_error,
    )

    y_true = np.array([10, 20, 30, 40, 50])
    y_pred = np.array([12, 18, 33, 38, 48])

    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("MSE:", mean_squared_error(y_true, y_pred))
    print("RMSE:", root_mean_squared_error(y_true, y_pred))
    print("R2:", r2_score(y_true, y_pred))
    print("Median AE:", median_absolute_error(y_true, y_pred))
    print("MAPE:", mean_absolute_percentage_error(y_true, y_pred))


# ============================================================
# 4. PYTORCH
# ============================================================


def pytorch_helper():

    print("""
============================================================
PYTORCH COMPLETE REFERENCE
============================================================

PyTorch is a tensor-based deep learning framework.

IMPORT:
    import torch
    import torch.nn as nn
    import torch.optim as optim

1. TENSOR CREATION
------------------------------------------------------------

torch.tensor([1, 2, 3])
    Creates a tensor from existing data.

torch.zeros(3, 3)
    Creates zeros.

torch.ones(2, 3)
    Creates ones.

torch.randn(3, 3)
    Samples from a standard normal distribution.

torch.arange(0, 10)
    Creates a range.

torch.linspace(0, 1, 5)
    Creates equally spaced values.

2. TENSOR INFORMATION
------------------------------------------------------------

x.shape
    Tensor dimensions.

x.ndim
    Number of dimensions.

x.dtype
    Tensor data type.

x.device
    CPU or GPU.

x.numel()
    Number of elements.

x.requires_grad
    Indicates whether autograd tracks operations.

3. SHAPE OPERATIONS
------------------------------------------------------------

x.reshape(2, 3)
    Changes shape.

x.view(2, 3)
    Returns a view when memory layout allows.

x.squeeze()
    Removes dimensions of size 1.

x.unsqueeze(0)
    Adds a dimension.

x.transpose(0, 1)
    Swaps two dimensions.

x.permute(1, 0)
    Reorders dimensions.

torch.cat([x, y], dim=0)
    Concatenates tensors.

torch.stack([x, y])
    Creates a new dimension.

4. AUTOGRAD
------------------------------------------------------------

PyTorch automatically calculates gradients.

x.requires_grad_(True)

loss.backward()
    Computes gradients.

x.grad
    Accesses gradients.

optimizer.zero_grad()
    Clears old gradients.

torch.no_grad()
    Disables gradient tracking.

torch.inference_mode()
    Optimized context for inference.

IMPORTANT:
    Gradients accumulate by default.
    Clear them before each training step.

5. NEURAL NETWORK LAYERS
------------------------------------------------------------

nn.Linear(in_features, out_features)
    Fully connected layer.

nn.ReLU()
    Rectified linear activation.

nn.Sigmoid()
    Maps values to [0, 1].

nn.Tanh()
    Maps values to [-1, 1].

nn.Dropout(0.2)
    Randomly disables neurons during training.

nn.BatchNorm1d(features)
    Normalizes batches of features.

nn.Conv2d()
    Two-dimensional convolution.

nn.LSTM()
    Recurrent neural network layer.

6. LOSS FUNCTIONS
------------------------------------------------------------

nn.MSELoss()
    Regression.

nn.L1Loss()
    Absolute-error regression.

nn.SmoothL1Loss()
    Smooth combination of L1 and L2 behavior.

nn.BCEWithLogitsLoss()
    Binary classification with logits.

nn.CrossEntropyLoss()
    Multiclass classification with logits.

IMPORTANT:
    CrossEntropyLoss expects raw logits.
    Do not apply Softmax before CrossEntropyLoss.

7. OPTIMIZERS
------------------------------------------------------------

optim.SGD()
    Stochastic gradient descent.

optim.Adam()
    Adaptive moment estimation.

optim.AdamW()
    Adam with decoupled weight decay.

optim.RMSprop()
    Adaptive learning-rate optimizer.

8. TRAINING WORKFLOW
------------------------------------------------------------

model.train()
    Enables training behavior.

optimizer.zero_grad()
    Clears gradients.

outputs = model(X_train)
    Forward pass.

loss = criterion(outputs, y_train)
    Calculates loss.

loss.backward()
    Backpropagation.

optimizer.step()
    Updates model parameters.

9. EVALUATION
------------------------------------------------------------

model.eval()
    Enables evaluation behavior.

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

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
x.to(device)

IMPORTANT:
    Moving a tensor to a device returns a tensor.
    Use:
        x = x.to(device)

11. SAVING AND LOADING
------------------------------------------------------------

torch.save(model.state_dict(), "model.pth")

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

    import torch
    import torch.nn as nn

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    print("Tensor:")
    print(x)

    print("Shape:", x.shape)
    print("Mean:", x.mean())

    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))

    print("Model architecture:")
    print(model)

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )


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

Dataset:
    Defines how individual samples are retrieved.

DataLoader:
    Creates batches, optionally shuffles samples,
    and supports parallel data loading.

Example:

from torch.utils.data import Dataset, DataLoader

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

2. TRAINING CONTROL
------------------------------------------------------------

model.train()
model.eval()

torch.no_grad()
torch.inference_mode()

3. LEARNING RATE SCHEDULING
------------------------------------------------------------

StepLR:
    Reduces learning rate after a fixed number of epochs.

ReduceLROnPlateau:
    Reduces learning rate when validation performance
    stops improving.

CosineAnnealingLR:
    Applies cosine-shaped learning-rate decay.

OneCycleLR:
    Changes learning rate according to a one-cycle policy.

4. GRADIENT MANAGEMENT
------------------------------------------------------------

clip_grad_norm_()
    Limits the global gradient norm.

clip_grad_value_()
    Clips individual gradient values.

zero_grad(set_to_none=True)
    Clears gradients efficiently.

5. MODEL INSPECTION
------------------------------------------------------------

model.parameters()
model.named_parameters()
model.named_modules()

Number of parameters:

sum(p.numel() for p in model.parameters())

Trainable parameters:

sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

6. REGULARIZATION
------------------------------------------------------------

L1:
    Encourages sparse parameter values.

L2:
    Penalizes large squared parameter values.

Dropout:
    Randomly disables activations during training.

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

torch.amp.GradScaler()
    Helps prevent gradient underflow in FP16 training.

8. PERFORMANCE
------------------------------------------------------------

torch.compile(model)
    Compiles model operations for potential acceleration.

torch.profiler.profile()
    Profiles computational performance.

9. REPRODUCIBILITY
------------------------------------------------------------

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

For stronger reproducibility, configure deterministic
algorithms and relevant backend settings, noting that
some operations may become slower or unavailable.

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
tf.zeros()
tf.ones()
tf.random.normal()
tf.range()
tf.linspace()

2. TENSOR INFORMATION
------------------------------------------------------------

x.shape
x.dtype
tf.rank(x)
tf.size(x)

3. TENSOR OPERATIONS
------------------------------------------------------------

tf.reshape()
tf.transpose()
tf.expand_dims()
tf.squeeze()
tf.concat()
tf.stack()

tf.reduce_mean()
tf.reduce_sum()
tf.reduce_max()
tf.reduce_min()

4. NEURAL NETWORK LAYERS
------------------------------------------------------------

layers.Dense(64, activation="relu")
    Fully connected layer.

layers.Dense(1)
    Single output layer.

layers.Dropout(0.2)
    Regularization.

layers.BatchNormalization()
    Batch normalization.

layers.Conv2D()
    Convolutional layer.

layers.MaxPooling2D()
    Downsampling.

layers.LSTM()
    Recurrent neural network.

5. MODEL CREATION
------------------------------------------------------------

model = keras.Sequential([
    layers.Input(shape=(10,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1)
])

6. COMPILATION
------------------------------------------------------------

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

7. TRAINING
------------------------------------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val)
)

8. EVALUATION AND PREDICTION
------------------------------------------------------------

model.evaluate(X_test, y_test)
model.predict(X_test)

history.history
model.summary()
model.get_config()
model.get_weights()

9. CALLBACKS
------------------------------------------------------------

EarlyStopping:
    Stops training when validation performance
    stops improving.

ModelCheckpoint:
    Saves model checkpoints.

ReduceLROnPlateau:
    Reduces learning rate when performance plateaus.

TensorBoard:
    Visualizes training metrics.

10. SAVING AND LOADING
------------------------------------------------------------

model.save("model.keras")

loaded_model = keras.models.load_model("model.keras")

11. GPU
------------------------------------------------------------

tf.config.list_physical_devices("GPU")

============================================================
""")

    try:
        import tensorflow as tf

        print("TensorFlow version:", tf.__version__)
        print("Available GPUs:", tf.config.list_physical_devices("GPU"))

        example = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        print("Example tensor:")
        print(example)

    except ImportError:
        print("TensorFlow is not installed.")
        print("Install using: pip install tensorflow")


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

tf.GradientTape() records operations for differentiation.

Example:

with tf.GradientTape() as tape:
    predictions = model(X)
    loss = loss_fn(y, predictions)

gradients = tape.gradient(
    loss,
    model.trainable_variables
)

2. DATA PIPELINES
------------------------------------------------------------

tf.data.Dataset.from_tensor_slices()

dataset.shuffle(1000)
dataset.batch(32)
dataset.cache()
dataset.prefetch(tf.data.AUTOTUNE)

These operations build efficient input pipelines.

3. CALLBACKS
------------------------------------------------------------

keras.callbacks.EarlyStopping()
keras.callbacks.ModelCheckpoint()
keras.callbacks.ReduceLROnPlateau()
keras.callbacks.TensorBoard()

4. MODEL INSPECTION
------------------------------------------------------------

model.summary()
model.layers
model.trainable_variables
model.count_params()
model.get_weights()

5. REPRODUCIBILITY
------------------------------------------------------------

keras.utils.set_random_seed(42)

tf.config.experimental.enable_op_determinism()

6. PERFORMANCE
------------------------------------------------------------

@tf.function
    Compiles TensorFlow functions into graph execution.

tf.profiler.experimental.start()
tf.profiler.experimental.stop()

7. CUSTOM TRAINING
------------------------------------------------------------

A custom training loop provides control over:

    Forward propagation
    Loss calculation
    Gradient computation
    Optimizer updates
    Training metrics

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

1. MISSING VALUES
------------------------------------------------------------

df.isna().sum()
    Counts missing values.

df.dropna()
    Removes rows containing missing values.

df.fillna(0)
    Replaces missing values with zero.

SimpleImputer(strategy="mean")
    Replaces missing numerical values with the mean.

SimpleImputer(strategy="median")
    Replaces missing values with the median.

SimpleImputer(strategy="most_frequent")
    Uses the most frequent value.

KNNImputer(n_neighbors=5)
    Uses neighboring observations to estimate missing values.

IMPORTANT:
    Fit imputers using training data only.

2. SCALING
------------------------------------------------------------

StandardScaler:
    z = (x - mean) / standard deviation

    Produces approximately zero mean and unit variance.

MinMaxScaler:
    Scales values into a specified interval,
    normally [0, 1].

RobustScaler:
    Uses median and interquartile range.
    Useful when outliers are present.

Normalizer:
    Normalizes individual samples.

PowerTransformer:
    Applies power transformations to reduce skewness.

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

OrdinalEncoder:
    Encodes categories as integer values.

LabelEncoder:
    Encodes target labels.

IMPORTANT:
    Do not use arbitrary integer encoding for nominal
    input features when it introduces artificial ordering.

4. FEATURE ENGINEERING
------------------------------------------------------------

PolynomialFeatures(degree=2)
    Generates polynomial combinations.

pd.get_dummies(df)
    Performs one-hot encoding.

df.select_dtypes(include="number")
    Selects numerical columns.

df.select_dtypes(include="object")
    Selects object columns.

5. PIPELINES
------------------------------------------------------------

Pipeline:
    Combines sequential preprocessing and estimation.

ColumnTransformer:
    Applies different preprocessing to different columns.

make_pipeline:
    Creates a pipeline without manually naming steps.

6. IMPORTANT FITTING RULES
------------------------------------------------------------

fit():
    Learns parameters.

transform():
    Applies learned parameters.

fit_transform():
    Learns parameters and transforms data.

Example:

scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

Never fit the scaler separately on the test data.

============================================================
""")

    from sklearn.preprocessing import StandardScaler

    X = np.array([[10, 100], [20, 200], [30, 300]], dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Original data:")
    print(X)

    print("Scaled data:")
    print(X_scaled)


# ============================================================
# 9. FEATURE SELECTION & PCA
# ============================================================


def feature_selection_helper():

    print("""
============================================================
FEATURE SELECTION & DIMENSIONALITY REDUCTION
============================================================

1. FEATURE SELECTION
------------------------------------------------------------

VarianceThreshold:
    Removes features with low variance.

SelectKBest:
    Selects the K best features according to a statistical
    scoring function.

RFE:
    Recursive Feature Elimination.

RFECV:
    Recursive Feature Elimination with cross-validation.

SelectFromModel:
    Selects features using model importance or coefficients.

2. FEATURE SCORING
------------------------------------------------------------

f_classif:
    ANOVA F-statistic for classification.

mutual_info_classif:
    Estimates mutual information for classification.

f_regression:
    F-statistic for regression.

mutual_info_regression:
    Estimates mutual information for regression.

IMPORTANT:
    Select the scoring function according to the task.
    Classification and regression are not interchangeable.

3. PCA
------------------------------------------------------------

Principal Component Analysis reduces dimensionality
by projecting data onto orthogonal components.

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_train)

explained_variance_ratio_:
    Percentage of variance explained by each component.

components_:
    Principal component directions.

n_components_:
    Number of retained components.

IMPORTANT:
    PCA is sensitive to feature scales.
    Standardize features first when their scales differ.

4. OTHER DIMENSIONALITY REDUCTION
------------------------------------------------------------

TruncatedSVD:
    Dimensionality reduction without requiring centered data.

NMF:
    Non-negative Matrix Factorization.

TSNE:
    Nonlinear embedding primarily useful for visualization.

UMAP:
    Nonlinear dimensionality reduction for visualization
    and exploratory analysis.

5. FEATURE IMPORTANCE
------------------------------------------------------------

model.feature_importances_
    Tree-based feature importance.

model.coef_
    Linear model coefficients.

permutation_importance()
    Measures the effect of randomly permuting features.

============================================================
""")

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X = np.random.default_rng(42).normal(size=(100, 5))

    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X_scaled)

    print("Original shape:", X.shape)
    print("Reduced shape:", X_reduced.shape)
    print("Explained variance ratio:", pca.explained_variance_ratio_)
    print("Total explained variance:", pca.explained_variance_ratio_.sum())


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
y.value_counts(normalize=True)

2. CLASS WEIGHTS
------------------------------------------------------------

LogisticRegression(class_weight="balanced")

SVC(class_weight="balanced")

RandomForestClassifier(class_weight="balanced")

compute_class_weight()

Class weights increase the importance of minority classes
during training.

3. RESAMPLING
------------------------------------------------------------

RandomOverSampler:
    Duplicates minority-class observations.

RandomUnderSampler:
    Removes majority-class observations.

SMOTE:
    Creates synthetic minority observations.

ADASYN:
    Generates synthetic observations based on
    local learning difficulty.

SMOTETomek:
    Combines oversampling with Tomek link cleaning.

IMPORTANT:
    Resampling must occur only inside the training folds.
    Use an imbalanced-learn pipeline to avoid leakage.

4. ALTERNATIVE METRICS
------------------------------------------------------------

Balanced Accuracy:
    Average recall across classes.

MCC:
    Matthews Correlation Coefficient.

Cohen's Kappa:
    Measures agreement adjusted for chance.

Average Precision:
    Summarizes precision-recall performance.

5. ANOMALY DETECTION
------------------------------------------------------------

IsolationForest:
    Isolates unusual observations.

LocalOutlierFactor:
    Detects observations with unusual local density.

OneClassSVM:
    Learns a boundary around normal observations.

IMPORTANT:
    Anomaly detection and ordinary imbalanced classification
    are related but different learning problems.

============================================================
""")

    from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

    y_true = [0, 0, 0, 0, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 0]

    print("Balanced accuracy:", balanced_accuracy_score(y_true, y_pred))

    print("MCC:", matthews_corrcoef(y_true, y_pred))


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

model.coef_
    Linear model coefficients.

2. PERMUTATION IMPORTANCE
------------------------------------------------------------

from sklearn.inspection import permutation_importance

result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42
)

result.importances_mean
result.importances_std

Interpretation:
    A large decrease in model performance after permutation
    indicates that the feature is important to the model.

3. PARTIAL DEPENDENCE
------------------------------------------------------------

PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=[0, 1]
)

Shows the average relationship between selected features
and model predictions.

4. SHAP
------------------------------------------------------------

SHAP explains predictions using Shapley values.

import shap

explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

shap.plots.beeswarm(shap_values)
shap.plots.waterfall(shap_values[0])

5. LIME
------------------------------------------------------------

LIME explains individual predictions using
locally approximated models.

from lime.lime_tabular import LimeTabularExplainer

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

1. GRID SEARCH
------------------------------------------------------------

GridSearchCV:
    Evaluates every specified combination.

Example:

param_grid = {
    "C": [0.1, 1, 10],
    "kernel": ["linear", "rbf"]
}

GridSearchCV(
    SVC(),
    param_grid,
    cv=5,
    scoring="accuracy"
)

2. RANDOM SEARCH
------------------------------------------------------------

RandomizedSearchCV:
    Samples combinations from specified distributions.

Useful when the search space is large.

3. SUCCESSIVE HALVING
------------------------------------------------------------

HalvingGridSearchCV:
    Starts with many candidates and progressively
    allocates more resources to promising candidates.

HalvingRandomSearchCV:
    Randomized equivalent.

4. CROSS-VALIDATION
------------------------------------------------------------

KFold:
    Standard regression or general-purpose folds.

StratifiedKFold:
    Preserves class proportions.

RepeatedKFold:
    Repeats K-fold validation.

RepeatedStratifiedKFold:
    Repeats stratified validation.

TimeSeriesSplit:
    Respects chronological order.

5. SEARCH RESULTS
------------------------------------------------------------

grid.best_estimator_
grid.best_params_
grid.best_score_
grid.cv_results_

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

1. SEABORN
------------------------------------------------------------

sns.histplot()
    Distribution histogram.

sns.kdeplot()
    Kernel density estimation.

sns.boxplot()
    Distribution and outliers.

sns.violinplot()
    Distribution density.

sns.scatterplot()
    Relationship between two variables.

sns.pairplot()
    Pairwise feature relationships.

sns.heatmap()
    Matrix visualization.

sns.countplot()
    Categorical frequency.

sns.regplot()
    Scatter plot with regression fit.

2. MATPLOTLIB
------------------------------------------------------------

plt.figure()
    Creates a figure.

plt.subplots()
    Creates figure and axes.

ax.plot()
    Line plot.

ax.scatter()
    Scatter plot.

ax.hist()
    Histogram.

ax.bar()
    Bar chart.

ax.set_xlabel()
ax.set_ylabel()
ax.set_title()
ax.legend()

plt.tight_layout()
plt.show()

3. STATISTICAL TESTS
------------------------------------------------------------

ttest_ind:
    Independent-samples t-test.

ttest_rel:
    Paired-samples t-test.

mannwhitneyu:
    Independent nonparametric comparison.

wilcoxon:
    Paired nonparametric comparison.

chi2_contingency:
    Chi-square test of independence.

pearsonr:
    Linear correlation.

spearmanr:
    Rank-based correlation.

shapiro:
    Shapiro-Wilk normality test.

4. PROBABILITY DISTRIBUTIONS
------------------------------------------------------------

stats.norm()
    Normal distribution.

stats.binom()
    Binomial distribution.

stats.poisson()
    Poisson distribution.

stats.uniform()
    Uniform distribution.

5. INTERPRETATION
------------------------------------------------------------

p-value:
    Measures compatibility of observed data with a
    specified null hypothesis.

Confidence interval:
    Gives an interval procedure for estimating a parameter.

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

1. PREDICTED PROBABILITIES
------------------------------------------------------------

model.predict(X)
    Predicts class labels.

model.predict_proba(X)
    Returns class probabilities.

model.decision_function(X)
    Returns decision scores when supported.

2. CLASSIFICATION THRESHOLD
------------------------------------------------------------

The default binary classification threshold is often 0.5
when using predict_proba.

Changing the threshold changes the trade-off between
precision and recall.

3. ROC CURVE
------------------------------------------------------------

roc_curve(y_true, y_score)

ROC plots:
    True Positive Rate
    against
    False Positive Rate

4. PRECISION-RECALL CURVE
------------------------------------------------------------

precision_recall_curve(y_true, y_score)

Particularly useful for imbalanced classification.

5. PROBABILITY CALIBRATION
------------------------------------------------------------

CalibratedClassifierCV:
    Calibrates predicted probabilities.

CalibrationDisplay:
    Visualizes calibration.

brier_score_loss:
    Measures probability prediction error.

6. THRESHOLD OPTIMIZATION
------------------------------------------------------------

TunedThresholdClassifierCV:
    Tunes classification thresholds using
    cross-validation.

IMPORTANT:
    Optimize thresholds on validation data or within
    cross-validation, not on the final test set.

7. MULTICLASS CLASSIFICATION
------------------------------------------------------------

One-vs-Rest:
    One classifier per class against all other classes.

One-vs-One:
    Classifiers for pairs of classes.

Macro average:
    Equal importance to every class.

Weighted average:
    Accounts for class support.

Micro average:
    Aggregates contributions across classes.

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

type(variable)
    Checks its type.

assert condition
    Checks an assumption.

breakpoint()
    Starts the Python debugger.

help(object)
    Displays documentation.

2. PERFORMANCE
------------------------------------------------------------

%timeit function()
    Repeated timing in Jupyter.

%time function()
    Timing in Jupyter.

timeit()
    Measures execution time.

cProfile:
    Profiles function execution.

3. REPRODUCIBILITY
------------------------------------------------------------

import random
import numpy as np

random.seed(42)
np.random.seed(42)

For PyTorch:
    torch.manual_seed(42)

For TensorFlow:
    keras.utils.set_random_seed(42)

4. FILE MANAGEMENT
------------------------------------------------------------

import os

os.getcwd()
    Current working directory.

os.listdir()
    Lists directory contents.

os.path.exists("file.csv")
    Checks file existence.

5. USEFUL PYTHON FUNCTIONS
------------------------------------------------------------

enumerate()
    Iterates with index and value.

zip()
    Iterates over multiple iterables.

map()
    Applies a function to iterable elements.

filter()
    Filters iterable elements.

sorted()
    Sorts values.

lambda
    Creates anonymous functions.

any()
    True if any element is true.

all()
    True if all elements are true.

isinstance()
    Checks type membership.

getattr()
    Retrieves an attribute.

vars()
    Returns an object's __dict__ when available.

6. DATA STRUCTURES
------------------------------------------------------------

list:
    Ordered and mutable.

tuple:
    Ordered and immutable.

set:
    Unique elements.

dict:
    Key-value mapping.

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

8. OBJECT-ORIENTED PROGRAMMING
------------------------------------------------------------

class:
    Defines a class.

__init__:
    Initializes an instance.

self:
    References the current instance.

Inheritance:
    Reuses and extends existing classes.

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

Example:
""")

    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, r2_score

    X, y = make_regression(n_samples=200, n_features=5, noise=15, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("MAE:", mean_absolute_error(y_test, predictions))
    print("R2:", r2_score(y_test, predictions))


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

============================================================
""")

    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report

    X, y = make_classification(
        n_samples=500, n_features=10, weights=[0.8, 0.2], random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions, zero_division=0))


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

time = np.array([0, 0.1, 0.7, 2, 2.01, 5])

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

These transformations can represent nonlinear
or periodic temporal relationships.

3. TEMPORAL SPLITTING
------------------------------------------------------------

TimeSeriesSplit:
    Splits observations while preserving temporal order.

Do not randomly shuffle sequential observations when
that would allow future information to enter training.

4. IRREGULAR TIME INTERVALS
------------------------------------------------------------

For observations at irregular intervals, preserve
the actual timestamps.

Do not assume equally spaced measurements.

5. SCALING
------------------------------------------------------------

StandardScaler:
    Useful for numerical optimization and neural networks.

MinMaxScaler:
    Useful when a bounded input representation is needed.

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

Possible evaluation:

    MAE per output
    RMSE per output
    R2 per output

Do not assume all outputs have the same scale.

7. TEMPORAL VALIDATION
------------------------------------------------------------

Consider:

    TimeSeriesSplit
    GroupKFold
    GroupShuffleSplit

When multiple patients or experimental subjects exist,
avoid allowing observations from the same subject to
leak across training and testing.

8. IMPORTANT
------------------------------------------------------------

A mechanistic model and a purely predictive ML model
are not necessarily equivalent.

Consider domain constraints, biological plausibility,
measurement uncertainty and extrapolation behavior.

============================================================
""")

    time = np.array([0, 0.1, 0.7, 2, 2.01, 5])

    print("Original time:", time)

    print("Squared time:", time**2)

    print("Log time:", np.log1p(time))

    print("Normalized example:", (time - time.mean()) / time.std())


# ============================================================
# 19. ML EXPERIMENT TRACKING WITH MLFLOW
# ============================================================


def mlflow_helper():

    print("""
============================================================
MLFLOW REFERENCE
============================================================

MLflow helps manage machine learning experiments.

1. TRACKING
------------------------------------------------------------

import mlflow

mlflow.set_experiment("My Experiment")

with mlflow.start_run():

    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("epochs", 100)

    mlflow.log_metric("train_loss", 0.25)
    mlflow.log_metric("test_loss", 0.30)

2. LOGGING
------------------------------------------------------------

mlflow.log_params()
    Logs multiple hyperparameters.

mlflow.log_metrics()
    Logs multiple metrics.

mlflow.log_artifact()
    Logs a file.

mlflow.log_artifacts()
    Logs a directory.

3. MODEL LOGGING
------------------------------------------------------------

mlflow.sklearn.log_model()
    Logs a scikit-learn model.

mlflow.pytorch.log_model()
    Logs a PyTorch model.

mlflow.tensorflow.log_model()
    Logs a TensorFlow model.

4. EXPERIMENT COMPARISON
------------------------------------------------------------

Compare:
    Hyperparameters
    Training metrics
    Validation metrics
    Test metrics
    Artifacts
    Model versions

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

        print("\n" + "=" * 65)
        print("             MACHINE LEARNING CHEAT SHEET")
        print("=" * 65)

        for number, (name, _) in helpers.items():
            print(f"{number:2}. {name}")

        print("\n 0. Exit")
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

            print("\n" + "=" * 65)
            print("TOPIC:", name)
            print("=" * 65)

            try:
                function()
            except ImportError as error:
                print("Missing dependency:", error)
            except Exception as error:
                print("Error:", error)

            print("\n1. Explore another topic")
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
                    "documentation and practical examples.</p>"
                ),
                dropdown,
                run_button,
                output,
            ]
        )
    )

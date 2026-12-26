from my_funcs import data_split, to_tensor, plot_losses, classification_metrics
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# import inspect

# print(inspect.getsource(data_split))

## prepare dataset
df = pd.read_csv("titanic.csv")
# print(df.head())
# df.columns

X = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]

y = df["Survived"]
X_train, X_test, y_train, y_test = data_split(X, y, stratify=y, scale=False)


# df.groupby("Sex")["Survived"].mean()
# df.isnull().sum()
num_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
cat_features = ["Sex", "Embarked"]

num_transformer = Pipeline(
    [("impiuter", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
)

cat_transformer = Pipeline(
    [
        ("impiuter", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    [("num", num_transformer, num_features), ("cat", cat_transformer, cat_features)]
)


models = {
    "Logistic": LogisticRegression(l1_ratio=0.1, max_iter=10, random_state=42),
    "Tree": DecisionTreeClassifier(max_depth=3, max_features=6, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Forest": RandomForestClassifier(n_estimators=200, max_depth=3, random_state=42),
    "Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=3, random_state=42
    ),
    "SVM": SVC(kernel="sigmoid", probability=True, random_state=42),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(32, 16),
        max_iter=500,
        early_stopping=True,
        random_state=42,
    ),
}

result = []
predictions = {}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))

for name, model in models.items():
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)

    # predition = pipeline.predict(X_test)
    # probability =  pipeline.predict_proba(X_test)[:, 1]

    predictions[name] = {
        "prediction": pipeline.predict(X_test),
        "probability": pipeline.predict_proba(X_test)[:, 1],
    }

    Accuracy, precision, recall, f1, roc_auc = classification_metrics(
        predictions[name]["prediction"], y_test
    )

    result.append(
        {
            "model_name": name,
            "Accuracy": Accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
        }
    )

    RocCurveDisplay.from_estimator(pipeline, X_test, y_test, ax=ax1, name=name)
    PrecisionRecallDisplay.from_estimator(pipeline, X_test, y_test, ax=ax2, name=name)

ax1.plot([0, 1], [0, 1], "k--", label="Random Classifier")

ax1.set_title("ROC Curve")
ax2.set_title("Precision-Recall Curve")

ax1.grid()
ax2.grid()

ax1.legend()
ax2.legend()

plt.tight_layout()
plt.show()

print(pd.DataFrame(result))

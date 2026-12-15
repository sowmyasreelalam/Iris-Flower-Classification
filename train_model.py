
# ==================================================
# PROJECT: IRIS FLOWER CLASSIFICATION
# MACHINE LEARNING ALGORITHM: LOGISTIC REGRESSION
# ==================================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.datasets import load_iris

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# STEP 2: LOAD DATASET

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset loaded successfully!")


# STEP 3: CONVERT DATA INTO DATAFRAME

data = pd.DataFrame(
    X,
    columns=iris.feature_names
)

data["species"] = iris.target_names[y]

print("\nFirst 5 records:")
print(data.head())

print("\nDataset shape:")
print(data.shape)


# STEP 4: CHECK MISSING VALUES

print("\nMissing values:")
print(data.isnull().sum())


# STEP 5: SEPARATE FEATURES AND TARGET

X = data.drop("species", axis=1)

y = iris.target


# STEP 6: SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 7: CREATE MACHINE LEARNING MODEL

model = LogisticRegression(max_iter=200)


# STEP 8: TRAIN MODEL

model.fit(X_train, y_train)

print("\nModel training completed!")


# STEP 9: MAKE PREDICTIONS

predictions = model.predict(X_test)


# STEP 10: EVALUATE MODEL

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", accuracy)

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))


# STEP 11: SAVE TRAINED MODEL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "iris_model.pkl")

joblib.dump(model, model_path)

print("\nModel saved successfully!")


# ==================================================
# GRAPH 1: FLOWER SPECIES DISTRIBUTION
# ==================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="species"
)

plt.title("Iris Flower Species Distribution")

plt.xlabel("Flower Species")

plt.ylabel("Number of Flowers")

plt.tight_layout()

plt.show()


# ==================================================
# GRAPH 2: PAIR PLOT
# ==================================================

sns.pairplot(
    data,
    hue="species",
    diag_kind="hist"
)

plt.suptitle(
    "Iris Flower Feature Relationships",
    y=1.02
)

plt.show()


# ==================================================
# GRAPH 3: CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Iris Classification Confusion Matrix")

plt.xlabel("Predicted Species")

plt.ylabel("Actual Species")

plt.tight_layout()

plt.show()


# ==================================================
# GRAPH 4: CLASSIFICATION PERFORMANCE
# ==================================================

report = classification_report(
    y_test,
    predictions,
    target_names=iris.target_names,
    output_dict=True
)

metrics = pd.DataFrame({

    "Precision": [
        report[name]["precision"]
        for name in iris.target_names
    ],

    "Recall": [
        report[name]["recall"]
        for name in iris.target_names
    ],

    "F1 Score": [
        report[name]["f1-score"]
        for name in iris.target_names
    ]

}, index=iris.target_names)


metrics.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Classification Performance")

plt.xlabel("Flower Species")

plt.ylabel("Score")

plt.ylim(0, 1.1)

plt.xticks(rotation=0)

plt.tight_layout()

plt.show()


# ==================================================
# PROJECT COMPLETED
# ==================================================

print("\n======================================")

print("IRIS CLASSIFICATION PROJECT COMPLETED")

print("All graphs generated successfully!")

print("======================================")


"""
Basic Classification Model - Iris Flower Species
------------------------------------------------
Steps:
  1. Load and understand the dataset
  2. Split data into training and testing sets
  3. Train a simple classification algorithm (K-Nearest Neighbors)
  4. Evaluate the model and make a prediction

Run:  python classifier.py
Needs: pandas, scikit-learn, matplotlib
"""

import pandas as pd
import matplotlib

matplotlib.use("Agg")  # lets the script save the plot even without a display
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ---------------------------------------------------------------
# 1. LOAD AND UNDERSTAND THE DATASET
# ---------------------------------------------------------------
pd.set_option("display.width", 120)         # show all columns in the terminal
pd.set_option("display.max_columns", None)

iris = load_iris(as_frame=True)
df = iris.frame  # pandas DataFrame: 4 feature columns + 'target'
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

print("=" * 55)
print("1. UNDERSTANDING THE DATASET")
print("=" * 55)
print(f"Rows, columns : {df.shape}")
print(f"Features      : {list(iris.feature_names)}")
print(f"Classes       : {[str(c) for c in iris.target_names]}")
print("\nFirst 5 rows:")
print(df.head())
print("\nSummary statistics:")
print(df[iris.feature_names].describe().round(2))
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nSamples per class:")
print(df["species"].value_counts())

# ---------------------------------------------------------------
# 2. SPLIT INTO TRAINING AND TESTING SETS
# ---------------------------------------------------------------
X = df[iris.feature_names]  # input features
y = df["target"]            # what we want to predict

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,     # 20% of the data is kept aside for testing
    random_state=42,   # makes the split repeatable
    stratify=y,        # keeps the class balance equal in both sets
)

print("\n" + "=" * 55)
print("2. TRAIN / TEST SPLIT")
print("=" * 55)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# ---------------------------------------------------------------
# 3. TRAIN A SIMPLE CLASSIFICATION ALGORITHM
# ---------------------------------------------------------------
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)  # the model learns from the training data

print("\n" + "=" * 55)
print("3. MODEL TRAINING")
print("=" * 55)
print("Algorithm: K-Nearest Neighbors (k = 5)")
print("Model trained on the training set.")

# ---------------------------------------------------------------
# 4. EVALUATE ON UNSEEN TEST DATA
# ---------------------------------------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 55)
print("4. EVALUATION")
print("=" * 55)
print(f"Accuracy: {accuracy:.2%}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Save a confusion matrix picture
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=iris.target_names).plot(cmap="Blues")
plt.title("Confusion Matrix - KNN on Iris")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion matrix to confusion_matrix.png")

# Optional: compare with a second simple algorithm
tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
tree_acc = accuracy_score(y_test, tree.predict(X_test))
print(f"\nComparison -> KNN: {accuracy:.2%} | Decision Tree: {tree_acc:.2%}")

# ---------------------------------------------------------------
# 5. PREDICT A NEW FLOWER
# ---------------------------------------------------------------
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=iris.feature_names)
prediction = model.predict(new_flower)[0]
print("\n" + "=" * 55)
print("5. PREDICTING A NEW SAMPLE")
print("=" * 55)
print(f"Measurements: {new_flower.values.tolist()[0]}")
print(f"Predicted species: {iris.target_names[prediction]}")
import pandas as pd
import pickle

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("symptom_dataset.csv")

# ---------------- FEATURES ----------------
X = df[[
    "lump",
    "pain",
    "skin_change",
    "discharge",
    "swelling",
    "redness",
    "nipple_inversion",
    "itching",
    "underarm_lump",
    "breast_size_change"
]]

# ---------------- LABELS ----------------
y = df["diagnosis"]

# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ---------------- MODEL ----------------
model = DecisionTreeClassifier(
    max_depth=6,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

# ---------------- TRAIN ----------------
model.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------
train_pred = model.predict(X_train)

test_pred = model.predict(X_test)

# ---------------- ACCURACY ----------------
train_acc = accuracy_score(y_train, train_pred)

test_acc = accuracy_score(y_test, test_pred)

print("\n----- ACCURACY -----")

print("Training Accuracy:",
      round(train_acc * 100, 2), "%")

print("Testing Accuracy:",
      round(test_acc * 100, 2), "%")

# ---------------- OVERFITTING CHECK ----------------
gap = train_acc - test_acc

print("\n----- OVERFITTING ANALYSIS -----")

if gap > 0.15:
    print("⚠ Model is OVERFITTING")

elif gap > 0.08:
    print("⚠ Slight overfitting detected")

else:
    print("✅ Model is GENERALIZING WELL")

# ---------------- CLASSIFICATION REPORT ----------------
print("\n----- CLASSIFICATION REPORT -----")

print(classification_report(y_test, test_pred))

# ---------------- CONFUSION MATRIX ----------------
print("\n----- CONFUSION MATRIX -----")

print(confusion_matrix(y_test, test_pred))

# ---------------- SAVE ----------------
pickle.dump(model, open("simple_model.pkl", "wb"))

print("\n✅ Symptom model trained & saved")
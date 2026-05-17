import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_csv("breast_cancer_large_dataset.csv")
# -----------------------------
# 2. CLEAN TARGET
# -----------------------------
df["diagnosis"] = df["diagnosis"].astype(str).str.strip()

# Convert ALL labels to binary
df["diagnosis"] = df["diagnosis"].replace({
    "M": 1,
    "B": 0,
    "Malignant": 1,
    "Benign": 0,
    "1": 1,
    "0": 0
})

# Convert safely to numeric
df["diagnosis"] = pd.to_numeric(
    df["diagnosis"],
    errors="coerce"
)

# Remove invalid rows
df = df.dropna(subset=["diagnosis"])

# Final labels
y = df["diagnosis"].astype(int)

print("Unique values:", y.unique())

# -----------------------------
# 3. SELECT FEATURES
# -----------------------------
X = df.select_dtypes(include=["number"])

# Remove target
if "diagnosis" in X.columns:
    X = X.drop("diagnosis", axis=1)

print("Final features:", X.shape[1])
print("Dataset size:", len(X))

# -----------------------------
# 4. TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

# -----------------------------
# 5. SCALE
# -----------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 6. MODEL
# Anti-overfitting settings
# -----------------------------
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=8,
    min_samples_split=8,
    min_samples_leaf=4,
    max_features="sqrt",
    bootstrap=True,
    random_state=42
)

# -----------------------------
# 7. TRAIN
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# 8. PREDICTIONS
# -----------------------------
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# -----------------------------
# 9. ACCURACY
# -----------------------------
train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)

print("\n----- ACCURACY -----")

print("Training Accuracy:",
      round(train_acc * 100, 2), "%")

print("Testing Accuracy:",
      round(test_acc * 100, 2), "%")

# -----------------------------
# 10. OVERFITTING CHECK
# -----------------------------
gap = train_acc - test_acc

print("\n----- OVERFITTING ANALYSIS -----")

if gap > 0.10:
    print("⚠ OVERFITTING DETECTED")

elif gap > 0.05:
    print("⚠ Slight overfitting")

else:
    print("✅ Model is GENERALIZING WELL")

# -----------------------------
# 11. CLASSIFICATION REPORT
# -----------------------------
print("\n----- CLASSIFICATION REPORT -----")

print(classification_report(y_test, test_pred))

# -----------------------------
# 12. CONFUSION MATRIX
# -----------------------------
print("\n----- CONFUSION MATRIX -----")

print(confusion_matrix(y_test, test_pred))

# -----------------------------
# 13. SAVE MODEL
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\n✅ Numeric model trained successfully")
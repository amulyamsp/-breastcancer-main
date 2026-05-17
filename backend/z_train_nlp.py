import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------- LOAD DATASET ----------------
df = pd.read_csv("reports_dataset.csv")

# ---------------- INPUT / OUTPUT ----------------
X = df["report"]
y = df["label"]

# ---------------- TEXT VECTORIZATION ----------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(X)

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ---------------- MODEL ----------------
model = LinearSVC()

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

# ---------------- SAVE MODEL ----------------
pickle.dump(model, open("report_model.pkl", "wb"))

pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\n✅ NLP MODEL READY")
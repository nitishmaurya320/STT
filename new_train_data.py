
import os
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

X = []
y = []

# =====================================
# 1. LOAD CHARACTER DATA
# =====================================

print("Loading character dataset...")

for label in sorted(os.listdir("dataset")):

    folder = os.path.join("dataset", label)

    if not os.path.isdir(folder):
        continue

    count = 0

    for file in os.listdir(folder):

        if file.endswith(".npy"):

            feature = np.load(os.path.join(folder, file))

            if feature.shape != (126,):
                continue

            X.append(feature)
            y.append(label)

            count += 1

    print(f"{label}: {count} samples")


# =====================================
# 2. LOAD WORD DATA
# =====================================

print("\nLoading word dataset...")

for label in sorted(os.listdir("word_dataset")):

    folder = os.path.join("word_dataset", label)

    if not os.path.isdir(folder):
        continue

    count = 0

    for file in os.listdir(folder):

        if file.endswith(".npy"):

            feature = np.load(os.path.join(folder, file))

            if feature.shape != (126,):
                continue

            X.append(feature)
            y.append(label)

            count += 1

    print(f"{label}: {count} samples")


# =====================================
# 3. PREPARE DATA
# =====================================

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("\nX shape:", X.shape)
print("Y shape:", y.shape)

print("\nClasses:", np.unique(y))


# =====================================
# 4. SPLIT DATA
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =====================================
# 5. TRAIN ONE MODEL
# =====================================

print("\nTraining model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# =====================================
# 6. EVALUATE
# =====================================

predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# =====================================
# 7. SAVE MODEL
# =====================================

joblib.dump(model, "model.pkl")
joblib.dump(model.classes_, "labels.pkl")

print("\nTraining Complete!")
print("Saved model.pkl and labels.pkl")

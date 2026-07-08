# ============================================================
# Telecom Crowd Prediction System - Model Training Script
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────
print("=" * 55)
print("  Telecom Crowd Prediction - Model Training")
print("=" * 55)

dataset_path = "telecom_crowd_dataset.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found: {dataset_path}")

df = pd.read_csv(dataset_path)
print(f"\n[1] Dataset loaded successfully.")
print(f"    Shape: {df.shape[0]} rows x {df.shape[1]} columns")

# ─────────────────────────────────────────────
# 2. Remove Duplicates
# ─────────────────────────────────────────────
before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"\n[2] Duplicate rows removed: {before - after}")
print(f"    Remaining rows: {after}")

# ─────────────────────────────────────────────
# 3. Handle Missing Values
# ─────────────────────────────────────────────
missing = df.isnull().sum().sum()
print(f"\n[3] Missing values found: {missing}")
if missing > 0:
    df.dropna(inplace=True)
    print(f"    Rows after dropping NaN: {len(df)}")
else:
    print("    No missing values — dataset is clean.")

# ─────────────────────────────────────────────
# 4. Encode Categorical Columns
# ─────────────────────────────────────────────
# Encode Day_Type: Weekday = 0, Weekend = 1
df["Day_Type"] = df["Day_Type"].map({"Weekday": 0, "Weekend": 1})
print("\n[4] Day_Type encoded: Weekday=0, Weekend=1")

# Encode Crowd_Level using LabelEncoder
le = LabelEncoder()
df["Crowd_Level"] = le.fit_transform(df["Crowd_Level"])
print(f"    Crowd_Level classes: {list(le.classes_)} -> {list(range(len(le.classes_)))}")

# ─────────────────────────────────────────────
# 5. Split Features and Target
# ─────────────────────────────────────────────
X = df[["Current_Users", "Hour", "Day_Type", "Avg_Session_Duration", "Total_Sessions"]]
y = df["Crowd_Level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[5] Train/Test split (80/20):")
print(f"    Training samples : {len(X_train)}")
print(f"    Testing  samples : {len(X_test)}")

# ─────────────────────────────────────────────
# 6. Scale Features
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("\n[6] StandardScaler applied to features.")

# ─────────────────────────────────────────────
# 7. Train Random Forest Classifier
# ─────────────────────────────────────────────
print("\n[7] Training Random Forest Classifier...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)
print("    Training complete.")

# ─────────────────────────────────────────────
# 8. Evaluate Model
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)
cm        = confusion_matrix(y_test, y_pred)

print("\n[8] Model Evaluation Results:")
print(f"    Accuracy  : {accuracy  * 100:.2f}%")
print(f"    Precision : {precision * 100:.2f}%")
print(f"    Recall    : {recall    * 100:.2f}%")
print(f"    F1 Score  : {f1        * 100:.2f}%")

print("\n    Confusion Matrix:")
print(f"    Classes: {list(le.classes_)}")
print(cm)

print("\n    Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ─────────────────────────────────────────────
# 9. Save Model and Scaler
# ─────────────────────────────────────────────
joblib.dump(model,  "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le,     "label_encoder.pkl")

print("[9] Saved files:")
print("    model.pkl")
print("    scaler.pkl")
print("    label_encoder.pkl")
print("\n" + "=" * 55)
print("  Training complete! Run: streamlit run app.py")
print("=" * 55)

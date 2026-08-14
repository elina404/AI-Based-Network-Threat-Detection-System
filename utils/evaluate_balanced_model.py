print("=== BALANCED MODEL EVALUATION STARTED ===")

import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# Step 1: Load Balanced Model
# ==========================================

print("\nLoading balanced model...")

model = joblib.load(
    "dataset/models/random_forest_balanced.pkl"
)

print("Balanced model loaded successfully!")

# ==========================================
# Step 2: Load Label Encoder
# ==========================================

print("\nLoading label encoder...")

encoder = joblib.load(
    "dataset/models/label_encoder.pkl"
)

print("Label encoder loaded successfully!")

# ==========================================
# Step 3: Load Testing Dataset
# ==========================================

print("\nLoading testing dataset...")

X_test = joblib.load(
    "dataset/processed/X_test.pkl"
)

y_test = joblib.load(
    "dataset/processed/y_test.pkl"
)

print("Testing samples :", X_test.shape)
print("Testing labels  :", y_test.shape)

# ==========================================
# Step 4: Generate Predictions
# ==========================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

print("Predictions completed successfully!")

# ==========================================
# Step 5: Calculate Performance
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n========== BALANCED MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("===============================================")

# ==========================================
# Step 6: Classification Report
# ==========================================

target_names = encoder.classes_

report = classification_report(
    y_test,
    y_pred,
    target_names=target_names,
    zero_division=0
)

print("\n========== BALANCED MODEL CLASSIFICATION REPORT ==========")

print(report)

# ==========================================
# Step 7: Confusion Matrix
# ==========================================

matrix = confusion_matrix(
    y_test,
    y_pred
)

print("\n========== BALANCED MODEL CONFUSION MATRIX ==========")

print(matrix)

# ==========================================
# Step 8: Save Evaluation Reports
# ==========================================

with open(
    "reports/balanced_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "========== BALANCED RANDOM FOREST MODEL ==========\n\n"
    )

    file.write(
        f"Accuracy  : {accuracy:.4f}\n"
    )

    file.write(
        f"Precision : {precision:.4f}\n"
    )

    file.write(
        f"Recall    : {recall:.4f}\n"
    )

    file.write(
        f"F1 Score  : {f1:.4f}\n\n"
    )

    file.write(
        "========== CLASSIFICATION REPORT ==========\n"
    )

    file.write(report)


with open(
    "reports/balanced_confusion_matrix.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "========== BALANCED RANDOM FOREST CONFUSION MATRIX ==========\n\n"
    )

    file.write(
        str(matrix)
    )

print("\nBalanced model evaluation reports saved successfully!")

print("\n=== BALANCED MODEL EVALUATION COMPLETED ===")
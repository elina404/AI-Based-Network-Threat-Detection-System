print("=== MODEL EVALUATION STARTED ===")

import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# Step 1: Load trained model
# ==========================================

print("\nLoading trained model...")

model = joblib.load(
    "dataset/models/random_forest_model.pkl"
)

print("Model loaded successfully!")


# ==========================================
# Step 2: Load label encoder
# ==========================================

print("\nLoading label encoder...")

label_encoder = joblib.load(
    "dataset/models/label_encoder.pkl"
)

print("Label encoder loaded successfully!")


# ==========================================
# Step 3: Load testing dataset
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
# Step 4: Make predictions
# ==========================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

print("Predictions completed successfully!")


# ==========================================
# Step 5: Convert encoded labels to names
# ==========================================

y_test_names = label_encoder.inverse_transform(
    y_test
)

y_pred_names = label_encoder.inverse_transform(
    y_pred
)


# ==========================================
# Step 6: Calculate evaluation metrics
# ==========================================

accuracy = accuracy_score(
    y_test_names,
    y_pred_names
)

precision = precision_score(
    y_test_names,
    y_pred_names,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test_names,
    y_pred_names,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test_names,
    y_pred_names,
    average="weighted",
    zero_division=0
)


# ==========================================
# Step 7: Display overall performance
# ==========================================

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("=======================================")


# ==========================================
# Step 8: Classification report
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test_names,
    y_pred_names,
    zero_division=0
)

print(report)


# ==========================================
# Step 9: Confusion matrix
# ==========================================

print("\n========== CONFUSION MATRIX ==========")

matrix = confusion_matrix(
    y_test_names,
    y_pred_names,
    labels=label_encoder.classes_
)

print(matrix)


# ==========================================
# Step 10: Save evaluation results
# ==========================================

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)


# Save classification report

with open(
    "reports/classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("MODEL PERFORMANCE\n")
    file.write("=================\n\n")

    file.write(f"Accuracy  : {accuracy:.4f}\n")
    file.write(f"Precision : {precision:.4f}\n")
    file.write(f"Recall    : {recall:.4f}\n")
    file.write(f"F1 Score  : {f1:.4f}\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write("=====================\n\n")

    file.write(report)


# Save confusion matrix

with open(
    "reports/confusion_matrix.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "CONFUSION MATRIX\n"
    )

    file.write(
        "================\n\n"
    )

    file.write(
        matrix.__str__()
    )


print("\nEvaluation reports saved successfully!")

print("\n=== MODEL EVALUATION COMPLETED ===")
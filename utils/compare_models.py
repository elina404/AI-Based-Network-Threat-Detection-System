print("=== MODEL COMPARISON STARTED ===")

import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# Step 1: Load Testing Dataset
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
# Step 2: Load Original Model
# ==========================================

print("\nLoading original Random Forest model...")

original_model = joblib.load(
    "dataset/models/random_forest_model.pkl"
)

print("Original model loaded successfully!")


# ==========================================
# Step 3: Load Balanced Model
# ==========================================

print("\nLoading balanced Random Forest model...")

balanced_model = joblib.load(
    "dataset/models/random_forest_balanced.pkl"
)

print("Balanced model loaded successfully!")


# ==========================================
# Step 4: Original Model Predictions
# ==========================================

print("\nGenerating original model predictions...")

original_predictions = original_model.predict(
    X_test
)

print("Original predictions completed!")


# ==========================================
# Step 5: Balanced Model Predictions
# ==========================================

print("\nGenerating balanced model predictions...")

balanced_predictions = balanced_model.predict(
    X_test
)

print("Balanced predictions completed!")


# ==========================================
# Step 6: Calculate Original Metrics
# ==========================================

original_accuracy = accuracy_score(
    y_test,
    original_predictions
)

original_precision = precision_score(
    y_test,
    original_predictions,
    average="weighted",
    zero_division=0
)

original_recall = recall_score(
    y_test,
    original_predictions,
    average="weighted",
    zero_division=0
)

original_f1 = f1_score(
    y_test,
    original_predictions,
    average="weighted",
    zero_division=0
)


# ==========================================
# Step 7: Calculate Balanced Metrics
# ==========================================

balanced_accuracy = accuracy_score(
    y_test,
    balanced_predictions
)

balanced_precision = precision_score(
    y_test,
    balanced_predictions,
    average="weighted",
    zero_division=0
)

balanced_recall = recall_score(
    y_test,
    balanced_predictions,
    average="weighted",
    zero_division=0
)

balanced_f1 = f1_score(
    y_test,
    balanced_predictions,
    average="weighted",
    zero_division=0
)


# ==========================================
# Step 8: Display Comparison
# ==========================================

print("\n==============================================")
print("       ORIGINAL vs BALANCED RANDOM FOREST")
print("==============================================")

print(
    f"{'Metric':<15}"
    f"{'Original':>15}"
    f"{'Balanced':>15}"
)

print("----------------------------------------------")

print(
    f"{'Accuracy':<15}"
    f"{original_accuracy:>15.4f}"
    f"{balanced_accuracy:>15.4f}"
)

print(
    f"{'Precision':<15}"
    f"{original_precision:>15.4f}"
    f"{balanced_precision:>15.4f}"
)

print(
    f"{'Recall':<15}"
    f"{original_recall:>15.4f}"
    f"{balanced_recall:>15.4f}"
)

print(
    f"{'F1 Score':<15}"
    f"{original_f1:>15.4f}"
    f"{balanced_f1:>15.4f}"
)

print("==============================================")


# ==========================================
# Step 9: Calculate Differences
# ==========================================

print("\n========== PERFORMANCE DIFFERENCE ==========")

print(
    f"Accuracy difference  : "
    f"{balanced_accuracy - original_accuracy:+.4f}"
)

print(
    f"Precision difference : "
    f"{balanced_precision - original_precision:+.4f}"
)

print(
    f"Recall difference    : "
    f"{balanced_recall - original_recall:+.4f}"
)

print(
    f"F1 difference        : "
    f"{balanced_f1 - original_f1:+.4f}"
)

print("============================================")


# ==========================================
# Step 10: Save Comparison Report
# ==========================================

report_path = (
    "reports/model_comparison.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "==============================================\n"
    )

    file.write(
        "       ORIGINAL vs BALANCED RANDOM FOREST\n"
    )

    file.write(
        "==============================================\n\n"
    )

    file.write(
        f"{'Metric':<15}"
        f"{'Original':>15}"
        f"{'Balanced':>15}\n"
    )

    file.write(
        "----------------------------------------------\n"
    )

    file.write(
        f"{'Accuracy':<15}"
        f"{original_accuracy:>15.4f}"
        f"{balanced_accuracy:>15.4f}\n"
    )

    file.write(
        f"{'Precision':<15}"
        f"{original_precision:>15.4f}"
        f"{balanced_precision:>15.4f}\n"
    )

    file.write(
        f"{'Recall':<15}"
        f"{original_recall:>15.4f}"
        f"{balanced_recall:>15.4f}\n"
    )

    file.write(
        f"{'F1 Score':<15}"
        f"{original_f1:>15.4f}"
        f"{balanced_f1:>15.4f}\n"
    )

    file.write(
        "\n========== PERFORMANCE DIFFERENCE ==========\n\n"
    )

    file.write(
        f"Accuracy difference  : "
        f"{balanced_accuracy - original_accuracy:+.4f}\n"
    )

    file.write(
        f"Precision difference : "
        f"{balanced_precision - original_precision:+.4f}\n"
    )

    file.write(
        f"Recall difference    : "
        f"{balanced_recall - original_recall:+.4f}\n"
    )

    file.write(
        f"F1 difference        : "
        f"{balanced_f1 - original_f1:+.4f}\n"
    )


print(
    f"\nComparison report saved to: {report_path}"
)

print("\n=== MODEL COMPARISON COMPLETED ===")
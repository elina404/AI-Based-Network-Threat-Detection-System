print("=== PRECISION-RECALL ANALYSIS STARTED ===")

from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)
from sklearn.preprocessing import label_binarize


# ==========================================
# Step 1: Load trained Random Forest model
# ==========================================

print("\nLoading trained Random Forest model...")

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

print("Testing dataset loaded successfully!")
print("Testing samples :", X_test.shape[0])
print("Number of features:", X_test.shape[1])


# ==========================================
# Step 4: Generate probability predictions
# ==========================================

print("\nGenerating prediction probabilities...")

y_score = model.predict_proba(X_test)

print("Prediction probabilities generated!")
print("Probability shape:", y_score.shape)


# ==========================================
# Step 5: Load class names
# ==========================================

class_names = label_encoder.classes_

print("\nNumber of classes:", len(class_names))


# ==========================================
# Step 6: Convert labels to binary format
# ==========================================

print("\nConverting labels to binary format...")

y_test_bin = label_binarize(
    y_test,
    classes=np.arange(len(class_names))
)

print("Label conversion completed!")


# ==========================================
# Step 7: Calculate Precision-Recall curves
# ==========================================

print("\nCalculating Precision-Recall curves...")

precision = {}
recall = {}
average_precision = {}

for i in range(len(class_names)):

    precision[i], recall[i], _ = precision_recall_curve(
        y_test_bin[:, i],
        y_score[:, i]
    )

    average_precision[i] = average_precision_score(
        y_test_bin[:, i],
        y_score[:, i]
    )

print("Precision-Recall curves calculated successfully!")


# ==========================================
# Step 8: Calculate macro and weighted AP
# ==========================================

macro_ap = average_precision_score(
    y_test_bin,
    y_score,
    average="macro"
)

weighted_ap = average_precision_score(
    y_test_bin,
    y_score,
    average="weighted"
)


print("\n========== PRECISION-RECALL PERFORMANCE ==========")

print(
    f"Macro Average Precision    : {macro_ap:.4f}"
)

print(
    f"Weighted Average Precision : {weighted_ap:.4f}"
)

print("===================================================")


# ==========================================
# Step 9: Display per-class Average Precision
# ==========================================

print("\n========== PER-CLASS AVERAGE PRECISION ==========")

for i, class_name in enumerate(class_names):

    print(
        f"{i:2} | {class_name:<30} | "
        f"{average_precision[i]:.4f}"
    )

print("=================================================")


# ==========================================
# Step 10: Create reports folder
# ==========================================

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# Step 11: Save text report
# ==========================================

report_file = (
    "reports/precision_recall_report.txt"
)

with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "PRECISION-RECALL ANALYSIS REPORT\n"
    )

    file.write(
        "================================\n\n"
    )

    file.write(
        f"Macro Average Precision    : "
        f"{macro_ap:.4f}\n"
    )

    file.write(
        f"Weighted Average Precision : "
        f"{weighted_ap:.4f}\n\n"
    )

    file.write(
        "Per-Class Average Precision\n"
    )

    file.write(
        "----------------------------\n"
    )

    for i, class_name in enumerate(class_names):

        file.write(
            f"{class_name}: "
            f"{average_precision[i]:.4f}\n"
        )


print(
    f"\nPrecision-Recall report saved to: "
    f"{report_file}"
)


# ==========================================
# Step 12: Create PR curve visualization
# ==========================================

print("\nCreating Precision-Recall visualization...")

plt.figure(
    figsize=(14, 10)
)


for i, class_name in enumerate(class_names):

    plt.plot(
        recall[i],
        precision[i],
        linewidth=1.5,
        label=(
            f"{class_name} "
            f"(AP = {average_precision[i]:.3f})"
        )
    )


# ==========================================
# Step 13: Configure chart
# ==========================================

plt.xlabel(
    "Recall"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "Multiclass Precision-Recall Curves - Random Forest"
)

plt.legend(
    loc="lower left",
    fontsize=7
)

plt.grid(
    alpha=0.3
)

plt.xlim(
    0,
    1
)

plt.ylim(
    0,
    1.05
)

plt.tight_layout()


# ==========================================
# Step 14: Save visualization
# ==========================================

pr_chart = (
    "reports/precision_recall_multiclass.png"
)

plt.savefig(
    pr_chart,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    f"Precision-Recall chart saved to: "
    f"{pr_chart}"
)


print(
    "\n=== PRECISION-RECALL ANALYSIS COMPLETED ==="
)
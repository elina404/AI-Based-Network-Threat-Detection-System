print("=== ROC-AUC ANALYSIS STARTED ===")

from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    auc,
    roc_auc_score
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
# Step 5: Get class names
# ==========================================

class_names = label_encoder.classes_

print("\nNumber of classes:", len(class_names))

print("\nClasses:")

for index, class_name in enumerate(class_names):
    print(f"{index:2} | {class_name}")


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
# Step 7: Calculate ROC curves
# ==========================================

print("\nCalculating ROC curves...")

fpr = {}
tpr = {}
roc_auc = {}

for i in range(len(class_names)):

    fpr[i], tpr[i], _ = roc_curve(
        y_test_bin[:, i],
        y_score[:, i]
    )

    roc_auc[i] = auc(
        fpr[i],
        tpr[i]
    )


print("ROC curves calculated successfully!")


# ==========================================
# Step 8: Calculate macro ROC-AUC
# ==========================================

print("\nCalculating multiclass ROC-AUC...")

macro_auc = roc_auc_score(
    y_test_bin,
    y_score,
    average="macro",
    multi_class="ovr"
)

weighted_auc = roc_auc_score(
    y_test_bin,
    y_score,
    average="weighted",
    multi_class="ovr"
)

print("\n========== ROC-AUC PERFORMANCE ==========")

print(
    f"Macro ROC-AUC    : {macro_auc:.4f}"
)

print(
    f"Weighted ROC-AUC : {weighted_auc:.4f}"
)

print("=========================================")


# ==========================================
# Step 9: Display per-class ROC-AUC
# ==========================================

print("\n========== PER-CLASS ROC-AUC ==========")

for i, class_name in enumerate(class_names):

    print(
        f"{i:2} | {class_name:<30} | "
        f"{roc_auc[i]:.4f}"
    )

print("=======================================")


# ==========================================
# Step 10: Create reports folder
# ==========================================

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# Step 11: Save ROC-AUC text report
# ==========================================

report_file = (
    "reports/roc_auc_report.txt"
)

with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "ROC-AUC ANALYSIS REPORT\n"
    )

    file.write(
        "=======================\n\n"
    )

    file.write(
        f"Macro ROC-AUC    : "
        f"{macro_auc:.4f}\n"
    )

    file.write(
        f"Weighted ROC-AUC : "
        f"{weighted_auc:.4f}\n\n"
    )

    file.write(
        "Per-Class ROC-AUC\n"
    )

    file.write(
        "-----------------\n"
    )

    for i, class_name in enumerate(class_names):

        file.write(
            f"{class_name}: "
            f"{roc_auc[i]:.4f}\n"
        )


print(
    f"\nROC-AUC report saved to: "
    f"{report_file}"
)


# ==========================================
# Step 12: Create ROC curve visualization
# ==========================================

print("\nCreating ROC curve visualization...")

plt.figure(
    figsize=(14, 10)
)


# Plot each class

for i, class_name in enumerate(class_names):

    plt.plot(
        fpr[i],
        tpr[i],
        linewidth=1.5,
        label=(
            f"{class_name} "
            f"(AUC = {roc_auc[i]:.3f})"
        )
    )


# Random classifier reference line

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1
)


# ==========================================
# Step 13: Configure chart
# ==========================================

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "Multiclass ROC Curves - Random Forest"
)

plt.legend(
    loc="lower right",
    fontsize=7
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()


# ==========================================
# Step 14: Save ROC curve chart
# ==========================================

roc_chart = (
    "reports/roc_auc_multiclass.png"
)

plt.savefig(
    roc_chart,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    f"ROC curve chart saved to: "
    f"{roc_chart}"
)


print(
    "\n=== ROC-AUC ANALYSIS COMPLETED ==="
)
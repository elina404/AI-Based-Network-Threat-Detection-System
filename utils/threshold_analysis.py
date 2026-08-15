print("=== THRESHOLD ANALYSIS STARTED ===")

import joblib
import numpy as np

from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score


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
# Step 4: Generate probabilities
# ==========================================

print("\nGenerating prediction probabilities...")

y_prob = model.predict_proba(X_test)

print("Prediction probabilities generated!")
print("Probability shape:", y_prob.shape)


# ==========================================
# Step 5: Default predictions
# ==========================================

default_predictions = np.argmax(
    y_prob,
    axis=1
)

print("\nDefault predictions generated successfully!")


# ==========================================
# Step 6: Confidence analysis
# ==========================================

print("\n========== CONFIDENCE ANALYSIS ==========")

max_confidence = np.max(
    y_prob,
    axis=1
)

print(
    f"Average confidence : "
    f"{np.mean(max_confidence):.4f}"
)

print(
    f"Minimum confidence : "
    f"{np.min(max_confidence):.4f}"
)

print(
    f"Maximum confidence : "
    f"{np.max(max_confidence):.4f}"
)

print(
    f"Median confidence  : "
    f"{np.median(max_confidence):.4f}"
)

print("=========================================")


# ==========================================
# Step 7: Confidence threshold analysis
# ==========================================

print("\n========== CONFIDENCE THRESHOLD ANALYSIS ==========")

thresholds = [
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    0.99
]

threshold_results = []


for threshold in thresholds:

    confident_mask = (
        max_confidence >= threshold
    )

    coverage = np.mean(
        confident_mask
    )

    number_confident = np.sum(
        confident_mask
    )

    if number_confident > 0:

        confident_true = y_test[
            confident_mask
        ]

        confident_pred = default_predictions[
            confident_mask
        ]

        precision = precision_score(
            confident_true,
            confident_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            confident_true,
            confident_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            confident_true,
            confident_pred,
            average="weighted",
            zero_division=0
        )

    else:

        precision = 0
        recall = 0
        f1 = 0


    threshold_results.append(
        (
            threshold,
            number_confident,
            coverage,
            precision,
            recall,
            f1
        )
    )


    print(
        f"Threshold {threshold:.2f} | "
        f"Samples {number_confident:6} | "
        f"Coverage {coverage:.4f} | "
        f"Precision {precision:.4f} | "
        f"Recall {recall:.4f} | "
        f"F1 {f1:.4f}"
    )


print("====================================================")


# ==========================================
# Step 8: Save threshold report
# ==========================================

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)

report_file = (
    "reports/threshold_analysis.txt"
)


with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "THRESHOLD ANALYSIS REPORT\n"
    )

    file.write(
        "=========================\n\n"
    )

    file.write(
        f"Average confidence : "
        f"{np.mean(max_confidence):.4f}\n"
    )

    file.write(
        f"Minimum confidence : "
        f"{np.min(max_confidence):.4f}\n"
    )

    file.write(
        f"Maximum confidence : "
        f"{np.max(max_confidence):.4f}\n"
    )

    file.write(
        f"Median confidence  : "
        f"{np.median(max_confidence):.4f}\n\n"
    )

    file.write(
        "Threshold Results\n"
    )

    file.write(
        "-----------------\n"
    )

    file.write(
        "Threshold | Samples | Coverage | "
        "Precision | Recall | F1\n"
    )

    for result in threshold_results:

        threshold, samples, coverage, precision, recall, f1 = result

        file.write(
            f"{threshold:.2f} | "
            f"{samples} | "
            f"{coverage:.4f} | "
            f"{precision:.4f} | "
            f"{recall:.4f} | "
            f"{f1:.4f}\n"
        )


print(
    f"\nThreshold report saved to: "
    f"{report_file}"
)


print(
    "\n=== THRESHOLD ANALYSIS COMPLETED ==="
)
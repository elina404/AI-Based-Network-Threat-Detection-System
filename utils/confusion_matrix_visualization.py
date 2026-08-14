print("=== CONFUSION MATRIX VISUALIZATION STARTED ===")

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# ==========================================
# Step 1: Load trained model
# ==========================================

print("\nLoading trained Random Forest model...")

model = joblib.load(
    "dataset/models/random_forest_model.pkl"
)

print("Model loaded successfully!")


# ==========================================
# Step 2: Load testing dataset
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
# Step 3: Generate predictions
# ==========================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

print("Predictions generated successfully!")


# ==========================================
# Step 4: Generate confusion matrix
# ==========================================

print("\nCalculating confusion matrix...")

cm = confusion_matrix(
    y_test,
    y_pred
)

print("Confusion matrix calculated successfully!")


# ==========================================
# Step 5: Create reports folder
# ==========================================

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# Step 6: Create confusion matrix visualization
# ==========================================

print("\nCreating confusion matrix chart...")

plt.figure(
    figsize=(14, 12)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Random Forest Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)

plt.colorbar()


# ==========================================
# Step 7: Add values inside cells
# ==========================================

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=7
        )


# ==========================================
# Step 8: Add class labels
# ==========================================

class_labels = [
    "Benign",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack Brute Force",
    "Web Attack SQL Injection",
    "Web Attack XSS"
]

plt.xticks(
    range(len(class_labels)),
    class_labels,
    rotation=90,
    fontsize=8
)

plt.yticks(
    range(len(class_labels)),
    class_labels,
    fontsize=8
)


# ==========================================
# Step 9: Improve layout
# ==========================================

plt.tight_layout()


# ==========================================
# Step 10: Save chart
# ==========================================

output_file = (
    "reports/confusion_matrix.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"\nConfusion matrix chart saved successfully!"
)

print(
    f"Location: {output_file}"
)


print("\n=== CONFUSION MATRIX VISUALIZATION COMPLETED ===")
print("=== CLASS DISTRIBUTION ANALYSIS STARTED ===")

import joblib
import matplotlib.pyplot as plt
from collections import Counter


# ==========================================
# Step 1: Load Training Labels
# ==========================================

print("\nLoading training labels...")

y_train = joblib.load(
    "dataset/processed/y_train.pkl"
)

print("Training labels loaded successfully!")
print("Total training samples:", len(y_train))


# ==========================================
# Step 2: Load Label Encoder
# ==========================================

print("\nLoading label encoder...")

encoder = joblib.load(
    "dataset/models/label_encoder.pkl"
)

print("Label encoder loaded successfully!")


# ==========================================
# Step 3: Count Classes
# ==========================================

class_counts = Counter(y_train)


# ==========================================
# Step 4: Display Distribution
# ==========================================

print("\n========== TRAINING CLASS DISTRIBUTION ==========")

class_names = []
counts = []

for class_id, class_name in enumerate(encoder.classes_):

    count = class_counts.get(class_id, 0)

    percentage = (count / len(y_train)) * 100

    class_names.append(class_name)
    counts.append(count)

    print(
        f"{class_id:2d} | "
        f"{class_name:<30} | "
        f"{count:>8} samples | "
        f"{percentage:>6.2f}%"
    )

print("=================================================")


# ==========================================
# Step 5: Create Bar Chart
# ==========================================

plt.figure(figsize=(14, 8))

plt.bar(
    class_names,
    counts
)

plt.title(
    "Training Dataset Class Distribution"
)

plt.xlabel(
    "Attack Class"
)

plt.ylabel(
    "Number of Samples"
)

plt.xticks(
    rotation=45,
    ha="right"
)

plt.tight_layout()


# ==========================================
# Step 6: Save Chart
# ==========================================

plt.savefig(
    "reports/class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

print(
    "\nClass distribution chart saved successfully!"
)

plt.show()


# ==========================================
# Summary
# ==========================================

print("\nNumber of classes:", len(encoder.classes_))
print("Total training samples:", len(y_train))

print(
    "\n=== CLASS DISTRIBUTION ANALYSIS COMPLETED ==="
)
print("=== TRAINING vs TESTING CLASS DISTRIBUTION ===")

import joblib
from collections import Counter


# ==========================================
# Load Training Labels
# ==========================================

y_train = joblib.load(
    "dataset/processed/y_train.pkl"
)


# ==========================================
# Load Testing Labels
# ==========================================

y_test = joblib.load(
    "dataset/processed/y_test.pkl"
)


# ==========================================
# Load Label Encoder
# ==========================================

encoder = joblib.load(
    "dataset/models/label_encoder.pkl"
)


# ==========================================
# Count Classes
# ==========================================

train_counts = Counter(y_train)
test_counts = Counter(y_test)


# ==========================================
# Display Comparison
# ==========================================

print("\n==============================================================")
print("Class                     Training        Testing       Total")
print("==============================================================")


for class_id, class_name in enumerate(encoder.classes_):

    train_count = train_counts.get(class_id, 0)
    test_count = test_counts.get(class_id, 0)

    total_count = train_count + test_count

    print(
        f"{class_name:<28}"
        f"{train_count:>10}"
        f"{test_count:>15}"
        f"{total_count:>13}"
    )


print("==============================================================")

print("\nTraining samples:", len(y_train))
print("Testing samples :", len(y_test))
print("Total samples   :", len(y_train) + len(y_test))

print("\n=== ANALYSIS COMPLETED ===")
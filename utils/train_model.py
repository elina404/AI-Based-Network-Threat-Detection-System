print("=== TRAIN MODEL SCRIPT STARTED ===")

from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier


# ==========================================
# Step 1: Load processed dataset
# ==========================================

print("\nLoading processed dataset...")

X_train = joblib.load(
    "dataset/processed/X_train.pkl"
)

y_train = joblib.load(
    "dataset/processed/y_train.pkl"
)

print("Training samples :", X_train.shape)
print("Training labels  :", y_train.shape)
print("Number of features:", X_train.shape[1])


# ==========================================
# Step 2: Train Random Forest
# ==========================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)

print("\nModel trained successfully!")


# ==========================================
# Step 3: Display model information
# ==========================================

print("\n========== MODEL INFORMATION ==========")

print("Model type :", type(model).__name__)

print("Number of trees :", model.n_estimators)

print("Number of features :", model.n_features_in_)

print("Number of classes :", len(model.classes_))

print("Classes :", model.classes_)

print("=======================================")


# ==========================================
# Step 4: Create models folder
# ==========================================

Path("dataset/models").mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# Step 5: Save trained model
# ==========================================

joblib.dump(
    model,
    "dataset/models/random_forest_balanced.pkl"
)

print("\nModel saved successfully!")

print("\n=== TRAIN MODEL SCRIPT COMPLETED ===")
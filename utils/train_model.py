print("=== TRAIN MODEL SCRIPT STARTED ===")

from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier

print("Loading processed dataset...")

# Load processed datasets
X_train = joblib.load("dataset/processed/X_train.pkl")
y_train = joblib.load("dataset/processed/y_train.pkl")

print("Training samples:", X_train.shape)
print("Labels:", y_train.shape)

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model trained successfully!")

# Create models folder if it doesn't exist
Path("dataset/models").mkdir(parents=True, exist_ok=True)

# Save model
joblib.dump(
    model,
    "dataset/models/random_forest_model.pkl"
)

print("Model saved successfully!")
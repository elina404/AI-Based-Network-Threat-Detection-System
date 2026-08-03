from pathlib import Path
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

print("Loading trained model...")

# Load trained model
model = joblib.load("dataset/models/random_forest_model.pkl")

print("Loading testing dataset...")

# Load testing data
X_test = joblib.load("dataset/processed/X_test.pkl")
y_test = joblib.load("dataset/processed/y_test.pkl")

print("Making predictions...")

# Predict
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

# Display evaluation metrics
print("\n==============================")
print("Model Evaluation")
print("==============================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# Create reports folder
Path("reports").mkdir(parents=True, exist_ok=True)

# Save evaluation metrics
with open("reports/evaluation.txt", "w") as file:
    file.write("AI-Based Network Threat Detection System\n")
    file.write("Random Forest Evaluation Results\n")
    file.write("=" * 40 + "\n\n")
    file.write(f"Accuracy : {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall   : {recall:.4f}\n")
    file.write(f"F1 Score : {f1:.4f}\n")

# Generate classification report
report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\n==============================")
print("Classification Report")
print("==============================")
print(report)

# Save classification report
with open("reports/classification_report.txt", "w") as file:
    file.write(report)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\n==============================")
print("Confusion Matrix")
print("==============================")
print(cm)

# Save confusion matrix
with open("reports/confusion_matrix.txt", "w") as file:
    file.write(str(cm))

print("\n=========================================")
print("Evaluation reports saved successfully!")
print("Location: reports/")
print("=========================================")
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# =====================================================
# Load Trained AI Model
# =====================================================

MODEL_PATH = "dataset/models/random_forest_model.pkl"
LABEL_ENCODER_PATH = "dataset/models/label_encoder.pkl"

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

print("✅ AI Model Loaded Successfully!")
print("✅ Label Encoder Loaded Successfully!")

# =====================================================
# Upload Folder
# =====================================================

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# =====================================================
# Home Page
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")

# =====================================================
# Prediction Page
# =====================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    prediction_summary = None
    total_records = 0
    total_attack_types = 0

    if request.method == "POST":

        file = request.files.get("dataset")

        if file and file.filename != "":

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(filepath)

            # ===========================================
            # Read CSV Dataset
            # ===========================================

            df = pd.read_csv(filepath)

            print("\n========== Uploaded Dataset ==========")
            print(df.columns.tolist())

            # Remove Label column if available

            if "Label" in df.columns:
                df = df.drop(columns=["Label"])

            print(f"\nFeatures used for prediction: {df.shape[1]}")

            # ===========================================
            # AI Prediction
            # ===========================================

            predictions = model.predict(df)

            attack_names = label_encoder.inverse_transform(predictions)

            print("\nPrediction Completed Successfully!")

            print("\nFirst 10 Predictions:")
            print(attack_names[:10])

            # ===========================================
            # Prediction Summary
            # ===========================================

            summary = pd.Series(attack_names).value_counts()

            prediction_summary = summary.reset_index()

            prediction_summary.columns = [
                "Attack Type",
                "Count"
            ]

            total_records = len(attack_names)

            total_attack_types = len(summary)

    return render_template(
        "predict.html",
        prediction_summary=(
            prediction_summary.to_html(
                classes="table",
                index=False
            )
            if prediction_summary is not None
            else None
        ),
        total_records=total_records,
        total_attack_types=total_attack_types
    )

# =====================================================
# Run Flask
# =====================================================

if __name__ == "__main__":
    app.run(debug=True)
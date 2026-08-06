from expected_columns import EXPECTED_COLUMNS
from flask import Flask, render_template, request, send_file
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

    chart_labels = []
    chart_values = []

    error = None

    if request.method == "POST":

        file = request.files.get("dataset")

        if file and file.filename != "":

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(filepath)

            try:

                # ===========================================
                # Read CSV Dataset
                # ===========================================

                df = pd.read_csv(filepath)

                print("\n========== Uploaded Dataset ==========")
                print(df.columns.tolist())

                # ===========================================
                # Remove Label Column (if available)
                # ===========================================

                if "Label" in df.columns:
                    df = df.drop(columns=["Label"])

                # ===========================================
                # Validate Dataset Columns
                # ===========================================

                missing_columns = [
                    column
                    for column in EXPECTED_COLUMNS
                    if column not in df.columns
                ]

                if missing_columns:
                    raise ValueError(
                        "Invalid dataset.\n\nMissing columns:\n"
                        + "\n".join(missing_columns)
                    )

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
                # Create Prediction Report
                # ===========================================

                result_df = pd.DataFrame({
                    "Prediction": attack_names
                })

                REPORT_FILE = "prediction_report.csv"

                result_df.to_csv(
                    REPORT_FILE,
                    index=False
                )

                print("✅ Prediction Report Saved!")

                # ===========================================
                # Prediction Summary
                # ===========================================

                summary = result_df["Prediction"].value_counts()

                prediction_summary = summary.reset_index()

                prediction_summary.columns = [
                    "Attack Type",
                    "Count"
                ]

                # ===========================================
                # Data for Charts
                # ===========================================

                chart_labels = prediction_summary["Attack Type"].tolist()

                chart_values = prediction_summary["Count"].tolist()

                total_records = len(result_df)

                total_attack_types = len(summary)

            except Exception as e:

                error = str(e)

                print(f"\n❌ {error}")

    return render_template(
        "predict.html",

        prediction_summary=(
            prediction_summary.to_html(
                classes="table table-bordered table-striped table-hover",
                index=False
            )
            if prediction_summary is not None
            else None
        ),

        total_records=total_records,

        total_attack_types=total_attack_types,

        model_name="Random Forest",

        accuracy="99.85%",

        chart_labels=chart_labels,

        chart_values=chart_values,

        error=error
    )


# =====================================================
# Download Prediction Report
# =====================================================

@app.route("/download-report")
def download_report():

    report = "prediction_report.csv"

    if os.path.exists(report):
        return send_file(
            report,
            as_attachment=True
        )

    return "No prediction report found."


# =====================================================
# Run Flask
# =====================================================

if __name__ == "__main__":
    app.run(debug=True)
from expected_columns import EXPECTED_COLUMNS
from flask import Flask, render_template, request, send_file
import pandas as pd
import joblib
import os

# =====================================================
# Flask App
# =====================================================

app = Flask(__name__)

# =====================================================
# Load AI Model
# =====================================================

MODEL_PATH = "dataset/models/random_forest_model.pkl"
LABEL_ENCODER_PATH = "dataset/models/label_encoder.pkl"

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

print("===================================")
print(" AI Model Loaded Successfully")
print(" Label Encoder Loaded Successfully")
print("===================================")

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

    benign_count = 0

    attack_count = 0

    most_common_attack = "N/A"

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

                # ==========================================
                # Read Uploaded CSV
                # ==========================================

                df = pd.read_csv(filepath)

                print("\n========== Uploaded Dataset ==========")
                print(df.columns.tolist())

                # ==========================================
                # Dataset Validation
                # ==========================================

                missing_columns = [
                    column
                    for column in EXPECTED_COLUMNS
                    if column not in df.columns
                ]

                if missing_columns:

                    raise ValueError(
                        "Invalid Dataset!\n\nMissing Columns:\n\n"
                        + "\n".join(missing_columns)
                    )

                # ==========================================
                # Remove Label Column
                # ==========================================

                if "Label" in df.columns:

                    df = df.drop(columns=["Label"])

                print(f"\nFeatures Used : {df.shape[1]}")

                # ==========================================
                # AI Prediction
                # ==========================================

                predictions = model.predict(df)

                attack_names = label_encoder.inverse_transform(
                    predictions
                )

                print("\nPrediction Completed Successfully!")

                print("\nFirst 10 Predictions:")

                print(attack_names[:10])

                # ==========================================
                # Create Prediction Report
                # ==========================================

                # ==========================================
                # Create Threat Level
                # ==========================================

                threat_levels = []

                for attack in attack_names:

                    if attack.upper() == "BENIGN":
                        threat_levels.append("Low")

                    elif attack.upper() in [
                        "DOS HULK",
                        "DDOS",
                        "PORTSCAN",
                        "BOT",
                        "BRUTE FORCE"
                    ]:
                        threat_levels.append("High")

                    else:
                        threat_levels.append("Medium")


                # ==========================================
                # Create Prediction Report
                # ==========================================

                result_df = pd.DataFrame({

                    "Row": range(1, len(attack_names) + 1),

                    "Prediction": attack_names,

                    "Threat Level": threat_levels

                })

                REPORT_FILE = os.path.join(
                "reports",
                "prediction_report.csv"
             )

                result_df.to_csv(
                    REPORT_FILE,
                    index=False
                )

                print("\nPrediction Report Saved Successfully!")

                # ==========================================
                # Generate Prediction Summary
                # ==========================================

                summary = result_df["Prediction"].value_counts()

                prediction_summary = summary.reset_index()

                prediction_summary.columns = [

                    "Attack Type",

                    "Count"

                ]

                # ==========================================
                # Dashboard Statistics
                # ==========================================

                total_records = len(result_df)

                total_attack_types = len(summary)

                benign_count = int(summary.get("Benign", 0))

                attack_count = total_records - benign_count

                if len(summary) > 0:

                    most_common_attack = summary.idxmax()

                else:

                    most_common_attack = "N/A"

                # ==========================================
                # Chart Data
                # ==========================================

                chart_labels = prediction_summary[
                    "Attack Type"
                ].tolist()

                chart_values = prediction_summary[
                    "Count"
                ].tolist()

            except Exception as e:

                error = str(e)

                print("\n========== ERROR ==========")

                print(error)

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

        benign_count=benign_count,

        attack_count=attack_count,

        most_common_attack=most_common_attack,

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

    report = os.path.join(
        "reports",
        "prediction_report.csv"
    )
    if os.path.exists(report):

        return send_file(
            report,
            as_attachment=True,
            download_name="prediction_report.csv"
        )

    return "Prediction report not found.", 404


# =====================================================
# Run Flask Application
# =====================================================

if __name__ == "__main__":

    print("Starting Flask server...")

    app.run(debug=True)
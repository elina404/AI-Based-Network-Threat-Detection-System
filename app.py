from expected_columns import EXPECTED_COLUMNS
from flask import Flask, render_template, request, send_file
import pandas as pd
import joblib
import os
import glob
from datetime import datetime
from utils.dashboard_analytics import get_dashboard_analytics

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
# Dashboard Analytics
# =====================================================

@app.route("/analytics")
def analytics():
    dashboard_data = get_dashboard_analytics()

    return render_template(
        "analytics.html",
        evaluation=dashboard_data["evaluation"],
        roc_auc=dashboard_data["roc_auc"],
        feature_importance=dashboard_data["feature_importance"],
        latest_prediction=dashboard_data["latest_prediction"],
        attack_distribution=dashboard_data["attack_distribution"],
        attack_risk_ranking=dashboard_data["attack_risk_ranking"],
        confidence_review=dashboard_data["confidence_review"],
        threat_level_distribution=dashboard_data["threat_level_distribution"],
        prediction_history=dashboard_data["prediction_history"],
        prediction_comparison=dashboard_data["prediction_comparison"]
    )


# =====================================================
# Prediction Page
# =====================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    # Dashboard statistics
    high_threat_count = 0
    medium_threat_count = 0
    low_threat_count = 0

    # Confidence statistics
    high_confidence_count = 0
    medium_confidence_count = 0
    low_confidence_count = 0

    # Review statistics
    review_required_count = 0

    # Your existing variables below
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
                # Dataset Information
                # ==========================================

                print("\n========== Dataset Information ==========")

                print("Rows       :", df.shape[0])
                print("Columns    :", df.shape[1])

                print("\nFirst 5 Records:")
                print(df.head())

                print("\nDataset Data Types:")
                print(df.dtypes)

                print("\nMissing Values:")
                print(df.isnull().sum().sum())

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



                # ==========================================
                # Arrange Features in Expected Order
                # ==========================================

                df = df[EXPECTED_COLUMNS]

                print(f"\nFeatures Used : {df.shape[1]}")

                print("\nFeature Order Verified Successfully!")


                # ==========================================
                # AI Prediction
                # ==========================================

                predictions = model.predict(df)

                # Get prediction probabilities
                prediction_probabilities = model.predict_proba(df)

                # Get confidence of the predicted class
                prediction_confidence = prediction_probabilities.max(axis=1)

                attack_names = label_encoder.inverse_transform(
                    predictions
                )

                # ==========================================
                # Prediction Confidence Status
                # ==========================================

                confidence_status = []

                for confidence in prediction_confidence:

                    if confidence >= 0.90:
                        confidence_status.append("High")

                    elif confidence >= 0.70:
                        confidence_status.append("Medium")

                    else:
                        confidence_status.append("Low")

                print("\nPrediction Completed Successfully!")

                print("\nFirst 10 Predictions:")
                print(attack_names[:10])

                print("\nFirst 10 Confidence Scores:")
                print(
                    (prediction_confidence[:10] * 100).round(2),
                    "%"
                )

                print("\nFirst 10 Confidence Status:")
                print(confidence_status[:10])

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

                    "Threat Level": threat_levels,

                    "Confidence": (prediction_confidence * 100).round(2),

                    "Confidence Status": confidence_status,

                    "Review Required": [
                        "Yes" if confidence < 0.70 else "No"
                        for confidence in prediction_confidence
                    ]

                })               
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                REPORT_FILE = os.path.join(
                "reports",
                f"prediction_report_{timestamp}.csv"
             )

                result_df.to_csv(
                    REPORT_FILE,
                    index=False
                )

                # ==========================================
                # Review Required Summary
                # ==========================================

                review_count = (
                    result_df["Review Required"] == "Yes"
                ).sum()

                print("\n========== REVIEW SUMMARY ==========")
                print("Total Predictions :", len(result_df))
                print("Review Required   :", review_count)
                print(
                    "Auto Accepted     :",
                    len(result_df) - review_count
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
                # Threat Level Statistics
                # ==========================================

                high_threat_count = int(
                    (result_df["Threat Level"] == "High").sum()
                )

                medium_threat_count = int(
                    (result_df["Threat Level"] == "Medium").sum()
                )

                low_threat_count = int(
                    (result_df["Threat Level"] == "Low").sum()
                )


                # ==========================================
                # Confidence Statistics
                # ==========================================

                high_confidence_count = int(
                    (result_df["Confidence Status"] == "High").sum()
                )

                medium_confidence_count = int(
                    (result_df["Confidence Status"] == "Medium").sum()
                )

                low_confidence_count = int(
                    (result_df["Confidence Status"] == "Low").sum()
                )


                # ==========================================
                # Review Statistics
                # ==========================================

                review_required_count = int(
                    (result_df["Review Required"] == "Yes").sum()
                )


                # ==========================================
                # Print Dashboard Statistics
                # ==========================================

                print("\n========== DASHBOARD STATISTICS ==========")

                print("Total Records        :", total_records)
                print("Benign Records       :", benign_count)
                print("Threats Detected     :", attack_count)
                print("Attack Types         :", total_attack_types)
                print("Most Common Attack   :", most_common_attack)

                print("\nThreat Levels:")
                print("High Threats         :", high_threat_count)
                print("Medium Threats       :", medium_threat_count)
                print("Low Threats          :", low_threat_count)

                print("\nConfidence Levels:")
                print("High Confidence      :", high_confidence_count)
                print("Medium Confidence    :", medium_confidence_count)
                print("Low Confidence       :", low_confidence_count)

                print("\nReview:")
                print("Review Required      :", review_required_count)

                print("==========================================")               

                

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

        high_threat_count=high_threat_count,

        medium_threat_count=medium_threat_count,

        low_threat_count=low_threat_count,

        high_confidence_count=high_confidence_count,

        medium_confidence_count=medium_confidence_count,

        low_confidence_count=low_confidence_count,

        review_required_count=review_required_count,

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

        filename = request.args.get("file")

        if filename:

            # Security: only allow prediction report files
            if not filename.startswith("prediction_report_"):
                return "Invalid report.", 400

            report = os.path.join(
                "reports",
                filename
            )

            if not os.path.isfile(report):
                return "Prediction report not found.", 404

            return send_file(
                report,
                as_attachment=True
            )

        # If no specific file is requested,
        # download the newest prediction report

        report_files = glob.glob(
            os.path.join(
                "reports",
                "prediction_report_*.csv"
            )
        )

        if not report_files:
            return "Prediction report not found.", 404

        report = max(
            report_files,
            key=os.path.getmtime
        )

        return send_file(
            report,
            as_attachment=True
        )


# =====================================================
# Prediction History
# =====================================================

@app.route("/history")
def history():

        report_files = glob.glob(
            os.path.join(
                "reports",
                "prediction_report_*.csv"
            )
        )

        history_data = []

        total_reports = len(report_files)

        latest_report = "N/A"

        if report_files:

            latest_report_file = max(
                report_files,
                key=os.path.getmtime
            )

            latest_report = datetime.fromtimestamp(
                os.path.getmtime(latest_report_file)
            ).strftime("%d %b %Y, %I:%M %p")


        for report in sorted(
            report_files,
            key=os.path.getmtime,
            reverse=True
        ):

            filename = os.path.basename(report)

            timestamp = os.path.getmtime(report)

            date = datetime.fromtimestamp(
                timestamp
            ).strftime("%d %b %Y, %I:%M %p")



            # Read report statistics

            try:

                report_df = pd.read_csv(report)

                record_count = len(report_df)

                benign_count = (
                    report_df["Prediction"]
                    .astype(str)
                    .str.upper()
                    .eq("BENIGN")
                    .sum()
                )

                attack_count = record_count - benign_count

                if attack_count > 0:

                    threat_status = "THREATS DETECTED"

                else:

                    threat_status = "SAFE"

            except Exception:

                record_count = 0

                benign_count = 0

                attack_count = 0

                threat_status = "N/A"


            history_data.append({

                "date": date,

                "filename": filename,

                "record_count": record_count,

                "benign_count": int(benign_count),

                "attack_count": int(attack_count),

                "threat_status": threat_status,

                "download_url":
                    "/download-report?file=" + filename,

                "view_url":
                    "/view-report?file=" + filename

            })


        return render_template(
            "history.html",
            history=history_data,
            total_reports=total_reports,
            latest_report=latest_report
        )

# =====================================================
# View Historical Prediction Report
# =====================================================

@app.route("/view-report")
def view_report():

    filename = request.args.get("file")

    if not filename:
        return "Report file not specified.", 400

    # Security: only allow prediction report files
    if not filename.startswith("prediction_report_"):
        return "Invalid report.", 400

    report = os.path.join(
        "reports",
        filename
    )

    if not os.path.isfile(report):
        return "Prediction report not found.", 404

    try:

        report_df = pd.read_csv(report)

        records = report_df.to_dict(
            orient="records"
        )

    except Exception as e:

        return f"Unable to read report: {str(e)}", 500

    return render_template(
        "view_report.html",
        filename=filename,
        records=records
    )

# =====================================================
# Run Flask Application
# =====================================================

if __name__ == "__main__":

    print("Starting Flask server...")

    app.run(debug=True)
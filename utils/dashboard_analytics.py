# ==========================================
# Dashboard Analytics Utility
# ==========================================
import joblib
from expected_columns import EXPECTED_COLUMNS
import os
import pandas as pd


REPORTS_FOLDER = "reports"


# ==========================================
# Load Model Evaluation Metrics
# ==========================================

def load_evaluation_metrics():

    metrics = {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0
    }

    file_path = os.path.join(
        REPORTS_FOLDER,
        "evaluation.txt"
    )

    if not os.path.exists(file_path):
        return metrics

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            content = file.read()

        for line in content.splitlines():

            line_lower = line.lower()

            if "accuracy" in line_lower:

                value = line.split(":")[-1].strip()

                try:
                    metrics["accuracy"] = float(value)
                except ValueError:
                    pass

            elif "precision" in line_lower:

                value = line.split(":")[-1].strip()

                try:
                    metrics["precision"] = float(value)
                except ValueError:
                    pass

            elif "recall" in line_lower:

                value = line.split(":")[-1].strip()

                try:
                    metrics["recall"] = float(value)
                except ValueError:
                    pass

            elif "f1" in line_lower:

                value = line.split(":")[-1].strip()

                try:
                    metrics["f1_score"] = float(value)
                except ValueError:
                    pass

    except Exception as e:

        print(
            "Unable to load evaluation metrics:",
            e
        )

    return metrics


# ==========================================
# Load ROC-AUC Metrics
# ==========================================

def load_roc_auc_metrics():

    metrics = {

        "macro_roc_auc": 0.0,

        "weighted_roc_auc": 0.0,

        "per_class": []

    }

    file_path = os.path.join(
        REPORTS_FOLDER,
        "roc_auc_report.txt"
    )

    if not os.path.exists(file_path):

        return metrics


    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            lines = file.readlines()


        class_index = 0


        for line in lines:

            line = line.strip()


            # ------------------------------
            # Macro ROC-AUC
            # ------------------------------

            if line.startswith("Macro ROC-AUC"):

                value = line.split(":")[-1].strip()

                metrics["macro_roc_auc"] = float(value)


            # ------------------------------
            # Weighted ROC-AUC
            # ------------------------------

            elif line.startswith("Weighted ROC-AUC"):

                value = line.split(":")[-1].strip()

                metrics["weighted_roc_auc"] = float(value)


            # ------------------------------
            # Per-Class ROC-AUC
            # ------------------------------

            elif (
                ":" in line
                and not line.startswith("Macro")
                and not line.startswith("Weighted")
            ):

                try:

                    class_name, value = line.rsplit(
                        ":",
                        1
                    )

                    class_name = class_name.strip()

                    # Fix encoding/corrupted characters
                    class_name = (
                        class_name
                        .replace("�", "-")
                        .replace("ï¿½", "-")
                    )

                    auc_score = float(
                        value.strip()
                    )

                    metrics["per_class"].append({

                        "index": 
                            class_index,

                        "class_name": 
                            class_name,

                        "roc_auc": 
                            auc_score

                    })

                    class_index += 1

                except ValueError:

                    pass

    except Exception as e:

            print(
                "Unable to load ROC-AUC metrics:",
                e
            )


    return metrics


# ==========================================
# Generate Feature Importance
# ==========================================

def generate_feature_importance():

    model_path = os.path.join(
        "dataset",
        "models",
        "random_forest_model.pkl"
    )

    output_path = os.path.join(
        REPORTS_FOLDER,
        "feature_importance.csv"
    )

    try:

        # Load trained Random Forest model
        model = joblib.load(model_path)

        # Get feature importance values
        importances = model.feature_importances_

        # Verify feature count
        if len(importances) != len(EXPECTED_COLUMNS):
            print(
                "Feature count mismatch:",
                len(importances),
                "importance values vs",
                len(EXPECTED_COLUMNS),
                "features"
            )
            return

        # Create DataFrame
        df = pd.DataFrame({
            "Feature": EXPECTED_COLUMNS,
            "Importance": importances
        })

        # Sort from most important to least important
        df = df.sort_values(
            "Importance",
            ascending=False
        )

        # Save complete feature importance data
        os.makedirs(
            REPORTS_FOLDER,
            exist_ok=True
        )

        df.to_csv(
            output_path,
            index=False
        )

        print(
            "\nFeature importance generated successfully!"
        )

        print(
            df.head(10).to_string(index=False)
        )

    except Exception as e:

        print(
            "Unable to generate feature importance:",
            e
        )



# ==========================================
# Load Feature Importance
# ==========================================

def load_feature_importance():

    file_path = os.path.join(
        REPORTS_FOLDER,
        "feature_importance.csv"
    )

    if not os.path.exists(file_path):

        return []


    try:

        df = pd.read_csv(file_path)

        # Use the first two columns automatically
        # so this remains compatible with the
        # generated feature importance file.

        if len(df.columns) < 2:

            return []


        feature_column = df.columns[0]

        importance_column = df.columns[1]


        df = df.sort_values(
            importance_column,
            ascending=False
        )


        top_features = df.head(10)


        result = []


        for _, row in top_features.iterrows():

            result.append({

                "feature":
                    str(row[feature_column]),

                "importance":
                    float(row[importance_column])

            })


        return result


    except Exception as e:

        print(
            "Unable to load feature importance:",
            e
        )

        return []


# ==========================================
# Load Latest Prediction Statistics
# ==========================================

def load_latest_prediction():

    result = {

        "total_records": 0,

        "benign_records": 0,

        "attack_records": 0,

        "high_threats": 0,

        "medium_threats": 0,

        "low_threats": 0

    }


    import glob


    report_files = glob.glob(

        os.path.join(
            REPORTS_FOLDER,
            "prediction_report_*.csv"
        )

    )


    if not report_files:

        return result


    latest_report = max(

        report_files,

        key=os.path.getmtime

    )


    try:

        df = pd.read_csv(
            latest_report
        )


        result["total_records"] = len(df)


        if "Prediction" in df.columns:

            benign_mask = (

                df["Prediction"]
                .astype(str)
                .str.upper()
                .eq("BENIGN")

            )

            result["benign_records"] = int(
                benign_mask.sum()
            )

            result["attack_records"] = (

                result["total_records"]
                -
                result["benign_records"]

            )


        if "Threat Level" in df.columns:

            result["high_threats"] = int(

                df["Threat Level"]
                .eq("High")
                .sum()

            )

            result["medium_threats"] = int(

                df["Threat Level"]
                .eq("Medium")
                .sum()

            )

            result["low_threats"] = int(

                df["Threat Level"]
                .eq("Low")
                .sum()

            )


    except Exception as e:

        print(
            "Unable to load latest prediction:",
            e
        )


    return result


# ==========================================
# Load Attack / Traffic Distribution
# ==========================================

def load_attack_distribution():

    import glob

    result = []

    report_files = glob.glob(
        os.path.join(
            REPORTS_FOLDER,
            "prediction_report_*.csv"
        )
    )

    if not report_files:
        return result

    latest_report = max(
        report_files,
        key=os.path.getmtime
    )

    try:

        df = pd.read_csv(latest_report)

        if "Prediction" not in df.columns:
            return result

        distribution = (
            df["Prediction"]
            .astype(str)
            .value_counts()
        )

        for label, count in distribution.items():

            result.append({
                "label": str(label),
                "count": int(count)
            })

        return result

    except Exception as e:

        print(
            "Unable to load attack distribution:",
            e
        )

        return []


# ==========================================
# Load Attack Type Risk Ranking
# ==========================================

def load_attack_risk_ranking():

    import glob

    result = []

    report_files = glob.glob(
        os.path.join(
            REPORTS_FOLDER,
            "prediction_report_*.csv"
        )
    )

    if not report_files:
        return result

    # Select latest prediction report
    latest_report = max(
        report_files,
        key=os.path.getmtime
    )

    try:

        df = pd.read_csv(latest_report)

        if "Prediction" not in df.columns:
            return result

        # Count each prediction class
        distribution = (
            df["Prediction"]
            .astype(str)
            .str.strip()
            .value_counts()
        )

        for label, count in distribution.items():

            label_upper = str(label).upper()

            # Assign risk level
            if label_upper == "BENIGN":
                risk_level = "Low"

            elif any(
                keyword in label_upper
                for keyword in [
                    "DOS",
                    "DDOS",
                    "PORTSCAN",
                    "BOT",
                    "BRUTE FORCE"
                ]
            ):
                risk_level = "High"

            else:
                risk_level = "Medium"

            result.append({
                "attack_type": str(label),
                "count": int(count),
                "risk_level": risk_level
            })

        return result

    except Exception as e:

        print(
            "Unable to load attack risk ranking:",
            e
        )

        return []


# ==========================================
# Load Confidence & Review Analysis
# ==========================================

def load_confidence_review_analysis():

    import glob

    result = {
        "available": False,

        "total_records": 0,

        "confidence_distribution": [],

        "review_required": 0,

        "review_not_required": 0
    }

    report_files = glob.glob(
        os.path.join(
            REPORTS_FOLDER,
            "prediction_report_*.csv"
        )
    )

    if not report_files:
        return result

    # Select latest prediction report
    latest_report = max(
        report_files,
        key=os.path.getmtime
    )

    try:

        df = pd.read_csv(latest_report)

        result["total_records"] = len(df)

        if "Confidence Status" not in df.columns:
            print(
                "Confidence Status column not found."
            )
            return result

        # ------------------------------------------
        # Confidence Status Distribution
        # ------------------------------------------

        confidence_distribution = (
            df["Confidence Status"]
            .astype(str)
            .str.strip()
            .value_counts()
        )

        for status, count in confidence_distribution.items():

            result["confidence_distribution"].append({
                "status": str(status),
                "count": int(count)
            })

        # ------------------------------------------
        # Review Required Analysis
        # ------------------------------------------

        if "Review Required" in df.columns:

            review_values = (
                df["Review Required"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            review_required_mask = review_values.isin([
                "yes",
                "true",
                "1",
                "required"
            ])

            review_not_required_mask = review_values.isin([
                "no",
                "false",
                "0",
                "not required"
            ])

            result["review_required"] = int(
                review_required_mask.sum()
            )

            result["review_not_required"] = int(
                review_not_required_mask.sum()
            )

        result["available"] = True

        return result

    except Exception as e:

        print(
            "Unable to load confidence review analysis:",
            e
        )

        return result



# ==========================================
# Load Threat Level Distribution
# ==========================================

def load_threat_level_distribution():

    import glob

    result = []

    # Find timestamped prediction reports
    report_files = glob.glob(
        os.path.join(
            REPORTS_FOLDER,
            "prediction_report_*.csv"
        )
    )

    # Also check the standard prediction report
    standard_report = os.path.join(
        REPORTS_FOLDER,
        "prediction_report.csv"
    )

    if os.path.exists(standard_report):
        report_files.append(standard_report)

    # No reports available
    if not report_files:
        print("No prediction report found for threat level distribution.")
        return result

    # Select newest report
    latest_report = max(
        report_files,
        key=os.path.getmtime
    )

    print("Threat Level Report:", latest_report)

    try:

        df = pd.read_csv(latest_report)

        print(
            "Threat Level Report Columns:",
            df.columns.tolist()
        )

        if "Threat Level" not in df.columns:
            print(
                "ERROR: 'Threat Level' column not found."
            )
            return result

        distribution = (
            df["Threat Level"]
            .astype(str)
            .str.strip()
            .value_counts()
        )

        for level, count in distribution.items():

            result.append({
                "level": str(level),
                "count": int(count)
            })

        print(
            "Threat Level Distribution:",
            result
        )

        return result

    except Exception as e:

        print(
            "Unable to load threat level distribution:",
            e
        )

        return []


# ==========================================
# Load Prediction History
# ==========================================

def load_prediction_history():

    import glob
    from datetime import datetime

    result = []

    report_files = glob.glob(
        os.path.join(
            REPORTS_FOLDER,
            "prediction_report_*.csv"
        )
    )

    if not report_files:
        return result

    # Sort reports from oldest to newest
    report_files = sorted(
        report_files,
        key=os.path.getmtime
    )

    for report_file in report_files:

        try:

            df = pd.read_csv(report_file)

            total_records = len(df)

            # ------------------------------
            # Benign / Attack Counts
            # ------------------------------

            benign_records = 0

            if "Prediction" in df.columns:

                benign_mask = (
                    df["Prediction"]
                    .astype(str)
                    .str.upper()
                    .eq("BENIGN")
                )

                benign_records = int(
                    benign_mask.sum()
                )

            attack_records = (
                total_records - benign_records
            )

            # ------------------------------
            # Threat Level Counts
            # ------------------------------

            high_threats = 0
            medium_threats = 0
            low_threats = 0

            if "Threat Level" in df.columns:

                threat_levels = (
                    df["Threat Level"]
                    .astype(str)
                    .str.strip()
                )

                high_threats = int(
                    threat_levels.eq("High").sum()
                )

                medium_threats = int(
                    threat_levels.eq("Medium").sum()
                )

                low_threats = int(
                    threat_levels.eq("Low").sum()
                )

            # ------------------------------
            # Extract report date
            # ------------------------------

            filename = os.path.basename(
                report_file
            )

            timestamp_text = (
                filename
                .replace("prediction_report_", "")
                .replace(".csv", "")
            )

            try:

                report_datetime = datetime.strptime(
                    timestamp_text,
                    "%Y%m%d_%H%M%S"
                )

                report_date = report_datetime.strftime(
                    "%Y-%m-%d %H:%M"
                )

            except ValueError:

                report_date = datetime.fromtimestamp(
                    os.path.getmtime(report_file)
                ).strftime(
                    "%Y-%m-%d %H:%M"
                )

            result.append({

                "date": report_date,

                "total_records":
                    total_records,

                "benign_records":
                    benign_records,

                "attack_records":
                    attack_records,

                "high_threats":
                    high_threats,

                "medium_threats":
                    medium_threats,

                "low_threats":
                    low_threats
            })

        except Exception as e:

            print(
                "Unable to load prediction history:",
                report_file,
                e
            )

    return result



# ==========================================
# Load Latest vs Previous Prediction Comparison
# ==========================================

def load_prediction_comparison():

    history = load_prediction_history()

    result = {
        "available": False,

        "latest_date": "",
        "previous_date": "",

        "total": {
            "latest": 0,
            "previous": 0,
            "change": 0
        },

        "attacks": {
            "latest": 0,
            "previous": 0,
            "change": 0
        },

        "high_threats": {
            "latest": 0,
            "previous": 0,
            "change": 0
        },

        "medium_threats": {
            "latest": 0,
            "previous": 0,
            "change": 0
        },

        "low_threats": {
            "latest": 0,
            "previous": 0,
            "change": 0
        }
    }

    # Need at least two reports
    if len(history) < 2:
        return result

    previous = history[-2]
    latest = history[-1]

    result["available"] = True

    result["latest_date"] = latest["date"]
    result["previous_date"] = previous["date"]

    result["total"]["latest"] = latest["total_records"]
    result["total"]["previous"] = previous["total_records"]
    result["total"]["change"] = (
        latest["total_records"]
        - previous["total_records"]
    )

    result["attacks"]["latest"] = latest["attack_records"]
    result["attacks"]["previous"] = previous["attack_records"]
    result["attacks"]["change"] = (
        latest["attack_records"]
        - previous["attack_records"]
    )

    result["high_threats"]["latest"] = latest["high_threats"]
    result["high_threats"]["previous"] = previous["high_threats"]
    result["high_threats"]["change"] = (
        latest["high_threats"]
        - previous["high_threats"]
    )

    result["medium_threats"]["latest"] = latest["medium_threats"]
    result["medium_threats"]["previous"] = previous["medium_threats"]
    result["medium_threats"]["change"] = (
        latest["medium_threats"]
        - previous["medium_threats"]
    )

    result["low_threats"]["latest"] = latest["low_threats"]
    result["low_threats"]["previous"] = previous["low_threats"]
    result["low_threats"]["change"] = (
        latest["low_threats"]
        - previous["low_threats"]
    )

    return result



# ==========================================
# Load All Dashboard Analytics
# ==========================================

def get_dashboard_analytics():

    return {

        "evaluation":
            load_evaluation_metrics(),

        "roc_auc":
            load_roc_auc_metrics(),

        "feature_importance":
            load_feature_importance(),

        "latest_prediction":
            load_latest_prediction(),

        "attack_distribution":
            load_attack_distribution(), 

        "attack_risk_ranking":
            load_attack_risk_ranking(),

        "confidence_review":
            load_confidence_review_analysis(),

        "threat_level_distribution":
        load_threat_level_distribution(),

        "prediction_history":
            load_prediction_history(),

        "prediction_comparison":
            load_prediction_comparison()
    }


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":

    generate_feature_importance()

    analytics = get_dashboard_analytics()

    print("\nTop Features:")

    for feature in analytics["feature_importance"]:
        print(feature)

    print("\nAttack Distribution:")

    for item in analytics["attack_distribution"]:
        print(item)

    print("\nThreat Level Distribution:")

    for item in analytics["threat_level_distribution"]:
        print(item)
# ==========================================
# Dashboard Analytics Utility
# ==========================================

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
            load_latest_prediction()

    }


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":

    print(
        "\n=== DASHBOARD ANALYTICS TEST ==="
    )


    analytics = (
        get_dashboard_analytics()
    )


    print("\nEvaluation:")

    print(
        analytics["evaluation"]
    )


    print("\nROC-AUC:")

    print(
        analytics["roc_auc"]
    )


    print("\nTop Features:")

    for feature in analytics[
        "feature_importance"
    ]:

        print(
            feature
        )


    print("\nLatest Prediction:")

    print(
        analytics["latest_prediction"]
    )


    print(
        "\n=== TEST COMPLETED ==="
    )
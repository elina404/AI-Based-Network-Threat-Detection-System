from expected_columns import EXPECTED_COLUMNS
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_file,
    session
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

import pandas as pd
import joblib
import os
import glob
from datetime import datetime
from utils.dashboard_analytics import get_dashboard_analytics
import mysql.connector


# =====================================================
# Flask App
# =====================================================

app = Flask(__name__)
app.secret_key = "change-this-to-a-secure-secret-key"

# =====================================================
# MySQL Database Configuration
# =====================================================

MYSQL_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "threat detector"
}


def get_db_connection():
    return mysql.connector.connect(
        host=MYSQL_CONFIG["host"],
        user=MYSQL_CONFIG["user"],
        password=MYSQL_CONFIG["password"],
        database=MYSQL_CONFIG["database"]
    )


def login_required():
    return "user_id" in session


def save_prediction_to_mysql(
    filename,
    report_filename,
    record_count,
    predictions,
    threat_levels,
    prediction_confidence,
    confidence_status,
    review_required,
    alert_priorities
):
    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        # ==========================================
        # 1. Save Dataset
        # ==========================================

        cursor.execute(
            """
            INSERT INTO datasets
            (user_id, filename, record_count, report_filename)
            VALUES (%s, %s, %s, %s)
            """,
            (
                None,
                filename,
                int(record_count),
                report_filename
            )
        )

        dataset_id = cursor.lastrowid

        # ==========================================
        # 2. Dataset Detection Summary
        # ==========================================

        total_records = len(predictions)

        attack_count = sum(
            1
            for prediction in predictions
            if str(prediction).upper() != "BENIGN"
        )

        if attack_count > 0:
            dataset_prediction = "Threat Detected"
            dataset_threat_level = "High"
        else:
            dataset_prediction = "BENIGN"
            dataset_threat_level = "Low"

        average_confidence = (
            float(sum(prediction_confidence))
            / len(prediction_confidence)
            if len(prediction_confidence) > 0
            else 0.0
        )

        cursor.execute(
            """
            INSERT INTO detection_records
            (
                user_id,
                dataset_id,
                prediction,
                threat_level,
                confidence
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                None,
                dataset_id,
                dataset_prediction,
                dataset_threat_level,
                round(average_confidence, 4)
            )
        )

        detection_id = cursor.lastrowid

        # ==========================================
        # 3. Save Individual Prediction Results
        # ==========================================

        for index in range(total_records):

            cursor.execute(
                """
                INSERT INTO prediction_results
                (
                    detection_id,
                    row_number,
                    prediction,
                    threat_level,
                    confidence,
                    confidence_status,
                    review_required,
                    alert_priority
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    detection_id,
                    index + 1,
                    str(predictions[index]),
                    str(threat_levels[index]),
                    round(
                        float(prediction_confidence[index]),
                        4
                    ),
                    str(confidence_status[index]),
                    "Yes"
                    if prediction_confidence[index] < 0.70
                    else "No",
                    str(alert_priorities[index])
                )
            )

        connection.commit()

        print("\n========== MYSQL SAVE ==========")
        print("Dataset ID    :", dataset_id)
        print("Detection ID  :", detection_id)
        print("Records Saved :", total_records)
        print("MySQL Save    : SUCCESS")

        return True

    except Exception as e:

        if connection:
            connection.rollback()

        print("\n========== MYSQL SAVE ERROR ==========")
        print(str(e))

        return False

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()





@app.route("/session-test")
def session_test():
    if "user_id" not in session:
        return "No active session. Please login first."

    return f"""
    <h2>Session Test Successful</h2>
    <p>User ID: {session.get("user_id")}</p>
    <p>Username: {session.get("username")}</p>
    <p>Role: {session.get("role")}</p>
    """




@app.route("/test-db")
def test_db():

    try:
        connection = get_db_connection()

        cursor = connection.cursor()

        cursor.execute("SELECT DATABASE();")

        database_name = cursor.fetchone()[0]

        cursor.close()
        connection.close()

        return f"MySQL connection successful! Database: {database_name}"

    except Exception as e:

        return f"MySQL connection failed: {str(e)}", 500


# =====================================================
# Analyst Action Storage
# =====================================================

ANALYST_ACTION_FILE = os.path.join(
    "reports",
    "analyst_actions.csv"
)


# =====================================================
# Incident Management Storage
# =====================================================

INCIDENT_FILE = os.path.join(
    "reports",
    "incidents.csv"
)


INCIDENT_COLUMNS = [
    "Incident ID",
    "Report",
    "Row",
    "Prediction",
    "Threat Level",
    "Confidence",
    "Alert Priority",
    "Status",
    "Created At",
    "Updated At",
    "Analyst Notes",
    "Resolution Summary",
    "Resolved At",
    "Assigned Analyst"
]


def load_incidents():
    """
    Load incident records from reports/incidents.csv.

    The CSV is always normalized to INCIDENT_COLUMNS so that
    corrupted/missing columns do not break the application.
    """

    os.makedirs("reports", exist_ok=True)

    if not os.path.isfile(INCIDENT_FILE):
        incidents_df = pd.DataFrame(
            columns=INCIDENT_COLUMNS
        )

        incidents_df.to_csv(
            INCIDENT_FILE,
            index=False
        )

        return incidents_df

    try:

        incidents_df = pd.read_csv(
            INCIDENT_FILE,
            dtype=str,
            keep_default_na=False
        )

        # =================================================
        # Make sure all required columns exist
        # =================================================

        for column in INCIDENT_COLUMNS:

            if column not in incidents_df.columns:
                incidents_df[column] = ""

        # =================================================
        # Keep correct column order
        # =================================================

        incidents_df = incidents_df[
            INCIDENT_COLUMNS
        ].copy()

        # =================================================
        # Convert all values to strings
        # =================================================

        for column in INCIDENT_COLUMNS:

            incidents_df[column] = (
                incidents_df[column]
                .fillna("")
                .astype(str)
            )

        # =================================================
        # Remove accidental rows where the first column
        # contains a column name instead of an Incident ID.
        #
        # Example corrupted row:
        # Report,,,,...
        # Row,,,,...
        # Prediction,,,,...
        # =================================================

        invalid_ids = set(INCIDENT_COLUMNS)

        incidents_df = incidents_df[
            ~incidents_df["Incident ID"].isin(
                invalid_ids
            )
        ].copy()

        return incidents_df

    except Exception as e:

        print(
            "Unable to load incidents:",
            e
        )

        return pd.DataFrame(
            columns=INCIDENT_COLUMNS
        )


def save_incidents(incidents_df):
    """
    Save a clean incident table to reports/incidents.csv.
    """

    os.makedirs("reports", exist_ok=True)

    incidents_df = incidents_df.copy()

    # =================================================
    # Make sure all required columns exist
    # =================================================

    for column in INCIDENT_COLUMNS:

        if column not in incidents_df.columns:

            incidents_df[column] = ""

    # =================================================
    # Correct column order
    # =================================================

    incidents_df = incidents_df[
        INCIDENT_COLUMNS
    ].copy()

    # =================================================
    # Convert everything to strings
    # =================================================

    for column in INCIDENT_COLUMNS:

        incidents_df[column] = (
            incidents_df[column]
            .fillna("")
            .astype(str)
        )

    # =================================================
    # Remove accidental column-name records
    # =================================================

    invalid_ids = set(INCIDENT_COLUMNS)

    incidents_df = incidents_df[
        ~incidents_df["Incident ID"].isin(
            invalid_ids
        )
    ].copy()

    # =================================================
    # Save
    # =================================================

    incidents_df.to_csv(
        INCIDENT_FILE,
        index=False
    )



def generate_incident_id(incidents_df):
    """
    Generate the next incident ID in the form:
    INC-YYYYMMDD-0001
    """
    date_part = datetime.now().strftime("%Y%m%d")

    if incidents_df.empty:
        next_number = 1
    else:
        prefix = f"INC-{date_part}-"
        numbers = []

        for incident_id in incidents_df["Incident ID"].astype(str):
            if incident_id.startswith(prefix):
                try:
                    numbers.append(
                        int(incident_id.split("-")[-1])
                    )
                except ValueError:
                    pass

        next_number = max(numbers, default=0) + 1

    return f"INC-{date_part}-{next_number:04d}"


def create_incident_from_alert(report, row_number):
    """
    Create an incident from a confirmed analyst alert.

    The prediction report is re-read on the server instead of trusting
    hidden form fields for incident details.
    """
    report_name = os.path.basename(str(report))

    if not report_name.startswith("prediction_report_"):
        return None, "Invalid prediction report."

    report_path = os.path.join(
        "reports",
        report_name
    )

    if not os.path.isfile(report_path):
        return None, "Prediction report not found."

    try:
        report_df = pd.read_csv(report_path)
    except Exception as e:
        return None, f"Unable to read prediction report: {e}"

    if "Row" not in report_df.columns:
        return None, "Prediction report does not contain Row column."

    matching_rows = report_df[
        report_df["Row"].astype(str).eq(str(row_number))
    ]

    if matching_rows.empty:
        return None, "Alert row not found in prediction report."

    alert = matching_rows.iloc[0]

    incidents_df = load_incidents()

    # Do not create duplicate incidents for the same report + row.
    if not incidents_df.empty:
        duplicate = incidents_df[
            (
                incidents_df["Report"]
                .astype(str)
                .eq(report_name)
            )
            &
            (
                incidents_df["Row"]
                .astype(str)
                .eq(str(row_number))
            )
        ]

        if not duplicate.empty:
            return (
                str(duplicate.iloc[-1]["Incident ID"]),
                "already_exists"
            )

    now = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    incident_id = generate_incident_id(
        incidents_df
    )


    new_incident = pd.DataFrame([{
        "Incident ID": incident_id,
        "Report": report_name,
        "Row": row_number,
        "Prediction": alert.get("Prediction", ""),
        "Threat Level": alert.get("Threat Level", ""),
        "Confidence": alert.get("Confidence", ""),
        "Alert Priority": alert.get("Alert Priority", ""),
        "Status": "Open",
        "Created At": now,
        "Updated At": now,
        "Analyst Notes": "",
        "Resolution Summary": "",
        "Resolved At": "",
        "Assigned Analyst": ""
    }])
    
    incidents_df = pd.concat(
        [
            incidents_df,
            new_incident
        ],
        ignore_index=True
    )

    save_incidents(incidents_df)

    print("\n========== INCIDENT CREATED ==========")
    print("Incident ID     :", incident_id)
    print("Report          :", report_name)
    print("Row             :", row_number)
    print("Prediction      :", alert.get("Prediction", ""))
    print("Threat Level    :", alert.get("Threat Level", ""))
    print("Confidence      :", alert.get("Confidence", ""))
    print("Alert Priority  :", alert.get("Alert Priority", ""))
    print("Status          : Open")
    print("=======================================")

    save_incident_timeline(
        incident_id=incident_id,
        event="Incident Created",
        status="Open",
        notes="Incident created from analyst-confirmed alert."
    )

    return incident_id, "created"

# =====================================================
# Incident Timeline
# =====================================================

INCIDENT_TIMELINE_FILE = os.path.join(
    "reports",
    "incident_timeline.csv"
)


def load_incident_timeline():
    """
    Load incident timeline history.
    """

    columns = [
        "Incident ID",
        "Timestamp",
        "Event",
        "Status",
        "Notes"
    ]

    if not os.path.isfile(INCIDENT_TIMELINE_FILE):
        return pd.DataFrame(columns=columns)

    try:
        timeline_df = pd.read_csv(
            INCIDENT_TIMELINE_FILE
        )

        # Make sure all required columns exist
        for column in columns:
            if column not in timeline_df.columns:
                timeline_df[column] = ""

        return timeline_df[columns]

    except Exception as e:

        print(
            "Unable to load incident timeline:",
            e
        )

        return pd.DataFrame(columns=columns)


def save_incident_timeline(
    incident_id,
    event,
    status="",
    notes=""
):
    """
    Add a new event to the incident timeline.
    """

    timeline_df = load_incident_timeline()

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    new_event = pd.DataFrame([{
        "Incident ID": incident_id,
        "Timestamp": timestamp,
        "Event": event,
        "Status": status,
        "Notes": notes
    }])

    timeline_df = pd.concat(
        [
            timeline_df,
            new_event
        ],
        ignore_index=True
    )

    os.makedirs(
        "reports",
        exist_ok=True
    )

    timeline_df.to_csv(
        INCIDENT_TIMELINE_FILE,
        index=False
    )

    print(
        "\n========== INCIDENT TIMELINE =========="
    )

    print(
        "Incident ID :",
        incident_id
    )

    print(
        "Event       :",
        event
    )

    print(
        "Status      :",
        status
    )

    print(
        "Timestamp   :",
        timestamp
    )

    print(
        "========================================"
    )

    return True


def update_incident(
    incident_id,
    status,
    notes,
    resolution_summary="",
    assigned_analyst=""
):
    """
    Update incident status, analyst notes,
    and resolution information.
    """

    incidents_df = load_incidents()

    if incidents_df.empty:
        return False

    matching = incidents_df[
        incidents_df["Incident ID"]
        .astype(str)
        .eq(str(incident_id))
    ]

    if matching.empty:
        return False

    index = matching.index[-1]

    allowed_statuses = [
        "Open",
        "Investigating",
        "Resolved"
    ]

    if status not in allowed_statuses:
        status = "Open"

    previous_status = str(
        incidents_df.at[index, "Status"]
    )

    previous_notes = str(
        incidents_df.at[index, "Analyst Notes"]
    )

    previous_resolution = str(
        incidents_df.at[index, "Resolution Summary"]
    )

    previous_assigned_analyst = str(
        incidents_df.at[index, "Assigned Analyst"]
)

    # ==========================================
    # Update basic incident information
    # ==========================================

    incidents_df.at[index, "Status"] = status
    incidents_df.at[index, "Analyst Notes"] = notes
    incidents_df.at[index, "Assigned Analyst"] = assigned_analyst

    # ==========================================
    # Resolution Summary
    # ==========================================

    if status == "Resolved":

        if resolution_summary.strip():

            incidents_df.at[index, "Resolution Summary"] = (
                resolution_summary
            )

        elif not previous_resolution.strip():

            incidents_df.at[index, "Resolution Summary"] = (
                "Incident resolved by analyst."
            )

    # ==========================================
    # Resolved At timestamp
    # ==========================================

    if (
        previous_status != "Resolved"
        and status == "Resolved"
    ):

        resolved_at = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        incidents_df.at[index, "Resolved At"] = (
            resolved_at
        )

    # ==========================================
    # If incident is reopened
    # ==========================================

    if (
        previous_status == "Resolved"
        and status != "Resolved"
    ):

        incidents_df.at[index, "Resolved At"] = ""

    # ==========================================
    # Updated timestamp
    # ==========================================

    updated_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    incidents_df.at[index, "Updated At"] = (
        updated_at
    )

    # ==========================================
    # Save incident
    # ==========================================

    save_incidents(
        incidents_df
    )

    # ==========================================
    # Timeline: Status Changed
    # ==========================================

    if previous_status != status:

        save_incident_timeline(
            incident_id=incident_id,
            event="Status Changed",
            status=status,
            notes=(
                f"Status changed from "
                f"{previous_status} to {status}."
            )
        )

    # ==========================================
    # Timeline: Analyst Notes Updated
    # ==========================================

    if previous_notes != notes:
        save_incident_timeline(
            incident_id=incident_id,
            event="Analyst Notes Updated",
            status=status,
            notes=notes
        )

    # Timeline: Analyst Assignment Changed
    if previous_assigned_analyst != assigned_analyst:
        if assigned_analyst:
            assignment_note = (
                f"Incident assigned to {assigned_analyst}."
            )
        else:
            assignment_note = (
                "Incident assignment removed."
            )

        save_incident_timeline(
            incident_id=incident_id,
            event="Analyst Assignment Changed",
            status=status,
            notes=assignment_note
        )

    # ==========================================
    # Timeline: Incident Resolved
    # ==========================================

    if (
        previous_status != "Resolved"
        and status == "Resolved"
    ):

        final_resolution = incidents_df.at[
            index,
            "Resolution Summary"
        ]

        save_incident_timeline(
            incident_id=incident_id,
            event="Incident Resolved",
            status="Resolved",
            notes=final_resolution
        )

    # ==========================================
    # Timeline: Resolution Updated
    # ==========================================

    if (
        status == "Resolved"
        and previous_resolution != str(
            incidents_df.at[
                index,
                "Resolution Summary"
            ]
        )
    ):

        save_incident_timeline(
            incident_id=incident_id,
            event="Resolution Summary Updated",
            status="Resolved",
            notes=incidents_df.at[
                index,
                "Resolution Summary"
            ]
        )

    return True



def load_analyst_actions():
    """
    Load analyst decisions from storage.
    Creates an empty DataFrame if no actions exist yet.
    """

    columns = [
        "Report",
        "Row",
        "Prediction",
        "Alert Priority",
        "Action",
        "Timestamp"
    ]

    if not os.path.isfile(ANALYST_ACTION_FILE):

        return pd.DataFrame(columns=columns)

    try:

        actions_df = pd.read_csv(
            ANALYST_ACTION_FILE
        )

        # Make sure expected columns exist
        for column in columns:

            if column not in actions_df.columns:
                actions_df[column] = ""

        return actions_df[columns]

    except Exception as e:

        print(
            "Unable to load analyst actions:",
            e
        )

        return pd.DataFrame(columns=columns)


def save_analyst_action(
    report,
    row,
    prediction,
    alert_priority,
    action
):
    """
    Save or update an analyst decision.
    """

    actions_df = load_analyst_actions()

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    new_action = pd.DataFrame([{

        "Report": report,

        "Row": row,

        "Prediction": prediction,

        "Alert Priority": alert_priority,

        "Action": action,

        "Timestamp": timestamp

    }])

    # -------------------------------------------------
    # If the same report + row already has an action,
    # update that action instead of creating duplicate.
    # -------------------------------------------------

    if not actions_df.empty:

        duplicate_mask = (
            actions_df["Report"].astype(str).eq(str(report))
            &
            actions_df["Row"].astype(str).eq(str(row))
        )

        actions_df = actions_df[
            ~duplicate_mask
        ]

    actions_df = pd.concat(
        [
            actions_df,
            new_action
        ],
        ignore_index=True
    )

    os.makedirs(
        "reports",
        exist_ok=True
    )

    actions_df.to_csv(
        ANALYST_ACTION_FILE,
        index=False
    )

    return True


# =====================================================
# Analyst Queue Statistics
# =====================================================

def get_analyst_queue_statistics():

    # ==========================================
    # Find Latest Prediction Report
    # ==========================================

    report_files = glob.glob(
        os.path.join(
            "reports",
            "prediction_report_*.csv"
        )
    )

    # ==========================================
    # Default Statistics
    # ==========================================

    stats = {

        "total_alerts": 0,

        "pending_alerts": 0,

        "critical_pending": 0,

        "high_pending": 0,

        "medium_pending": 0,

        "confirmed_threats": 0,

        "false_positives": 0,

        "reviewed_alerts": 0,

        "total_actions": 0
    }

    # ==========================================
    # Load Analyst Actions
    # ==========================================

    actions_df = load_analyst_actions()

    if not actions_df.empty:

        stats["total_actions"] = len(
            actions_df
        )

        stats["confirmed_threats"] = int(
            (
                actions_df["Action"]
                .astype(str)
                .str.strip()
                .str.lower()
                == "confirmed threat"
            ).sum()
        )

        stats["false_positives"] = int(
            (
                actions_df["Action"]
                .astype(str)
                .str.strip()
                .str.lower()
                == "false positive"
            ).sum()
        )

        stats["reviewed_alerts"] = int(
            (
                actions_df["Action"]
                .astype(str)
                .str.strip()
                .str.lower()
                == "reviewed"
            ).sum()
        )

    # ==========================================
    # No Prediction Reports
    # ==========================================

    if not report_files:

        return stats

    # ==========================================
    # Latest Prediction Report
    # ==========================================

    latest_report_file = max(
        report_files,
        key=os.path.getmtime
    )

    latest_report = os.path.basename(
        latest_report_file
    )

    # ==========================================
    # Read Report
    # ==========================================

    try:

        report_df = pd.read_csv(
            latest_report_file
        )

    except Exception as e:

        print(
            "Unable to read analyst statistics report:",
            e
        )

        return stats

    # ==========================================
    # Total Alerts
    # ==========================================

    stats["total_alerts"] = len(
        report_df
    )

    # ==========================================
    # Determine Analyst Status
    # ==========================================

    pending_rows = []

    for _, row in report_df.iterrows():

        row_number = row["Row"]

        analyst_status = "Pending"

        # --------------------------------------
        # Find analyst action
        # --------------------------------------

        if not actions_df.empty:

            matching_action = actions_df[
                (
                    actions_df["Report"]
                    .astype(str)
                    .eq(str(latest_report))
                )
                &
                (
                    actions_df["Row"]
                    .astype(str)
                    .eq(str(row_number))
                )
            ]

            if not matching_action.empty:

                analyst_status = (
                    matching_action.iloc[-1]["Action"]
                )

        # --------------------------------------
        # Pending alert
        # --------------------------------------

        if analyst_status == "Pending":

            pending_rows.append(row)

    # ==========================================
    # Pending Alerts
    # ==========================================

    stats["pending_alerts"] = len(
        pending_rows
    )

    # ==========================================
    # Pending Priority Counts
    # ==========================================

    for row in pending_rows:

        priority = str(
            row.get(
                "Alert Priority",
                ""
            )
        ).strip().lower()

        if priority == "critical":

            stats["critical_pending"] += 1

        elif priority == "high":

            stats["high_pending"] += 1

        elif priority == "medium":

            stats["medium_pending"] += 1

    # ==========================================
    # Console Output
    # ==========================================

    print(
        "\n========== SOC ANALYST STATISTICS =========="
    )

    print(
        "Total Alerts       :",
        stats["total_alerts"]
    )

    print(
        "Pending Alerts     :",
        stats["pending_alerts"]
    )

    print(
        "Critical Pending   :",
        stats["critical_pending"]
    )

    print(
        "High Pending       :",
        stats["high_pending"]
    )

    print(
        "Medium Pending     :",
        stats["medium_pending"]
    )

    print(
        "Confirmed Threats  :",
        stats["confirmed_threats"]
    )

    print(
        "False Positives    :",
        stats["false_positives"]
    )

    print(
        "Reviewed Alerts    :",
        stats["reviewed_alerts"]
    )

    print(
        "Total Actions      :",
        stats["total_actions"]
    )

    print(
        "============================================"
    )

    return stats



# =====================================================
# User Registration
# =====================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )


        # ==========================================
        # Basic Validation
        # ==========================================

        if not username or not email or not password:

            return render_template(
                "register.html",
                error="All fields are required."
            )


        if password != confirm_password:

            return render_template(
                "register.html",
                error="Passwords do not match."
            )


        if len(password) < 8:

            return render_template(
                "register.html",
                error="Password must be at least 8 characters long."
            )


        connection = None
        cursor = None

        try:

            connection = get_db_connection()

            cursor = connection.cursor(
                dictionary=True
            )


            # ==========================================
            # Check Existing Username / Email
            # ==========================================

            cursor.execute(
                """
                SELECT id
                FROM users
                WHERE username = %s
                   OR email = %s
                """,
                (
                    username,
                    email
                )
            )

            existing_user = cursor.fetchone()


            if existing_user:

                return render_template(
                    "register.html",
                    error="Username or email already exists."
                )


            # ==========================================
            # Secure Password Hash
            # ==========================================

            password_hash = generate_password_hash(
                password
            )


            # ==========================================
            # Create User
            # ==========================================

            cursor.execute(
                """
                INSERT INTO users
                (
                    username,
                    email,
                    password_hash,
                    role
                )
                VALUES (%s, %s, %s, %s)
                """,
                (
                    username,
                    email,
                    password_hash,
                    "User"
                )
            )


            connection.commit()


            print("\n========== USER REGISTERED ==========")
            print("Username :", username)
            print("Email    :", email)
            print("Role     : User")
            print("=====================================\n")


            return redirect(
                url_for("register")
            )


        except Exception as e:

            if connection:
                connection.rollback()

            print(
                "Registration Error:",
                str(e)
            )

            return render_template(
                "register.html",
                error="Unable to create account."
            )


        finally:

            if cursor:
                cursor.close()

            if connection:
                connection.close()


    return render_template(
        "register.html"
    )



# =====================================================
# User Login
# =====================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username_or_email = request.form.get(
            "username_or_email",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

        # ==========================================
        # Basic Validation
        # ==========================================

        if not username_or_email or not password:

            return render_template(
                "login.html",
                error="Username/email and password are required."
            )

        connection = None
        cursor = None

        try:

            connection = get_db_connection()

            cursor = connection.cursor(
                dictionary=True
            )

            # ==========================================
            # Find User
            # ==========================================

            cursor.execute(
                """
                SELECT
                    id,
                    username,
                    email,
                    password_hash,
                    role
                FROM users
                WHERE username = %s
                   OR email = %s
                LIMIT 1
                """,
                (
                    username_or_email,
                    username_or_email
                )
            )

            user = cursor.fetchone()

            # ==========================================
            # User Not Found
            # ==========================================

            if not user:

                return render_template(
                    "login.html",
                    error="Invalid username/email or password."
                )

            # ==========================================
            # Secure Password Verification
            # ==========================================

            password_valid = check_password_hash(
                user["password_hash"],
                password
            )

            if not password_valid:

                return render_template(
                    "login.html",
                    error="Invalid username/email or password."
                )

            # ==========================================
            # Login Successful
            # ==========================================

            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]


            print("\n========== USER LOGIN ==========")
            print("User ID  :", user["id"])
            print("Username :", user["username"])
            print("Email    :", user["email"])
            print("Role     :", user["role"])
            print("Login    : SUCCESS")
            print("================================\n")

            return render_template(
                "login.html",
                success=f"Login successful. Welcome, {user['username']}!"
            )

        except Exception as e:

            print(
                "Login Error:",
                str(e)
            )

            return render_template(
                "login.html",
                error="Unable to process login."
            )

        finally:

            if cursor:
                cursor.close()

            if connection:
                connection.close()

    return render_template(
        "login.html"
    )



@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))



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

    if not login_required():
        return redirect(url_for("login"))

    dashboard_data = get_dashboard_analytics()

    # ==========================================
    # Analyst Statistics
    # ==========================================

    analyst_stats = get_analyst_queue_statistics()

    # ==========================================
    # Render Analytics Dashboard
    # ==========================================

    return render_template(
        "analytics.html",

        # ==========================================
        # Model Performance
        # ==========================================

        evaluation=dashboard_data["evaluation"],

        # ==========================================
        # ROC-AUC
        # ==========================================

        roc_auc=dashboard_data["roc_auc"],

        # ==========================================
        # Feature Importance
        # ==========================================

        feature_importance=dashboard_data["feature_importance"],

        # ==========================================
        # Latest Prediction
        # ==========================================

        latest_prediction=dashboard_data["latest_prediction"],

        # ==========================================
        # Attack Distribution
        # ==========================================

        attack_distribution=dashboard_data["attack_distribution"],

        # ==========================================
        # Attack Risk Ranking
        # ==========================================

        attack_risk_ranking=dashboard_data["attack_risk_ranking"],

        # ==========================================
        # Confidence Review
        # ==========================================

        confidence_review=dashboard_data["confidence_review"],

        # ==========================================
        # Threat Level Distribution
        # ==========================================

        threat_level_distribution=dashboard_data[
            "threat_level_distribution"
        ],

        # ==========================================
        # Prediction History
        # ==========================================

        prediction_history=dashboard_data["prediction_history"],

        # ==========================================
        # Prediction Comparison
        # ==========================================

        prediction_comparison=dashboard_data[
            "prediction_comparison"
        ],

        # ==========================================
        # NEW: SOC Analyst Summary
        # ==========================================

        analyst_stats=analyst_stats
    )


# =====================================================
# Prediction Page
# =====================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    if not login_required():
        return redirect(url_for("login"))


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
                # Create Alert Priority
                # ==========================================

                alert_priorities = []

                for threat_level, confidence in zip(
                    threat_levels,
                    prediction_confidence
                ):

                    # High threat
                    if threat_level == "High":

                        if confidence >= 0.90:
                            alert_priorities.append("Critical")

                        elif confidence >= 0.70:
                            alert_priorities.append("High")

                        else:
                            alert_priorities.append("Critical")

                    # Medium threat
                    elif threat_level == "Medium":

                        if confidence < 0.70:
                            alert_priorities.append("High")

                        else:
                            alert_priorities.append("Medium")

                    # Low threat
                    else:

                        if confidence < 0.70:
                            alert_priorities.append("Medium")

                        else:
                            alert_priorities.append("Low")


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
                    ],
                    "Alert Priority": alert_priorities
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
                # Save Prediction Data to MySQL
                # ==========================================

                mysql_save_success = save_prediction_to_mysql(
                    filename=file.filename,
                    report_filename=os.path.basename(REPORT_FILE),
                    record_count=len(result_df),
                    predictions=attack_names,
                    threat_levels=threat_levels,
                    prediction_confidence=prediction_confidence,
                    confidence_status=confidence_status,
                    review_required=[
                        "Yes" if confidence < 0.70 else "No"
                        for confidence in prediction_confidence
                    ],
                    alert_priorities=alert_priorities
                )

                if not mysql_save_success:
                    print(
                        "WARNING: Prediction completed, "
                        "but MySQL storage failed."
                    )

                    

                # ==========================================
                # Review Required Summary
                # ==========================================

                review_count = (
                    result_df["Review Required"] == "Yes"
                ).sum()

                # ==========================================
                # Alert Priority Statistics
                # ==========================================

                critical_alert_count = int(
                    (result_df["Alert Priority"] == "Critical").sum()
                )

                high_alert_count = int(
                    (result_df["Alert Priority"] == "High").sum()
                )

                medium_alert_count = int(
                    (result_df["Alert Priority"] == "Medium").sum()
                )

                low_alert_count = int(
                    (result_df["Alert Priority"] == "Low").sum()
                )


                print("\n========== REVIEW SUMMARY ==========")
                print("Total Predictions :", len(result_df))
                print("Review Required   :", review_count)
                print("Auto Accepted     :", len(result_df) - review_count )
                print("\nAlert Priority:")
                print("Critical Alerts     :", critical_alert_count)
                print("High Alerts         :", high_alert_count)
                print("Medium Alerts       :", medium_alert_count)
                print("Low Alerts          :", low_alert_count)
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
# Analyst Alert Queue
# =====================================================

@app.route("/analyst-queue")
def analyst_queue():

    # ==========================================
    # Find Prediction Reports
    # ==========================================

    report_files = glob.glob(
        os.path.join(
            "reports",
            "prediction_report_*.csv"
        )
    )

    # ==========================================
    # No Reports Available
    # ==========================================

    if not report_files:

        return render_template(
            "analyst_queue.html",
            alerts=[],
            critical_count=0,
            high_count=0,
            medium_count=0,
            review_count=0,
            latest_report="N/A",
            show_all=False
        )

    # ==========================================
    # Find Latest Report
    # ==========================================

    latest_report_file = max(
        report_files,
        key=os.path.getmtime
    )

    latest_report = os.path.basename(
        latest_report_file
    )

    # ==========================================
    # Read Latest Prediction Report
    # ==========================================

    try:

        report_df = pd.read_csv(
            latest_report_file
        )

    except Exception as e:

        return (
            f"Unable to read prediction report: {str(e)}"
        ), 500

    # ==========================================
    # Check Required Columns
    # ==========================================

    required_columns = [
        "Alert Priority",
        "Review Required"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in report_df.columns
    ]

    if missing_columns:

        return (
            "Required columns missing from prediction report: "
            + ", ".join(missing_columns)
        ), 400

    # ==========================================
    # Load Analyst Actions
    # ==========================================

    actions_df = load_analyst_actions()

    # ==========================================
    # Calculate Statistics
    # ==========================================

    critical_count = int(
        (
            report_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "critical"
        ).sum()
    )

    high_count = int(
        (
            report_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "high"
        ).sum()
    )

    medium_count = int(
        (
            report_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "medium"
        ).sum()
    )

    review_count = int(
        (
            report_df["Review Required"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "yes"
        ).sum()
    )

    # ==========================================
    # Priority Sorting
    # ==========================================

    priority_order = {
        "critical": 1,
        "high": 2,
        "medium": 3,
        "low": 4
    }

    report_df["Priority Order"] = (
        report_df["Alert Priority"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(priority_order)
        .fillna(5)
    )

    report_df = report_df.sort_values(
        by=[
            "Priority Order",
            "Confidence"
        ],
        ascending=[
            True,
            True
        ]
    )

    # ==========================================
    # All Alerts Option
    # ==========================================

    show_all = request.args.get("all") == "1"

    # ==========================================
    # Default Queue
    #
    # Critical
    # High
    # Medium
    # Review Required
    # ==========================================

    if not show_all:

        queue_df = report_df[
            (
                report_df["Alert Priority"]
                .astype(str)
                .str.strip()
                .str.lower()
                .isin([
                    "critical",
                    "high",
                    "medium"
                ])
            )
            |
            (
                report_df["Review Required"]
                .astype(str)
                .str.strip()
                .str.lower()
                == "yes"
            )
        ].copy()

    else:

        queue_df = report_df.copy()

    # ==========================================
    # Attach Analyst Status
    # ==========================================

    alerts = []

    for _, row in queue_df.iterrows():

        report_name = latest_report

        row_number = row["Row"]

        # Default status
        analyst_status = "Pending"
        action_timestamp = ""

        if not actions_df.empty:

            matching_action = actions_df[
                (
                    actions_df["Report"]
                    .astype(str)
                    .eq(str(report_name))
                )
                &
                (
                    actions_df["Row"]
                    .astype(str)
                    .eq(str(row_number))
                )
            ]

            if not matching_action.empty:

                latest_action = matching_action.iloc[-1]

                analyst_status = latest_action["Action"]

                action_timestamp = latest_action["Timestamp"]

        alert = row.to_dict()

        alert["Analyst Status"] = analyst_status

        alert["Action Timestamp"] = action_timestamp

        alerts.append(alert)

    # ==========================================
    # Remove Temporary Column
    # ==========================================

    # ==========================================
    # Console Information
    # ==========================================

    print("\n========== ANALYST QUEUE ==========")

    print(
        "Latest Report       :",
        latest_report
    )

    print(
        "Critical Alerts     :",
        critical_count
    )

    print(
        "High Alerts         :",
        high_count
    )

    print(
        "Medium Alerts       :",
        medium_count
    )

    print(
        "Review Required     :",
        review_count
    )

    print(
        "Queue Alerts        :",
        len(alerts)
    )

    print(
        "Show All            :",
        show_all
    )

    print(
        "Analyst Actions     :",
        len(actions_df)
    )

    print(
        "==================================="
    )

    # ==========================================
    # Render Queue
    # ==========================================

    return render_template(
        "analyst_queue.html",

        alerts=alerts,

        critical_count=critical_count,

        high_count=high_count,

        medium_count=medium_count,

        review_count=review_count,

        latest_report=latest_report,

        show_all=show_all
    )


# =====================================================
# Analyst Alert Action
# =====================================================

@app.route(
    "/analyst-action",
    methods=["POST"]
)
def analyst_action():

    # ==========================================
    # Get Form Data
    # ==========================================

    report = request.form.get(
        "report"
    )

    row = request.form.get(
        "row"
    )

    prediction = request.form.get(
        "prediction"
    )

    alert_priority = request.form.get(
        "alert_priority"
    )

    action = request.form.get(
        "action"
    )


    # ==========================================
    # Validate Action
    # ==========================================

    allowed_actions = [
        "Confirmed Threat",
        "False Positive",
        "Reviewed"
    ]

    if action not in allowed_actions:

        return (
            "Invalid analyst action.",
            400
        )

    # ==========================================
    # Validate Required Data
    # ==========================================

    if not report or not row:

        return (
            "Invalid alert information.",
            400
        )

    # ==========================================
    # Save Analyst Decision
    # ==========================================

    save_analyst_action(
        report=report,
        row=row,
        prediction=prediction,
        alert_priority=alert_priority,
        action=action
    )

    # ==========================================
    # Create Incident for Confirmed Threat
    # ==========================================

    if action == "Confirmed Threat":

        incident_id, incident_result = (
            create_incident_from_alert(
                report=report,
                row_number=row
            )
        )

        if incident_result == "created":
            print(
                "Incident Created :",
                incident_id
            )

        elif incident_result == "already_exists":
            print(
                "Incident Already Exists :",
                incident_id
            )

        else:
            print(
                "Incident Creation Failed :",
                incident_result
            )

    print(
        "\n========== ANALYST ACTION =========="
    )

    print(
        "Report          :",
        report
    )

    print(
        "Row             :",
        row
    )

    print(
        "Prediction      :",
        prediction
    )

    print(
        "Alert Priority  :",
        alert_priority
    )

    print(
        "Action          :",
        action
    )

    print(
        "===================================="
    )

    # ==========================================
    # Return to Queue
    # ==========================================

    return redirect(
        url_for(
            "analyst_queue"
        )
    )


# ==========================================
# UPDATE INCIDENT
# ==========================================

@app.route(
    "/update-incident",
    methods=["POST"]
)
def update_incident_route():

    incident_id = request.form.get(
        "incident_id"
    )

    status = request.form.get(
        "status"
    )

    notes = request.form.get(
        "notes",
        ""
    ).strip()

    resolution_summary = request.form.get(
        "resolution_summary",
        ""
    ).strip()

    assigned_analyst = request.form.get(
        "assigned_analyst",
        ""
    ).strip()

    if not incident_id:
        return (
            "Incident ID is required.",
            400
        )

    updated = update_incident(
        incident_id=incident_id,
        status=status,
        notes=notes,
        resolution_summary=resolution_summary,
        assigned_analyst=assigned_analyst
    )

    if not updated:
        return (
            "Incident not found.",
            404
        )

    return redirect(
        url_for(
            "incident_management"
        )
    )



# =====================================================
# Incident Management
# =====================================================

@app.route("/incident-management")
def incident_management():

    incidents_df = load_incidents()

    # ==========================================
    # Search & Filter Parameters
    # ==========================================

    search_query = request.args.get(
        "search",
        ""
    ).strip()

    status_filter = request.args.get(
        "status",
        ""
    ).strip()

    priority_filter = request.args.get(
        "priority",
        ""
    ).strip()

    threat_filter = request.args.get(
        "threat",
        ""
    ).strip()


    # ==========================================
    # Overall Statistics
    # ==========================================

    total_incidents = len(incidents_df)

    open_incidents = int(
        (
            incidents_df["Status"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "open"
        ).sum()
    )

    investigating_incidents = int(
        (
            incidents_df["Status"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "investigating"
        ).sum()
    )

    resolved_incidents = int(
        (
            incidents_df["Status"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "resolved"
        ).sum()
    )



    # ==========================================
    # Priority Statistics
    # ==========================================

    critical_incidents = int(
        (
            incidents_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "critical"
        ).sum()
    )

    high_incidents = int(
        (
            incidents_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "high"
        ).sum()
    )

    medium_incidents = int(
        (
            incidents_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "medium"
        ).sum()
    )

    low_incidents = int(
        (
            incidents_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "low"
        ).sum()
    )

    # ==========================================
    # Analyst Workload
    # ==========================================

    analyst_names = [
        "SOC Analyst 1",
        "SOC Analyst 2",
        "SOC Analyst 3",
        "Senior SOC Analyst"
    ]

    # Only Open and Investigating incidents
    # are considered active workload.
    active_incidents_df = incidents_df[
        incidents_df["Status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin([
            "open",
            "investigating"
        ])
    ].copy()

    analyst_workload = []

    for analyst in analyst_names:

        count = int(
            (
                active_incidents_df["Assigned Analyst"]
                .astype(str)
                .str.strip()
                .eq(analyst)
            ).sum()
        )

        analyst_workload.append({
            "analyst": analyst,
            "count": count
        })

    assigned_active_incidents = int(
        (
            active_incidents_df["Assigned Analyst"]
            .astype(str)
            .str.strip()
            .ne("")
            &
            active_incidents_df["Assigned Analyst"]
            .astype(str)
            .str.strip()
            .ne("nan")
        ).sum()
    )

    unassigned_active_incidents = int(
        (
            active_incidents_df["Assigned Analyst"]
            .astype(str)
            .str.strip()
            .isin([
                "",
                "nan"
            ])
        ).sum()
    )

    # ==========================================
    # Apply Search
    # ==========================================

    filtered_df = incidents_df.copy()

    if search_query:

        search_mask = (
            filtered_df["Incident ID"]
            .astype(str)
            .str.contains(
                search_query,
                case=False,
                na=False
            )
            |
            filtered_df["Prediction"]
            .astype(str)
            .str.contains(
                search_query,
                case=False,
                na=False
            )
            |
            filtered_df["Report"]
            .astype(str)
            .str.contains(
                search_query,
                case=False,
                na=False
            )
        )

        filtered_df = filtered_df[
            search_mask
        ]


    # ==========================================
    # Apply Status Filter
    # ==========================================

    if status_filter:

        filtered_df = filtered_df[
            filtered_df["Status"]
            .astype(str)
            .str.strip()
            .str.lower()
            ==
            status_filter.lower()
        ]


    # ==========================================
    # Apply Priority Filter
    # ==========================================

    if priority_filter:

        filtered_df = filtered_df[
            filtered_df["Alert Priority"]
            .astype(str)
            .str.strip()
            .str.lower()
            ==
            priority_filter.lower()
        ]


    # ==========================================
    # Apply Threat Level Filter
    # ==========================================

    if threat_filter:

        filtered_df = filtered_df[
            filtered_df["Threat Level"]
            .astype(str)
            .str.strip()
            .str.lower()
            ==
            threat_filter.lower()
        ]


    # ==========================================
    # Convert Filtered Incidents
    # ==========================================

    incidents = filtered_df.to_dict(
        orient="records"
    )


    # ==========================================
    # Render Incident Management
    # ==========================================

    return render_template(
        "incident_management.html",
        incidents=incidents,
        total_incidents=total_incidents,
        open_incidents=open_incidents,
        investigating_incidents=investigating_incidents,
        resolved_incidents=resolved_incidents,

        critical_incidents=critical_incidents,
        high_incidents=high_incidents,
        medium_incidents=medium_incidents,
        low_incidents=low_incidents,

        analyst_workload=analyst_workload,
        assigned_active_incidents=assigned_active_incidents,
        unassigned_active_incidents=unassigned_active_incidents,

        search_query=search_query,
        status_filter=status_filter,
        priority_filter=priority_filter,
        threat_filter=threat_filter
    )



@app.route("/incident/<incident_id>")
def incident_details(incident_id):

    incidents_df = load_incidents()

    if incidents_df.empty:
        return "Incident not found.", 404

    matching = incidents_df[
        incidents_df["Incident ID"]
        .astype(str)
        .eq(str(incident_id))
    ]

    if matching.empty:
        return "Incident not found.", 404

    incident = matching.iloc[-1].to_dict()

    # ==========================================
    # Load Incident Timeline
    # ==========================================

    timeline_df = load_incident_timeline()

    incident_timeline = timeline_df[
        timeline_df["Incident ID"]
        .astype(str)
        .eq(str(incident_id))
    ].copy()

    # ==========================================
    # Show newest event first
    # ==========================================

    if not incident_timeline.empty:

        incident_timeline = incident_timeline.iloc[::-1]

        incident_timeline = (
            incident_timeline
            .to_dict(orient="records")
        )

    else:

        incident_timeline = []

    return render_template(
        "incident_details.html",
        incident=incident,
        incident_timeline=incident_timeline
    )


# =====================================================
# Incident Details / Investigation
# =====================================================

@app.route("/incident/<incident_id>/report")
def incident_report(incident_id):

    incidents_df = load_incidents()

    if incidents_df.empty:
        return "Incident not found.", 404

    matching = incidents_df[
        incidents_df["Incident ID"]
        .astype(str)
        .eq(str(incident_id))
    ]

    if matching.empty:
        return "Incident not found.", 404

    incident = matching.iloc[-1].to_dict()

    # ==========================================
    # Load Incident Timeline
    # ==========================================

    timeline_df = load_incident_timeline()

    incident_timeline = timeline_df[
        timeline_df["Incident ID"]
        .astype(str)
        .eq(str(incident_id))
    ].copy()

    # ==========================================
    # Generate Report
    # ==========================================

    report_lines = []

    report_lines.append(
        "========================================"
    )
    report_lines.append(
        "       SECURITY INCIDENT REPORT"
    )
    report_lines.append(
        "========================================"
    )
    report_lines.append("")

    report_lines.append(
        f"Incident ID     : {incident.get('Incident ID', '')}"
    )

    report_lines.append(
        f"Report          : {incident.get('Report', '')}"
    )

    report_lines.append(
        f"Dataset Row     : {incident.get('Row', '')}"
    )

    report_lines.append(
        f"Prediction      : {incident.get('Prediction', '')}"
    )

    report_lines.append(
        f"Threat Level    : {incident.get('Threat Level', '')}"
    )

    report_lines.append(
        f"Confidence      : {incident.get('Confidence', '')}%"
    )

    report_lines.append(
        f"Alert Priority  : {incident.get('Alert Priority', '')}"
    )

    report_lines.append(
        f"Status          : {incident.get('Status', '')}"
    )

    report_lines.append(
        f"Created At      : {incident.get('Created At', '')}"
    )

    report_lines.append(
        f"Updated At      : {incident.get('Updated At', '')}"
    )

    resolved_at = incident.get(
        "Resolved At",
        ""
    )

    if pd.isna(resolved_at) or not str(resolved_at).strip():
        resolved_at = "Not resolved yet"

    report_lines.append(
        f"Resolved At     : {resolved_at}"
    )

    report_lines.append("")

    report_lines.append(
        "----------------------------------------"
    )
    report_lines.append(
        "          ANALYST INVESTIGATION"
    )
    report_lines.append(
        "----------------------------------------"
    )

    analyst_notes = incident.get(
        "Analyst Notes",
        ""
    )

    if pd.isna(analyst_notes):
        analyst_notes = ""

    if str(analyst_notes).strip():

        report_lines.append(
            str(analyst_notes)
        )

    else:

        report_lines.append(
            "No analyst notes recorded."
        )

    report_lines.append("")

    report_lines.append(
        "----------------------------------------"
    )
    report_lines.append(
        "               RESOLUTION"
    )
    report_lines.append(
        "----------------------------------------"
    )

    resolution_summary = incident.get(
        "Resolution Summary",
        ""
    )

    if pd.isna(resolution_summary) or not str(resolution_summary).strip():
        report_lines.append(
            "Not resolved yet."
        )
    else:
        report_lines.append(
            str(resolution_summary)
        )

    report_lines.append("")

    report_lines.append(
        "----------------------------------------"
    )
    report_lines.append(
        "          INCIDENT TIMELINE"
    )
    report_lines.append(
        "----------------------------------------"
    )

    if not incident_timeline.empty:

        for _, event in incident_timeline.iterrows():

            report_lines.append(
                f"Event     : {event.get('Event', '')}"
            )

            report_lines.append(
                f"Timestamp : {event.get('Timestamp', '')}"
            )

            report_lines.append(
                f"Status    : {event.get('Status', '')}"
            )

            notes = event.get("Notes", "")

            if pd.isna(notes):
                notes = ""

            if str(notes).strip():

                report_lines.append(
                    f"Notes     : {notes}"
                )

            report_lines.append("")

    else:

        report_lines.append(
            "No timeline events recorded."
        )

        report_lines.append("")

    report_lines.append(
        "========================================"
    )
    report_lines.append(
        "             END OF REPORT"
    )
    report_lines.append(
        "========================================"
    )

    report_text = "\n".join(
        report_lines
    )

    # ==========================================
    # Save Report
    # ==========================================

    os.makedirs(
        "reports",
        exist_ok=True
    )

    report_filename = (
        f"incident_report_{incident_id}.txt"
    )

    report_path = os.path.join(
        "reports",
        report_filename
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report_text)

    print(
        "\n========== INCIDENT REPORT =========="
    )

    print(
        "Incident ID :",
        incident_id
    )

    print(
        "Report File :",
        report_path
    )

    print(
        "======================================"
    )

    return send_file(
        report_path,
        as_attachment=True,
        download_name=report_filename,
        mimetype="text/plain"
    )



    # ==========================================
    # Show newest event first
    # ==========================================

    if not incident_timeline.empty:

        incident_timeline = incident_timeline.iloc[::-1]

        incident_timeline = (
            incident_timeline
            .to_dict(orient="records")
        )

    else:

        incident_timeline = []

    return render_template(
        "incident_details.html",
        incident=incident,
        incident_timeline=incident_timeline
    )



# =====================================================
# Prediction History
# =====================================================

@app.route("/history")
def history():

    if not login_required():
        return redirect(url_for("login"))

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)

        # ==========================================
        # Get Detection History from MySQL
        # ==========================================
        cursor.execute(
            """
            SELECT
                d.id AS dataset_id,
                d.filename,
                d.record_count,
                d.uploaded_at,
                d.report_filename,
                dr.id AS detection_id
            FROM datasets d
            LEFT JOIN detection_records dr
                ON dr.dataset_id = d.id
            ORDER BY d.uploaded_at DESC
            """
        )

        database_history = cursor.fetchall()

        history_data = []

        # ==========================================
        # Build History Data
        # ==========================================
        for item in database_history:

            detection_id = item["detection_id"]

            benign_count = 0
            attack_count = 0

            # --------------------------------------
            # Count predictions for this detection
            # --------------------------------------
            if detection_id:

                cursor.execute(
                    """
                    SELECT
                        SUM(
                            CASE
                                WHEN UPPER(TRIM(prediction)) = 'BENIGN'
                                THEN 1
                                ELSE 0
                            END
                        ) AS benign_count,

                        COUNT(*) AS total_count

                    FROM prediction_results

                    WHERE detection_id = %s
                    """,
                    (detection_id,)
                )

                statistics = cursor.fetchone()

                if statistics:

                    benign_count = int(
                        statistics["benign_count"] or 0
                    )

                    total_count = int(
                        statistics["total_count"] or 0
                    )

                    attack_count = (
                        total_count - benign_count
                    )

            # --------------------------------------
            # Threat Status
            # --------------------------------------
            if attack_count > 0:
                threat_status = "THREATS DETECTED"
            else:
                threat_status = "SAFE"

            # --------------------------------------
            # Format Date
            # --------------------------------------
            uploaded_at = item["uploaded_at"]

            if uploaded_at:
                date = uploaded_at.strftime(
                    "%d %b %Y, %I:%M %p"
                )
            else:
                date = "N/A"

            # --------------------------------------
            # Report filename
            # --------------------------------------
            report_filename = (
                item["report_filename"]
            )

            # --------------------------------------
            # History Record
            # --------------------------------------
            history_data.append({

                "date": date,

                "filename": item["filename"],

                "report_filename":
                    report_filename,

                "record_count":
                    int(item["record_count"] or 0),

                "benign_count":
                    benign_count,

                "attack_count":
                    attack_count,

                "threat_status":
                    threat_status,

                "download_url":
                    (
                        "/download-report?file="
                        + report_filename
                    )
                    if report_filename
                    else "",

                "view_url":
                    (
                        "/view-report?file="
                        + report_filename
                    )
                    if report_filename
                    else ""
            })

        # ==========================================
        # History Summary
        # ==========================================
        total_reports = len(history_data)

        if history_data:
            latest_report = history_data[0]["date"]
        else:
            latest_report = "N/A"

        return render_template(
            "history.html",
            history=history_data,
            total_reports=total_reports,
            latest_report=latest_report
        )

    except Exception as e:

        print(
            "MySQL History Error:",
            str(e)
        )

        return (
            f"Unable to load detection history: {str(e)}",
            500
        )

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()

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
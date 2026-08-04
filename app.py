from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# ==========================
# Load Trained AI Model
# ==========================
MODEL_PATH = "dataset/models/random_forest_model.pkl"
model = joblib.load(MODEL_PATH)

print("✅ AI Model Loaded Successfully!")

# ==========================
# Upload Folder
# ==========================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ==========================
# Home Page
# ==========================
@app.route("/")
def home():
    return render_template("index.html")


# ==========================
# Prediction Page
# ==========================
@app.route("/predict", methods=["GET", "POST"])
def predict():

    prediction = ""

    if request.method == "POST":

        file = request.files["dataset"]

        if file:

            # Save uploaded file
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            # Read uploaded dataset
            df = pd.read_parquet(filepath)

            print("\n========== Uploaded Dataset ==========")
            print(df.columns.tolist())

            # Remove Label column
            if "Label" in df.columns:
                df = df.drop(columns=["Label"])

            print(f"\nFeatures used for prediction: {df.shape[1]}")

            # Make prediction
            predictions = model.predict(df)

            print("\nPrediction completed successfully!")
            print("First 10 predictions:")
            print(predictions[:10])

            prediction = (
                f"Prediction completed successfully!\n"
                f"Total records analyzed: {len(predictions)}"
            )

    return render_template(
        "predict.html",
        prediction=prediction
    )


# ==========================
# Run Flask
# ==========================
if __name__ == "__main__":
    app.run(debug=True)
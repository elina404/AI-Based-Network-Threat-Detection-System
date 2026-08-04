from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

# Folder to save uploaded files
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model
model = joblib.load("dataset/models/random_forest_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():

    prediction = None

    if request.method == "POST":

        file = request.files["dataset"]

        if file.filename != "":

            filepath = os.path.join(UPLOAD_FOLDER, file.filename)

            file.save(filepath)

            prediction = f"File uploaded successfully! File name: {file.filename}"

    return render_template(
        "predict.html",
        prediction=prediction
    )


if __name__ == "__main__":
    app.run(debug=True)
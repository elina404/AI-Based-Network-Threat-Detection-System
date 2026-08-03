import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Load one dataset file (CSV or Parquet)
file_path = "cicids2017/Portscan-Friday-no-metadata.parquet"

if file_path.lower().endswith(".csv"):
    df = pd.read_csv(file_path)
elif file_path.lower().endswith(".parquet"):
    df = pd.read_parquet(file_path)
else:
    raise ValueError(f"Unsupported file type: {file_path}")

# Drop non‑numeric / unnecessary columns if any
df = df.dropna()  # remove rows with NaN

# Choose only numeric columns and 'Label'
numeric_cols = df.select_dtypes(include=["number"]).columns
df = df[numeric_cols.tolist() + ["Label"]]

# Convert labels to 0 = BENIGN, 1 = ATTACK
df["Label"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

X = df.drop("Label", axis=1)
y = df["Label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
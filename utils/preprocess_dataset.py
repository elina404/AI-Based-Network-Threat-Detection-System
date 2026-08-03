from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# ==========================================
# Step 1: Load all Parquet files
# ==========================================

data_folder = Path("dataset/raw/cicids2017")

parquet_files = sorted(data_folder.glob("*.parquet"))

df_list = []

print("Loading dataset...\n")

for file in parquet_files:
    print(f"Reading: {file.name}")
    df = pd.read_parquet(file)
    df_list.append(df)

# Combine all datasets
dataset = pd.concat(df_list, ignore_index=True)

print("\nOriginal Shape:", dataset.shape)

# ==========================================
# Step 2: Remove duplicate rows
# ==========================================

dataset = dataset.drop_duplicates()

print("After Removing Duplicates:", dataset.shape)

# ==========================================
# Step 3: Create required folders
# ==========================================

Path("dataset/processed").mkdir(parents=True, exist_ok=True)
Path("dataset/models").mkdir(parents=True, exist_ok=True)

# ==========================================
# Step 4: Save cleaned dataset
# ==========================================

dataset.to_parquet(
    "dataset/processed/cleaned_dataset.parquet",
    index=False
)

print("Cleaned dataset saved successfully.")

# ==========================================
# Step 5: Encode labels
# ==========================================

encoder = LabelEncoder()

dataset["Label"] = encoder.fit_transform(dataset["Label"])

# Save label encoder
joblib.dump(
    encoder,
    "dataset/models/label_encoder.pkl"
)

print("Label encoder saved.")

# ==========================================
# Step 6: Split Features and Labels
# ==========================================

X = dataset.drop("Label", axis=1)
y = dataset["Label"]

# ==========================================
# Step 7: Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==========================================
# Step 8: Save processed data
# ==========================================

joblib.dump(
    X_train,
    "dataset/processed/X_train.pkl"
)

joblib.dump(
    X_test,
    "dataset/processed/X_test.pkl"
)

joblib.dump(
    y_train,
    "dataset/processed/y_train.pkl"
)

joblib.dump(
    y_test,
    "dataset/processed/y_test.pkl"
)

print("\nProcessed datasets saved successfully.")

print("\n=========================================")
print("Data Preprocessing Completed Successfully")
print("=========================================")
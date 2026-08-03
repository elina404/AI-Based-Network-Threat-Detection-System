from pathlib import Path
import pandas as pd

# Folder containing parquet files
data_folder = Path("dataset/raw/cicids2017")

# Find all parquet files
parquet_files = sorted(data_folder.glob("*.parquet"))

print(f"Found {len(parquet_files)} parquet files.\n")

df_list = []

for file in parquet_files:
    print(f"Reading: {file.name}")

    try:
        df = pd.read_parquet(file)
        print(f"✓ Loaded successfully: {df.shape}")
        df_list.append(df)

    except Exception as e:
        print(f"✗ Error while reading {file.name}")
        print(e)

print("\nCombining datasets...")

dataset = pd.concat(df_list, ignore_index=True)

print("Done!")
print("Dataset Shape:", dataset.shape)

print("\nColumn Names:")
print(dataset.columns.tolist())

print("\nFirst 5 Rows:")
print(dataset.head())


print("\n==============================")
print("Dataset Information")
print("==============================")
print(dataset.info())

print("\n==============================")
print("Missing Values")
print("==============================")
print(dataset.isnull().sum())

print("\n==============================")
print("Duplicate Rows")
print("==============================")
print(dataset.duplicated().sum())

print("\n==============================")
print("Class Distribution")
print("==============================")
print(dataset["Label"].value_counts())
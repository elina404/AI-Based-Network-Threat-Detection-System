import pandas as pd

# Read one Parquet file
df = pd.read_parquet(
    "dataset/raw/cicids2017/Benign-Monday-no-metadata.parquet"
)

print("Original Shape:", df.shape)

# Take the first 100 rows
test_df = df.head(100)

# Save as CSV
test_df.to_csv("test_dataset.csv", index=False)

print("✅ test_dataset.csv created successfully!")
print("CSV Shape:", test_df.shape)
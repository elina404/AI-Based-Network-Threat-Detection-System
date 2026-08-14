print("=== FEATURE IMPORTANCE ANALYSIS STARTED ===")

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# Step 1: Load Trained Model
# ==========================================

print("\nLoading trained Random Forest model...")

model = joblib.load(
    "dataset/models/random_forest_model.pkl"
)

print("Model loaded successfully!")

# ==========================================
# Step 2: Load Training Dataset
# ==========================================

print("\nLoading training dataset...")

X_train = joblib.load(
    "dataset/processed/X_train.pkl"
)

print("Training dataset loaded successfully!")
print("Training samples :", X_train.shape[0])
print("Number of features:", X_train.shape[1])

# ==========================================
# Step 3: Get Feature Names
# ==========================================

feature_names = X_train.columns

print("\nFeature names loaded successfully!")

# ==========================================
# Step 4: Extract Feature Importance
# ==========================================

print("\nCalculating feature importance...")

importance_values = model.feature_importances_

print("Feature importance calculated successfully!")

# ==========================================
# Step 5: Create Importance DataFrame
# ==========================================

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort from highest to lowest importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Reset index
importance_df = importance_df.reset_index(
    drop=True
)

# ==========================================
# Step 6: Display Top 20 Features
# ==========================================

print("\n========== TOP 20 IMPORTANT FEATURES ==========")

for index, row in importance_df.head(20).iterrows():

    print(
        f"{index + 1:2d} | "
        f"{row['Feature']:<35} | "
        f"{row['Importance']:.6f}"
    )

print("===============================================")

# ==========================================
# Step 7: Create Reports Folder
# ==========================================

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# Step 8: Save Complete Feature Importance
# ==========================================

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

print(
    "\nComplete feature importance saved to:"
    " reports/feature_importance.csv"
)

# ==========================================
# Step 9: Save Text Report
# ==========================================

with open(
    "reports/feature_importance.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "==============================================\n"
    )

    file.write(
        "       RANDOM FOREST FEATURE IMPORTANCE\n"
    )

    file.write(
        "==============================================\n\n"
    )

    file.write(
        "Total features: "
        + str(len(importance_df))
        + "\n\n"
    )

    file.write(
        "========== ALL FEATURES ==========\n\n"
    )

    for index, row in importance_df.iterrows():

        file.write(
            f"{index + 1:2d} | "
            f"{row['Feature']:<35} | "
            f"{row['Importance']:.6f}\n"
        )

print(
    "Feature importance text report saved successfully!"
)

# ==========================================
# Step 10: Plot Top 20 Features
# ==========================================

print("\nCreating feature importance chart...")

top_features = importance_df.head(20)

plt.figure(
    figsize=(12, 8)
)

plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.xlabel(
    "Feature Importance"
)

plt.ylabel(
    "Network Feature"
)

plt.title(
    "Top 20 Random Forest Feature Importances"
)

plt.tight_layout()

# ==========================================
# Step 11: Save Chart
# ==========================================

plt.savefig(
    "reports/feature_importance_top20.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Feature importance chart saved successfully!"
)

# ==========================================
# Completion
# ==========================================

print("\n=== FEATURE IMPORTANCE ANALYSIS COMPLETED ===")
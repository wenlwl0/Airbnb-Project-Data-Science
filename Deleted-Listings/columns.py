import pandas as pd

df1 = pd.read_csv("Datasets/listings dec 2025.csv")
df2 = pd.read_csv("Datasets/listings march 2026.csv")

# Convert IDs into sets for comparison
id_col = "id"
ids1 = set(df1[id_col].dropna())
ids2 = set(df2[id_col].dropna())

# Lists all column names in the December and March datasets
print("December 2025 columns:", len(df1.columns))
for col in df1.columns:
    print(col)

print("\nMarch 2026 columns:", len(df2.columns))
for col in df2.columns:
    print(col)

# Finds columns present in December but absent from March
december_only_columns = [
    col for col in df1.columns if col not in df2.columns
]

print("Number of December-only columns:", len(december_only_columns))
print("\nColumns:")
for col in december_only_columns:
    print(col)
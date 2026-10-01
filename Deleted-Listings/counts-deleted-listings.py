import pandas as pd

df1 = pd.read_csv("Datasets/listings dec 2025.csv")
df2 = pd.read_csv("Datasets/listings march 2026.csv")

# Convert IDs into sets for comparison
id_col = "id"
ids1 = set(df1[id_col].dropna())
ids2 = set(df2[id_col].dropna())

# Finds IDs that were in December but not in March
eliminated_listings = ids1 - ids2

# Counts the number of those IDs
print("\nNumber of listings that were deleted from:")
print("Dec 2025 → March 2026:", len(eliminated_listings))

# Finds total number of listings in each dataset
print("\nTotal listings in Dec 2025:", len(df1))
print("Total listings in March 2026:", len(df2))

# Checks how many IDs appear in both datasets
print("\nMatching IDs:", len(ids1 & ids2))

# Checks how many December listings disappeared by March
print("December listings missing from March:", len(eliminated_listings))
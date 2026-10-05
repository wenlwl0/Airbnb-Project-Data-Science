import pandas as pd

df1 = pd.read_csv("Datasets/listings dec 2025.csv")
df2 = pd.read_csv("Datasets/listings march 2026.csv")

# Convert IDs into sets for comparison
id_col = "id"
ids1 = set(df1[id_col].dropna())
ids2 = set(df2[id_col].dropna())

# Finds total rows and columns in each dataset
print("\nDecember 2025:")
print("Total rows:", df1.shape[0])
print("Total columns:", df1.shape[1])

print("\nMarch 2026:")
print("Total rows:", df2.shape[0])
print("Total columns:", df2.shape[1])

# Counts unique IDs, excluding missing values
print("\nNumber of Unique IDs in December 2025:", df1["id"].nunique())
print("Number of Unique IDs in March 2026:", df2["id"].nunique())

# Finds IDs that were in December but not in March
eliminated_listings = ids1 - ids2

# Counts the number of those IDs
print("\nNumber of listings missing:")
print("December 2025 listings absent from March 2026:", len(eliminated_listings))

# Finds IDs present in March but absent in December
march_only_listings = ids2 - ids1
print("March 2026 listings absent from December 2025:", len(march_only_listings))

# Checks how many IDs appear in both datasets
print("\nMatching IDs:", len(ids1 & ids2))
# This script displays the IDs of listings that were deleted between December 2025 and March 2026

import pandas as pd
df1 = pd.read_csv("Datasets/listings dec 2025.csv")
df2 = pd.read_csv("Datasets/listings march 2026.csv")

# Converts IDs into sets for comparison
id_col = "id"
ids1 = set(df1[id_col].dropna())
ids2 = set(df2[id_col].dropna())

# Finds IDs that disappeared between the datasets
deleted_listings = ids1 - ids2

# Joins those IDs and displays them in separated lines
header = "Listing ids that were in dec 2025 that are no longer in march 2026:"
ids_string = "\n".join(str(listing_id) for listing_id in deleted_listings)
print(f"{header}\n{ids_string}")

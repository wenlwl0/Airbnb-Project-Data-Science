# Listing churn feature analysis

Install the Python dependencies with `python3 -m pip install -r requirements.txt`,
then run `python3 listing_churn_analysis.py` to train the churn model and
generate the top-20 and all-feature importance charts, feature-distribution
report, geography charts, amenity charts, dashboard data, and listing-pattern
frequency CSV in `outputs/`.

The churn model compares the December 2025 and September 2026 snapshots.
Feature and amenity relationships are shown as overlaid density curves: red
for listings absent in September and green for listings present in both
snapshots. Amenity indicators are exported as binary columns for amenities
reported by at least 100 baseline listings.

The dashboard also groups listings by their unique four-snapshot presence
pattern across December 2025, March 2026, June 2026, and September 2026. Each
pattern appears once with the number of listings matching it; individual
listing IDs are not shown in this summary or its CSV.

At the bottom, descriptive statistics compare the top numeric predictors
between retained and disappeared listings using medians and interquartile
ranges, and show disappearance/retention rates for selected categories. These
are observational comparisons, not causal effects or guaranteed predictions.
The final one-hot encoding section lists the categorical predictors used by
the model, the number of generated indicator columns, and examples of those
indicators. Categories with fewer than 25 training examples are grouped.

To open the dashboard locally, start a static server from the project root:

```sh
python3 -m http.server 8000
```

Then visit `http://localhost:8000/`.

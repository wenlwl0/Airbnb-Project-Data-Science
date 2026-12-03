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
listing IDs are not shown in this summary or its CSV. The dashboard visualizes
the pattern counts as horizontal bars and reports missing-value counts and
row percentages for every column in each snapshot. A column absent from a
snapshot is labeled as not present in that dataset.

Supplemental dashboard EDA visualizes listing-ID disappearance by exact host
portfolio size, without combining portfolio sizes into ranges. The final
`has_availability` audit compares the same holdout ROC AUC with and without
that December baseline feature and reports its missingness by September
presence outcome. A field recorded before the outcome is not direct temporal
leakage by construction, but availability-field missingness may proxy for
collection coverage. These analyses describe snapshot visibility only: an ID
missing in a later scrape does not establish that a listing was booked,
unavailable for particular dates, or permanently removed. The random holdout
ablation does not establish future-period generalization or causality.

At the bottom, descriptive statistics compare the top numeric predictors
between retained and disappeared listings using medians and interquartile
ranges, and show disappearance/retention rates for selected categories. These
are observational comparisons, not causal effects or guaranteed predictions.
The final one-hot encoding section lists the categorical predictors used by
the model, the number of generated indicator columns, and examples of those
indicators. Categories with fewer than 25 training examples are grouped.

Run `python3 neural_networks_clustering.py` for the instructor-style logistic
regression and Keras neural-network comparison, SHAP feature summaries,
numeric-feature exploration, K-means and hierarchical clustering, listing
similarities, and KNN RMSE analysis. Results are saved in
`outputs/neural_networks_clustering/`. The neural-network comparison uses a
stratified 80/20 holdout; K-means uses up to 5,000 listings, hierarchical
clustering and pairwise distances use up to 750, and KNN uses up to 7,500 so
the similarity analyses remain practical. Clustering and similarity results
are descriptive; the target measures absence from the September snapshot, not
bookings or confirmed listing removals.
The SHAP charts use 50 training listings as the background and limit each
Kernel SHAP fit to five active one-hot/continuous features to keep explanations
stable for the expanded feature matrix.

To open the dashboard locally, start a static server from the project root:

```sh
python3 -m http.server 8000
```

Then visit `http://localhost:8000/`.

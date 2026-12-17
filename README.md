# Listing churn feature analysis

Install the Python dependencies with `python3 -m pip install -r requirements.txt`,
then run `python3 listing_churn_analysis.py` to train the churn model and
generate the top-20 and all-feature importance charts, feature-distribution
report, geography charts, amenity charts, dashboard data, and listing-pattern
frequency CSV in `outputs/`. It also refreshes `outputs/eda_summary.csv`,
`outputs/eda_report.md`, `outputs/data_preparation_summary.md`, and the
publication-oriented cohort charts in `outputs/eda/`. Source snapshots remain
unchanged; `Datasets/cleaned.csv` is regenerated from the shared cohort builder.

Run `python3 text_analysis.py` to compare December-, March-, and June-to-
September disappearance models using structured predictors, descriptions with
TF-IDF, and both together. Each baseline uses its own snapshot and host-grouped
holdout; TF-IDF is fitted on training hosts only. Held-out ROC-AUC/average-
precision metrics and per-term coefficient stability across host-grouped
training folds are written to `outputs/text_analysis/`. Absence means not
observed in the September snapshot, not confirmed permanent removal.

Raw snapshot-level EDA is separate from modeling-cohort EDA. Dataset
dimensions, consecutive-snapshot transitions, and original null counts use
each complete source snapshot. All cohort-level analyses share the same
eligible listing-level cohort built by
`01_feature_engineering.ipynb` and `listing_churn_analysis.py`. A listing is
excluded if it disappears and later reappears, or if it first appears in the
September 2026 snapshot. For the remaining cohort, `churn=1` means absent in
September and `churn=0` means present. Retained listings use their June 2026
row; churned listings use their last observed pre-September row. The `age`
feature counts three months per observed snapshot from first appearance
through the selected feature snapshot, inclusive. The notebook writes the
cohort to `Datasets/cleaned.csv` and its exclusion summary to
`Datasets/cleaned_cohort_report.json`.

**Modeling limitation:** feature-snapshot selection for churned listings is
based on when they later disappear. The resulting analysis is retrospective
and outcome-conditioned; its holdout scores do not establish prospective
next-quarter performance. A future deployment claim needs a time-aligned
cohort with predictors available at a common prediction date and multiple
forecast horizons. Listing-ID absence measures snapshot visibility only; it
does not establish booking status or confirmed permanent removal.

The feature-analysis script reports class-normalized feature distributions
and amenity relationships (red for churned, green for retained). The
publication outputs provide means, medians, sample standard deviations,
quartiles, and observed sample sizes for all prepared numeric features, plus
category counts, churn rates, and the corresponding denominators. Amenity
indicators are exported for amenities reported by at least 100 eligible
cohort listings. Random-forest evaluation and the neural-network/KNN
comparisons use host-grouped holdouts to keep each host on one side of a
split. Clustering summarizes the same filtered cohort and target.

The dashboard also groups listings by their unique four-snapshot presence
pattern across December 2025, March 2026, June 2026, and September 2026. Each
pattern appears once with the number of listings matching it; individual
listing IDs are not shown in this summary or its CSV. The dashboard visualizes
the pattern counts as horizontal bars and reports missing-value counts and
row percentages for every column in each snapshot. A column absent from a
snapshot is labeled as not present in that dataset.

Supplemental dashboard EDA visualizes listing-ID disappearance by exact host
portfolio size within the eligible modeling cohort, without combining
portfolio sizes into ranges. The
`has_availability` audit uses the selected pre-September feature row. Although
the field itself precedes the September outcome, choosing different feature
dates based on eventual churn may leak outcome timing; this is reported as a
retrospective proxy-risk analysis, not a prospective model audit. The
dashboard reports a same-split, same-settings Random Forest ROC-AUC comparison
with and without this field, and missingness by outcome. Missingness may
reflect collection procedures, listing inactivity, or the outcome-conditioned
selected snapshot. The current modeling pipeline does not transfer values
between snapshots; model imputers are fit on training rows only.

At the bottom, descriptive statistics compare the top numeric predictors
between retained and churned listings using medians and interquartile
ranges, and show disappearance/retention rates for selected categories. These
are observational comparisons, not causal effects or guaranteed predictions.
The final one-hot encoding section lists the categorical predictors used by
the model, the number of generated indicator columns, and examples of those
indicators. Categories with fewer than 25 training examples are grouped.

Run `python3 -m NeuralNetwork.neural_networks_clustering` for the logistic
regression and Keras neural-network comparison, SHAP feature summaries,
numeric-feature exploration, K-means and hierarchical clustering, listing
similarities, and KNN RMSE analysis. Results are saved in
`outputs/neural_networks_clustering/`. The neural-network comparison uses a
stratified host-group holdout; K-means uses up to 5,000 listings, hierarchical
clustering and pairwise distances use up to 750, and KNN uses up to 7,500 so
the similarity analyses remain practical. Clustering and similarity results
are descriptive and use the same September cohort and outcome definition.
The SHAP charts use 50 training listings as the background and limit each
Kernel SHAP fit to five active one-hot/continuous features to keep explanations
stable for the expanded feature matrix.

`02_modeling.ipynb` includes the entropy/information-gain demonstration,
one-hot encoding, train/test evaluation, depth comparison, host-group
cross-validation, Optuna grid search, OOF threshold selection, confusion
matrix, ROC/AUC, lift/profit curves, and feature importances. A sliding or
expanding time-window evaluation is intentionally not claimed for the single
September endpoint; see the retrospective timing limitation above. Profit
curves use illustrative normalized benefit/cost values and must be replaced
with approved business economics before use. The fitted pipeline is saved as
`models/decision_tree.joblib`; its selected OOF threshold and target definition
are saved in `models/decision_tree_threshold.json`.

The web dashboard labels the initial tables as raw snapshot-level EDA and the
subsequent charts as the eligible modeling cohort. Download the paper-ready
reports from `outputs/eda_report.md` and
`outputs/data_preparation_summary.md`; complete structured statistics are in
`outputs/listing_churn_dashboard.json`.

To open the dashboard locally, start a static server from the project root:

```sh
python3 -m http.server 8000
```

Then visit `http://localhost:8000/` for the full dashboard or
`http://localhost:8000/text-analysis.html` for the TF-IDF description analysis.

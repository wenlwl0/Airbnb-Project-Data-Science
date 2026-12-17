"""Neural-network and similarity analyses for Airbnb listing churn."""

from __future__ import annotations

from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances, root_mean_squared_error, roc_auc_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import listing_churn_analysis as churn_analysis


OUTPUT_DIR = churn_analysis.ROOT / "outputs" / "neural_networks_clustering"
RANDOM_STATE = 99
CLUSTER_RANDOM_STATE = 13
MAX_KMEANS_LISTINGS = 5_000
MAX_HIERARCHICAL_LISTINGS = 750
MAX_DENDROGRAM_LISTINGS = 150
MAX_KNN_LISTINGS = 7_500
KMEANS_CLUSTER_COUNT = 5
HIERARCHICAL_CLUSTER_COUNT = 6


def _build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median", add_indicator=True))],
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    min_frequency=25,
                    sparse_output=False,
                ),
            ),
        ],
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        sparse_threshold=0,
    )


def _load_seaborn():
    try:
        import seaborn
    except ImportError as error:
        raise ImportError(
            "Seaborn is required for the cluster heatmaps. Install dependencies "
            "with `python3 -m pip install -r requirements.txt`."
        ) from error
    return seaborn


def _fit_neural_networks(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Callable[[np.ndarray], np.ndarray],
]:
    try:
        import tensorflow as tf
    except ImportError as error:
        raise ImportError(
            "TensorFlow is required for this analysis. Install dependencies "
            "with `python3 -m pip install -r requirements.txt`."
        ) from error

    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    train_indices, test_indices = churn_analysis.host_group_holdout_indices(
        target,
        groups,
        n_splits=5,
        random_state=RANDOM_STATE,
    )
    x_train = features.iloc[train_indices]
    x_test = features.iloc[test_indices]
    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]

    preprocessor = _build_preprocessor(numeric_columns, categorical_columns)
    x_train_encoded = preprocessor.fit_transform(x_train)
    x_test_encoded = preprocessor.transform(x_test)
    feature_names = preprocessor.get_feature_names_out()

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_encoded)
    x_test_scaled = scaler.transform(x_test_encoded)
    y_train_values = y_train.to_numpy(dtype=np.float32)

    model_auc_scores: dict[str, float] = {}
    logistic_model = LogisticRegression(solver="liblinear", max_iter=1_000)
    logistic_model.fit(x_train_scaled, y_train)
    logistic_probabilities = logistic_model.predict_proba(x_test_scaled)[:, 1]
    model_auc_scores["Logistic Regression"] = float(
        roc_auc_score(y_test, logistic_probabilities),
    )

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    simple_model = tf.keras.models.Sequential()
    simple_model.add(
        tf.keras.layers.Dense(
            12,
            input_shape=(x_train_scaled.shape[1],),
            activation="relu",
        ),
    )
    simple_model.add(tf.keras.layers.Dense(8, activation="relu"))
    simple_model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    simple_model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    simple_model.fit(
        x_train_scaled,
        y_train_values,
        epochs=20,
        batch_size=128,
        verbose=1,
    )
    simple_probabilities = simple_model.predict(x_test_scaled, verbose=0).ravel()
    model_auc_scores["Simple NN"] = float(
        roc_auc_score(y_test, simple_probabilities),
    )

    extra_model = tf.keras.models.Sequential()
    extra_model.add(
        tf.keras.layers.Dense(
            12,
            input_shape=(x_train_scaled.shape[1],),
            activation="relu",
        ),
    )
    extra_model.add(tf.keras.layers.Dropout(0.3))
    extra_model.add(tf.keras.layers.Dense(8, activation="relu"))
    extra_model.add(tf.keras.layers.Dropout(0.3))
    extra_model.add(tf.keras.layers.Dense(6, activation="relu"))
    extra_model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    extra_model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    extra_model.fit(
        x_train_scaled,
        y_train_values,
        epochs=20,
        batch_size=128,
        verbose=1,
    )
    extra_probabilities = extra_model.predict(x_test_scaled, verbose=0).ravel()
    model_auc_scores["Extra NN"] = float(
        roc_auc_score(y_test, extra_probabilities),
    )

    print(f"Neural-network random state = {RANDOM_STATE}")
    print("Holdout ROC AUC:")
    for model_name, auc_score in model_auc_scores.items():
        print(f"{model_name}: {auc_score:.4f}")
    extra_model.summary()

    auc_results = pd.DataFrame(
        [
            {"model": model_name, "roc_auc": auc_score}
            for model_name, auc_score in model_auc_scores.items()
        ],
    )
    auc_results.to_csv(OUTPUT_DIR / "neural_network_auc.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(auc_results["model"], auc_results["roc_auc"], color="#4C78A8")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Holdout ROC AUC")
    axis.set_title("Logistic Regression and Neural Network Comparison")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "neural_network_auc.png", dpi=160)
    plt.close(figure)

    return (
        auc_results,
        x_train_scaled,
        x_test_scaled,
        feature_names,
        lambda values: extra_model.predict(values, verbose=0),
    )


def _run_shap_analysis(
    x_train_scaled: np.ndarray,
    x_test_scaled: np.ndarray,
    feature_names: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
) -> None:
    try:
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP is required for the neural-network feature analysis. "
            "Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from error

    rng = np.random.default_rng(RANDOM_STATE)
    background_size = min(50, len(x_train_scaled))
    test_size = min(100, len(x_test_scaled))
    background_indices = rng.choice(
        len(x_train_scaled),
        size=background_size,
        replace=False,
    )
    test_indices = rng.choice(len(x_test_scaled), size=test_size, replace=False)
    background = x_train_scaled[background_indices]
    test_sample = x_test_scaled[test_indices]

    explainer = shap.KernelExplainer(predict, background)
    # One-hot encoding expands listings to hundreds of features; the instructor's
    # 50-sample Kernel SHAP budget cannot fit all of them at once.
    shap_values = explainer.shap_values(
        test_sample,
        nsamples=50,
        l1_reg="num_features(5)",
    )
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]
    if shap_values.ndim != 2 or shap_values.shape[1] != len(feature_names):
        raise RuntimeError(
            "SHAP returned an unexpected feature-importance array shape: "
            f"{shap_values.shape}.",
        )
    if not np.isfinite(shap_values).all():
        raise RuntimeError("SHAP returned non-finite feature-importance values.")

    shap.summary_plot(
        shap_values,
        test_sample,
        feature_names=feature_names,
        rng=np.random.default_rng(RANDOM_STATE),
        show=False,
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "neural_network_shap_summary.png", dpi=160)
    plt.close()

    shap.summary_plot(
        shap_values,
        test_sample,
        feature_names=feature_names,
        plot_type="bar",
        rng=np.random.default_rng(RANDOM_STATE),
        show=False,
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "neural_network_shap_importance.png", dpi=160)
    plt.close()


def _plot_feature_exploration(
    numeric_features: pd.DataFrame,
    target: pd.Series,
) -> None:
    numeric_features.describe().T.to_csv(
        OUTPUT_DIR / "numeric_feature_summary.csv",
    )

    columns = numeric_features.columns.tolist()
    column_count = 7
    row_count = int(np.ceil(len(columns) / column_count))
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(21, row_count * 2.6),
    )
    for axis, column in zip(axes.flat, columns):
        observed_counts = []
        for outcome, label in ((0, "Retained"), (1, "Churned")):
            values = numeric_features.loc[target.eq(outcome), column].dropna()
            observed_counts.append(len(values))
            if values.empty:
                continue
            axis.hist(
                values,
                bins=30,
                density=True,
                alpha=0.42,
                color=churn_analysis.CLASS_COLORS[outcome],
                label=f"{label} (n={len(values):,})",
            )
            axis.axvline(
                values.median(),
                color=churn_analysis.CLASS_COLORS[outcome],
                linestyle=":",
                linewidth=1.1,
            )
        axis.set_title(
            f"{column}\nRetained n={observed_counts[0]:,}; "
            f"Churned n={observed_counts[1]:,}",
            fontsize=8,
        )
        axis.tick_params(labelsize=7)
        axis.grid(axis="y", alpha=0.18)
    for axis in axes.flat[len(columns) :]:
        axis.axis("off")
    figure.suptitle(
        "Numeric features by September outcome · eligible four-snapshot cohort\n"
        "Selected pre-September rows; dotted lines show outcome-group medians",
    )
    figure.legend(
        handles=[
            Patch(
                color=churn_analysis.CLASS_COLORS[0],
                alpha=0.5,
                label="Retained (green)",
            ),
            Patch(
                color=churn_analysis.CLASS_COLORS[1],
                alpha=0.5,
                label="Churned (red)",
            ),
        ],
        loc="upper right",
        ncol=2,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(OUTPUT_DIR / "numeric_feature_histograms.png", dpi=160)
    plt.close(figure)

    correlation_columns = [
        column
        for column in columns
        if numeric_features[column].nunique(dropna=True) > 1
    ]
    if not correlation_columns:
        raise ValueError("No varying numeric features are available for correlation analysis.")
    correlations = numeric_features[correlation_columns].corr()
    figure, axis = plt.subplots(figsize=(15, 12))
    image = axis.imshow(correlations.fillna(0), cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(
        range(len(correlation_columns)),
        labels=correlation_columns,
        rotation=90,
        fontsize=6,
    )
    axis.set_yticks(
        range(len(correlation_columns)),
        labels=correlation_columns,
        fontsize=6,
    )
    axis.set_title(
        "Pearson correlations · numeric features from the eligible "
        "four-snapshot cohort",
    )
    figure.colorbar(image, ax=axis, shrink=0.75)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "numeric_feature_correlations.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    counts = target.value_counts().reindex([0, 1], fill_value=0)
    axis.bar(
        [0, 1],
        counts.to_numpy(),
        color=[
            churn_analysis.CLASS_COLORS[0],
            churn_analysis.CLASS_COLORS[1],
        ],
    )
    axis.set_xticks([0, 1], labels=["Retained", "Churned"], rotation=0)
    axis.set_ylabel("Listings")
    axis.set_title("September 2026 outcome · eligible four-snapshot cohort")
    for outcome, count in counts.items():
        axis.text(
            outcome,
            count,
            f"{count:,} ({count / len(target):.1%})",
            ha="center",
            va="bottom",
        )
    axis.set_ylim(0, max(counts.to_numpy()) * 1.12)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "listing_churn_distribution.png", dpi=160)
    plt.close(figure)


def _run_kmeans(
    scaled_features: pd.DataFrame,
    baseline: pd.DataFrame,
    target: pd.Series,
) -> None:
    sns = _load_seaborn()
    cluster_sample = scaled_features.sample(
        n=min(MAX_KMEANS_LISTINGS, len(scaled_features)),
        random_state=CLUSTER_RANDOM_STATE,
    )
    initial_labels = KMeans(
        n_clusters=3,
        n_init=10,
        init="random",
        max_iter=1,
        random_state=CLUSTER_RANDOM_STATE,
    ).fit_predict(cluster_sample)
    initial_counts = (
        pd.Series(initial_labels, name="Cluster")
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="listing_count")
    )
    initial_counts.to_csv(OUTPUT_DIR / "kmeans_three_cluster_counts.csv", index=False)

    inertia = []
    max_clusters = min(10, len(cluster_sample) + 1)
    for cluster_count in range(1, max_clusters):
        kmeans = KMeans(
            n_clusters=cluster_count,
            init="random",
            random_state=CLUSTER_RANDOM_STATE,
            n_init=10,
        ).fit(cluster_sample)
        inertia.append(kmeans.inertia_ / cluster_count)
    elbow = pd.DataFrame(
        {
            "n_clusters": range(1, max_clusters),
            "average_within_cluster_squared_distance": inertia,
        },
    )
    elbow.to_csv(OUTPUT_DIR / "kmeans_elbow.csv", index=False)
    axis = elbow.plot(
        x="n_clusters",
        y="average_within_cluster_squared_distance",
        figsize=(7, 4),
        legend=False,
    )
    axis.set_xlabel("Number of clusters (k)")
    axis.set_ylabel("Average within-cluster squared distance")
    axis.set_ylim(0, 1.1 * elbow.iloc[0, 1])
    axis.set_title("K-Means Elbow Plot")
    axis.figure.tight_layout()
    axis.figure.savefig(OUTPUT_DIR / "kmeans_elbow.png", dpi=160)
    plt.close(axis.figure)

    kmeans = KMeans(
        n_clusters=KMEANS_CLUSTER_COUNT,
        init="random",
        random_state=CLUSTER_RANDOM_STATE,
        n_init=10,
    ).fit(cluster_sample)
    centroids = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=cluster_sample.columns,
    )
    centroids.to_csv(OUTPUT_DIR / "kmeans_centroids.csv", index_label="Cluster")

    centroid_map = sns.clustermap(
        centroids,
        cmap="viridis",
        annot=True,
        fmt=".2f",
        figsize=(15, 12),
    )
    centroid_map.figure.suptitle(
        "K-Means Cluster Centroids (Standardized Features)",
    )
    centroid_map.figure.savefig(
        OUTPUT_DIR / "kmeans_centroid_clustermap.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(centroid_map.figure)

    clustered = pd.DataFrame(
        {
            "listing_id": baseline.loc[cluster_sample.index, "id"].to_numpy(),
            "Cluster": kmeans.labels_,
            "churned_by_sep2026": target.loc[cluster_sample.index].to_numpy(),
        },
        index=cluster_sample.index,
    )
    cluster_outcomes = (
        clustered.groupby("Cluster")["churned_by_sep2026"]
        .agg(listing_count="size", disappeared_count="sum")
        .reset_index()
    )
    cluster_outcomes["disappearance_rate"] = (
        cluster_outcomes["disappeared_count"] / cluster_outcomes["listing_count"]
    )
    cluster_outcomes.to_csv(OUTPUT_DIR / "kmeans_churn_by_cluster.csv", index=False)
    clustered.to_csv(OUTPUT_DIR / "kmeans_listing_assignments.csv", index=False)
    print("K-Means cluster sizes:")
    print(cluster_outcomes.to_string(index=False))


def _run_similarity_and_hierarchical_analysis(
    scaled_features: pd.DataFrame,
    numeric_features: pd.DataFrame,
    baseline: pd.DataFrame,
    target: pd.Series,
) -> None:
    sns = _load_seaborn()
    similarity_sample = scaled_features.sample(
        n=min(MAX_HIERARCHICAL_LISTINGS, len(scaled_features)),
        random_state=CLUSTER_RANDOM_STATE,
    )
    distance_matrix = pairwise_distances(
        similarity_sample.to_numpy(),
        metric="manhattan",
    )
    listing_ids = baseline.loc[similarity_sample.index, "id"].astype("string")
    distance_frame = pd.DataFrame(
        distance_matrix,
        index=listing_ids.to_numpy(),
        columns=listing_ids.to_numpy(),
    )

    anchor_position = int(np.argmin(distance_matrix.sum(axis=1)))
    anchor_id = str(listing_ids.iloc[anchor_position])
    anchor_distances = distance_frame.loc[anchor_id].drop(index=anchor_id)
    similarity_rows = [
        {
            "comparison": "Most similar to sample medoid",
            "anchor_listing_id": anchor_id,
            "other_listing_id": str(listing_id),
            "manhattan_distance": float(distance),
        }
        for listing_id, distance in anchor_distances.nsmallest(3).items()
    ]
    similarity_rows.extend(
        {
            "comparison": "Least similar to sample medoid",
            "anchor_listing_id": anchor_id,
            "other_listing_id": str(listing_id),
            "manhattan_distance": float(distance),
        }
        for listing_id, distance in anchor_distances.nlargest(3).items()
    )

    closest_matrix = distance_matrix.copy()
    np.fill_diagonal(closest_matrix, np.inf)
    closest_pair = np.unravel_index(np.argmin(closest_matrix), closest_matrix.shape)
    farthest_matrix = distance_matrix.copy()
    np.fill_diagonal(farthest_matrix, 0)
    farthest_pair = np.unravel_index(np.argmax(farthest_matrix), farthest_matrix.shape)
    for comparison, pair in (
        ("Closest pair in sample", closest_pair),
        ("Farthest pair in sample", farthest_pair),
    ):
        similarity_rows.append(
            {
                "comparison": comparison,
                "anchor_listing_id": str(listing_ids.iloc[pair[0]]),
                "other_listing_id": str(listing_ids.iloc[pair[1]]),
                "manhattan_distance": float(distance_matrix[pair]),
            },
        )
    pd.DataFrame(similarity_rows).to_csv(
        OUTPUT_DIR / "listing_similarity_examples.csv",
        index=False,
    )

    hierarchy_sample = similarity_sample.sample(
        n=min(MAX_HIERARCHICAL_LISTINGS, len(similarity_sample)),
        random_state=CLUSTER_RANDOM_STATE,
    )
    hierarchy = AgglomerativeClustering(
        n_clusters=HIERARCHICAL_CLUSTER_COUNT,
        linkage="ward",
    )
    hierarchy_labels = hierarchy.fit_predict(hierarchy_sample)
    hierarchy_target = target.loc[hierarchy_sample.index].to_numpy()
    hierarchy_ids = baseline.loc[hierarchy_sample.index, "id"].to_numpy()
    hierarchy_assignments = pd.DataFrame(
        {
            "listing_id": hierarchy_ids,
            "Cluster": hierarchy_labels,
            "churned_by_sep2026": hierarchy_target,
        },
    )
    hierarchy_assignments.to_csv(
        OUTPUT_DIR / "hierarchical_listing_assignments.csv",
        index=False,
    )
    hierarchy_summary = (
        hierarchy_assignments.groupby("Cluster")["churned_by_sep2026"]
        .agg(listing_count="size", disappeared_count="sum")
        .reset_index()
    )
    hierarchy_summary["disappearance_rate"] = (
        hierarchy_summary["disappeared_count"]
        / hierarchy_summary["listing_count"]
    )
    hierarchy_summary.to_csv(
        OUTPUT_DIR / "hierarchical_churn_by_cluster.csv",
        index=False,
    )
    print("Hierarchical cluster sizes:")
    print(hierarchy_summary.to_string(index=False))

    dendrogram_sample = hierarchy_sample.sample(
        n=min(MAX_DENDROGRAM_LISTINGS, len(hierarchy_sample)),
        random_state=CLUSTER_RANDOM_STATE,
    )
    linked = linkage(dendrogram_sample, method="ward")
    figure, axis = plt.subplots(figsize=(12, 10))
    dendrogram(
        linked,
        orientation="right",
        labels=baseline.loc[dendrogram_sample.index, "id"].astype(str).tolist(),
        distance_sort="descending",
        show_leaf_counts=True,
        leaf_font_size=5,
        ax=axis,
    )
    axis.set_title("Ward Hierarchical Clustering of Listing Samples")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "listing_dendrogram.png", dpi=160)
    plt.close(figure)

    correlation_columns = [
        column
        for column in numeric_features
        if numeric_features[column].nunique(dropna=True) > 1
    ]
    if len(correlation_columns) < 2:
        raise ValueError(
            "At least two varying numeric features are required for "
            "feature-correlation clustering.",
        )
    correlations = numeric_features[correlation_columns].corr().fillna(0)
    feature_linkage = linkage(correlations.to_numpy(), method="ward")
    figure, axis = plt.subplots(figsize=(9, 12))
    dendrogram(
        feature_linkage,
        labels=correlations.columns.tolist(),
        orientation="right",
        color_threshold=2,
        leaf_font_size=7,
        ax=axis,
    )
    axis.set_title("Hierarchical Clustering of Feature Correlation Profiles")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "feature_correlation_dendrogram.png", dpi=160)
    plt.close(figure)

    profile_features = (
        numeric_features.loc[hierarchy_sample.index]
        .var()
        .nlargest(20)
        .index
    )
    cluster_feature_means = (
        scaled_features.loc[hierarchy_sample.index, profile_features]
        .assign(Cluster=hierarchy_labels)
        .groupby("Cluster")
        .mean()
    )
    cluster_feature_means.to_csv(
        OUTPUT_DIR / "hierarchical_cluster_feature_means.csv",
    )
    cluster_map = sns.clustermap(
        cluster_feature_means.T,
        cmap="viridis",
        annot=True,
        fmt=".2f",
        figsize=(13, 11),
    )
    cluster_map.figure.suptitle(
        "Average Standardized Feature Values by Hierarchical Cluster",
    )
    cluster_map.figure.savefig(
        OUTPUT_DIR / "hierarchical_cluster_feature_clustermap.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(cluster_map.figure)


def _run_knn_analysis(
    numeric_features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
) -> None:
    knn_sample = numeric_features.sample(
        n=min(MAX_KNN_LISTINGS, len(numeric_features)),
        random_state=CLUSTER_RANDOM_STATE,
    )
    sample_target = target.loc[knn_sample.index]
    sample_groups = groups.loc[knn_sample.index]
    train_indices, test_indices = churn_analysis.host_group_holdout_indices(
        sample_target,
        sample_groups,
        n_splits=5,
        random_state=CLUSTER_RANDOM_STATE,
    )
    x_train = knn_sample.iloc[train_indices]
    x_test = knn_sample.iloc[test_indices]
    y_train = sample_target.iloc[train_indices]
    y_test = sample_target.iloc[test_indices]
    imputer = SimpleImputer(strategy="median")
    x_train_imputed = imputer.fit_transform(x_train)
    x_test_imputed = imputer.transform(x_test)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_imputed)
    x_test_scaled = scaler.transform(x_test_imputed)

    rmse_by_k = []
    for k in range(1, 15):
        knn = KNeighborsRegressor(n_neighbors=k)
        knn.fit(x_train_scaled, y_train)
        predictions = knn.predict(x_test_scaled)
        rmse_by_k.append(
            {
                "k": k,
                "rmse": float(root_mean_squared_error(y_test, predictions)),
            },
        )
    rmse_results = pd.DataFrame(rmse_by_k)
    best_row = rmse_results.loc[rmse_results["rmse"].idxmin()]
    best_k = int(best_row["k"])
    best_model = KNeighborsRegressor(n_neighbors=best_k)
    best_model.fit(x_train_scaled, y_train)
    best_predictions = best_model.predict(x_test_scaled)
    dummy_rmse = float(
        root_mean_squared_error(
            y_test,
            np.full(len(y_test), y_train.mean()),
        ),
    )
    rmse_results["dummy_model_rmse"] = dummy_rmse
    rmse_results.to_csv(OUTPUT_DIR / "knn_churn_rmse.csv", index=False)

    print(
        f"KNN best k={best_k}, RMSE={best_row['rmse']:.4f}; "
        f"training-mean baseline RMSE={dummy_rmse:.4f}",
    )
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(best_predictions, y_test, alpha=0.35)
    axis.set_xlabel("Predicted disappearance probability")
    axis.set_ylabel("Actual disappearance indicator")
    axis.set_title(f"KNN Predicted vs Actual Churn (k={best_k})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "knn_predicted_vs_actual.png", dpi=160)
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cohort, cohort_report = churn_analysis.build_modeling_cohort()
    cohort = cohort.reset_index(drop=True)
    target = cohort["churn"].astype("int8")
    groups = churn_analysis.listing_host_groups(cohort)
    features = churn_analysis.prepare_features(cohort).reset_index(drop=True)
    numeric_features = features.select_dtypes(include=["number"])

    if numeric_features.empty:
        raise ValueError("No numeric listing features are available for analysis.")

    print(f"Eligible listings after cohort filtering: {len(cohort):,}")
    print(
        "Excluded reappearing listings: "
        f"{cohort_report['reappeared_listings_excluded']:,}; "
        "September-only listings: "
        f"{cohort_report['september_only_listings_excluded']:,}"
    )
    print(f"Retained in September 2026: {(target == 0).sum():,}")
    print(f"Absent in September 2026: {(target == 1).sum():,}")
    print(
        "The target is listing-ID absence from the September snapshot; "
        "it does not establish a booking or permanent removal.",
    )
    print(
        "Feature rows are selected retrospectively: churned listings use "
        "their last observed pre-September snapshot, retained listings use "
        "June 2026. This outcome-conditioned timing must not be interpreted "
        "as a prospective next-quarter evaluation."
    )

    _, x_train_scaled, x_test_scaled, feature_names, predict = (
        _fit_neural_networks(features, target, groups)
    )
    _run_shap_analysis(
        x_train_scaled,
        x_test_scaled,
        feature_names,
        predict,
    )

    _plot_feature_exploration(numeric_features, target)

    imputer = SimpleImputer(strategy="median")
    numeric_imputed = imputer.fit_transform(numeric_features)
    clustering_scaler = StandardScaler()
    scaled_features = pd.DataFrame(
        clustering_scaler.fit_transform(numeric_imputed),
        columns=numeric_features.columns,
        index=numeric_features.index,
    )
    _run_kmeans(scaled_features, cohort, target)
    _run_similarity_and_hierarchical_analysis(
        scaled_features,
        numeric_features,
        cohort,
        target,
    )
    _run_knn_analysis(numeric_features, target, groups)

    print(f"Saved neural-network and clustering analysis in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

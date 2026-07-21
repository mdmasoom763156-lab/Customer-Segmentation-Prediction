"""Week 11 customer segmentation and segment-specific churn models."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-week11")
os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
SELECTED_K = 3
CLUSTER_FEATURES = ["Tenure", "MonthlyCharges", "TotalCharges"]
MODEL_NUMERIC_FEATURES = [
    "Tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"
]
MODEL_CATEGORICAL_FEATURES = [
    "Contract", "PaymentMethod", "PaperlessBilling"
]
MODEL_FEATURES = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES


def load_data(path="customer_churn.csv"):
    """Load and validate the clean customer churn dataset."""
    frame = pd.read_csv(path)
    required = {
        "CustomerID", "Tenure", "MonthlyCharges", "TotalCharges",
        "Contract", "PaymentMethod", "PaperlessBilling",
        "SeniorCitizen", "Churn",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    numeric = [
        "Tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame["CustomerID"].duplicated().any():
        raise ValueError("CustomerID must be unique")
    if frame.isna().any().any():
        raise ValueError("Dataset contains missing values")
    return frame


def compute_elbow_table(cluster_matrix, max_k=8):
    """Calculate inertia and silhouette values for K-Means choices."""
    rows = []
    previous_inertia = None
    for k in range(1, max_k + 1):
        model = KMeans(
            n_clusters=k, n_init=20, random_state=RANDOM_STATE
        )
        labels = model.fit_predict(cluster_matrix)
        reduction = (
            np.nan
            if previous_inertia is None
            else (previous_inertia - model.inertia_) / previous_inertia
        )
        rows.append(
            {
                "K": k,
                "Inertia": float(model.inertia_),
                "Inertia_Reduction": float(reduction) if not np.isnan(reduction) else np.nan,
                "Silhouette": (
                    float(silhouette_score(cluster_matrix, labels))
                    if k > 1
                    else np.nan
                ),
            }
        )
        previous_inertia = model.inertia_
    return pd.DataFrame(rows)


def _safe_silhouette(matrix, labels):
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return np.nan
    return float(silhouette_score(matrix, labels))


def fit_clustering(df):
    """Fit K-Means, hierarchical clustering, and DBSCAN."""
    scaler = StandardScaler()
    matrix = scaler.fit_transform(df[CLUSTER_FEATURES])
    elbow = compute_elbow_table(matrix)

    kmeans = KMeans(
        n_clusters=SELECTED_K, n_init=20, random_state=RANDOM_STATE
    )
    kmeans_labels = kmeans.fit_predict(matrix)
    hierarchical_labels = AgglomerativeClustering(
        n_clusters=SELECTED_K, linkage="ward"
    ).fit_predict(matrix)

    min_samples = 5
    neighbor_distances = NearestNeighbors(
        n_neighbors=min_samples
    ).fit(matrix).kneighbors(matrix)[0][:, -1]
    eps = float(np.quantile(neighbor_distances, 0.80))
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    dbscan_labels = dbscan.fit_predict(matrix)

    raw_profiles = (
        df.assign(RawCluster=kmeans_labels)
        .groupby("RawCluster")
        .agg(
            Customers=("CustomerID", "size"),
            AverageTenure=("Tenure", "mean"),
            AverageMonthlyCharges=("MonthlyCharges", "mean"),
            AverageTotalCharges=("TotalCharges", "mean"),
            ChurnRate=("Churn", "mean"),
        )
    )
    premium_raw = int(raw_profiles["AverageMonthlyCharges"].idxmax())
    remaining = [value for value in raw_profiles.index if value != premium_raw]
    loyal_raw = int(
        raw_profiles.loc[remaining, "AverageTotalCharges"].idxmax()
    )
    budget_raw = int(next(value for value in remaining if value != loyal_raw))
    raw_to_name = {
        premium_raw: "Premium At-Risk",
        budget_raw: "Budget Steady",
        loyal_raw: "Loyal Value",
    }
    name_to_id = {
        "Premium At-Risk": 1,
        "Budget Steady": 2,
        "Loyal Value": 3,
    }
    raw_to_segment_id = {
        raw: name_to_id[name] for raw, name in raw_to_name.items()
    }
    segment_ids = np.array(
        [raw_to_segment_id[int(value)] for value in kmeans_labels]
    )
    segment_names = np.array(
        [raw_to_name[int(value)] for value in kmeans_labels]
    )

    comparisons = []
    for algorithm, labels in [
        ("K-Means", kmeans_labels),
        ("Hierarchical (Ward)", hierarchical_labels),
        ("DBSCAN", dbscan_labels),
    ]:
        non_noise = set(labels) - {-1}
        comparisons.append(
            {
                "Algorithm": algorithm,
                "Clusters": len(non_noise),
                "Noise_Points": int((labels == -1).sum()),
                "Silhouette": _safe_silhouette(matrix, labels),
                "ARI_vs_KMeans": (
                    1.0
                    if algorithm == "K-Means"
                    else float(adjusted_rand_score(kmeans_labels, labels))
                ),
            }
        )

    assignments = df.copy()
    assignments["KMeans_RawCluster"] = kmeans_labels
    assignments["Segment_ID"] = segment_ids
    assignments["Segment_Name"] = segment_names
    assignments["Hierarchical_Cluster"] = hierarchical_labels
    assignments["DBSCAN_Cluster"] = dbscan_labels

    profiles = (
        assignments.groupby(["Segment_ID", "Segment_Name"], as_index=False)
        .agg(
            Customers=("CustomerID", "size"),
            AverageTenure=("Tenure", "mean"),
            AverageMonthlyCharges=("MonthlyCharges", "mean"),
            AverageTotalCharges=("TotalCharges", "mean"),
            SeniorShare=("SeniorCitizen", "mean"),
            ChurnCustomers=("Churn", "sum"),
            ChurnRate=("Churn", "mean"),
        )
        .sort_values("Segment_ID")
        .reset_index(drop=True)
    )
    profiles["Share"] = profiles["Customers"] / len(assignments)
    dominant_contract = (
        assignments.groupby("Segment_ID")["Contract"]
        .agg(lambda values: values.mode().iloc[0])
        .rename("DominantContract")
    )
    dominant_payment = (
        assignments.groupby("Segment_ID")["PaymentMethod"]
        .agg(lambda values: values.mode().iloc[0])
        .rename("DominantPaymentMethod")
    )
    profiles = profiles.merge(dominant_contract, on="Segment_ID")
    profiles = profiles.merge(dominant_payment, on="Segment_ID")

    return {
        "scaler": scaler,
        "matrix": matrix,
        "elbow": elbow,
        "kmeans": kmeans,
        "hierarchical_labels": hierarchical_labels,
        "dbscan": dbscan,
        "dbscan_eps": eps,
        "assignments": assignments,
        "profiles": profiles,
        "comparisons": pd.DataFrame(comparisons),
        "raw_to_segment_id": raw_to_segment_id,
        "raw_to_name": raw_to_name,
    }


def build_model_pipeline():
    """Create preprocessing plus Random Forest for one segment."""
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), MODEL_NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                MODEL_CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    forest = RandomForestClassifier(
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", forest)])


def classification_metrics(actual, predicted, probability):
    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Precision": float(precision_score(actual, predicted, zero_division=0)),
        "Recall": float(recall_score(actual, predicted, zero_division=0)),
        "F1_Score": float(f1_score(actual, predicted, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(actual, probability)),
    }


def tune_threshold(y_train, oof_probability):
    """Select a decision threshold using training folds only."""
    candidates = np.arange(0.05, 0.71, 0.05)
    scores = [
        f1_score(y_train, oof_probability >= threshold, zero_division=0)
        for threshold in candidates
    ]
    best_position = int(np.argmax(scores))
    return float(candidates[best_position]), float(scores[best_position])


def train_segment_models(assignments, output_dir):
    """Grid-search and evaluate one Random Forest per K-Means segment."""
    output_dir = Path(output_dir)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    parameter_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 6, 12],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }
    result_rows = []
    prediction_tables = []
    feature_tables = []
    roc_data = {}
    confusion_data = {}
    fitted_models = {}

    for segment_id in sorted(assignments["Segment_ID"].unique()):
        segment = assignments[assignments["Segment_ID"] == segment_id].copy()
        segment_name = segment["Segment_Name"].iloc[0]
        X = segment[MODEL_FEATURES]
        y = segment["Churn"].astype(int)
        if y.nunique() != 2 or y.value_counts().min() < 4:
            raise ValueError(
                f"Segment {segment_id} lacks enough examples of both classes"
            )
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        folds = min(3, int(y_train.value_counts().min()))
        cv = StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=RANDOM_STATE
        )
        search = GridSearchCV(
            build_model_pipeline(),
            param_grid=parameter_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        oof_probability = cross_val_predict(
            search.best_estimator_,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        threshold, oof_f1 = tune_threshold(y_train.to_numpy(), oof_probability)
        test_probability = search.best_estimator_.predict_proba(X_test)[:, 1]
        test_prediction = (test_probability >= threshold).astype(int)
        metric_values = classification_metrics(
            y_test, test_prediction, test_probability
        )
        tn, fp, fn, tp = confusion_matrix(y_test, test_prediction).ravel()

        result_rows.append(
            {
                "Segment_ID": int(segment_id),
                "Segment_Name": segment_name,
                "Customers": len(segment),
                "Train_Size": len(X_train),
                "Test_Size": len(X_test),
                "Churn_Rate": float(y.mean()),
                "CV_Folds": folds,
                "Grid_Best_ROC_AUC": float(search.best_score_),
                "Threshold": threshold,
                "Training_OOF_F1": oof_f1,
                **metric_values,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Best_Params": json.dumps(search.best_params_, sort_keys=True),
            }
        )

        customer_index = segment.loc[X_test.index, "CustomerID"]
        prediction_tables.append(
            pd.DataFrame(
                {
                    "CustomerID": customer_index,
                    "Segment_ID": int(segment_id),
                    "Segment_Name": segment_name,
                    "Actual_Churn": y_test,
                    "Predicted_Churn": test_prediction,
                    "Churn_Probability": test_probability,
                    "Threshold": threshold,
                },
                index=X_test.index,
            )
        )
        feature_names = search.best_estimator_.named_steps[
            "preprocessor"
        ].get_feature_names_out()
        importances = search.best_estimator_.named_steps[
            "model"
        ].feature_importances_
        importance = pd.DataFrame(
            {
                "Segment_ID": int(segment_id),
                "Segment_Name": segment_name,
                "Feature": feature_names,
                "Importance": importances,
            }
        ).sort_values("Importance", ascending=False)
        importance["Rank"] = np.arange(1, len(importance) + 1)
        feature_tables.append(importance)

        model_package = {
            "segment_id": int(segment_id),
            "segment_name": segment_name,
            "pipeline": search.best_estimator_,
            "threshold": threshold,
            "features": MODEL_FEATURES,
            "best_params": search.best_params_,
        }
        joblib.dump(
            model_package,
            model_dir / f"segment_{int(segment_id)}_random_forest.joblib",
        )
        fitted_models[int(segment_id)] = model_package
        roc_data[int(segment_id)] = (
            y_test.to_numpy(), test_probability, segment_name
        )
        confusion_data[int(segment_id)] = (
            np.array([[tn, fp], [fn, tp]]), segment_name
        )

    results = pd.DataFrame(result_rows).sort_values("Segment_ID")
    predictions = pd.concat(prediction_tables).sort_index()
    importance = pd.concat(feature_tables, ignore_index=True)
    return {
        "results": results,
        "predictions": predictions,
        "importance": importance,
        "roc_data": roc_data,
        "confusion_data": confusion_data,
        "fitted_models": fitted_models,
    }


def estimate_business_impact(assignments, fitted_models):
    """Create an explicitly illustrative six-month retention scenario."""
    rows = []
    for segment_id, package in sorted(fitted_models.items()):
        segment = assignments[assignments["Segment_ID"] == segment_id].copy()
        probability = package["pipeline"].predict_proba(
            segment[MODEL_FEATURES]
        )[:, 1]
        segment["Risk"] = probability
        target_count = max(1, int(np.ceil(len(segment) * 0.20)))
        targeted = segment.nlargest(target_count, "Risk")
        expected_churners = float(targeted["Risk"].sum())
        expected_saves = expected_churners * 0.15
        average_monthly = float(targeted["MonthlyCharges"].mean())
        retained_revenue = expected_saves * average_monthly * 6
        program_cost = target_count * 5 + expected_saves * average_monthly * 0.20
        rows.append(
            {
                "Segment_ID": segment_id,
                "Segment_Name": package["segment_name"],
                "Customers": len(segment),
                "Targeted_Top_Risk_Customers": target_count,
                "Expected_Churners_In_Target_Group": expected_churners,
                "Assumed_Save_Rate": 0.15,
                "Expected_Customers_Saved": expected_saves,
                "Six_Month_Retained_Revenue": retained_revenue,
                "Estimated_Program_Cost": program_cost,
                "Illustrative_Net_Impact": retained_revenue - program_cost,
            }
        )
    return pd.DataFrame(rows).sort_values("Segment_ID")


def create_visuals(df, clustering, models, output_dir):
    screenshots = Path(output_dir) / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    colors = ["#8b5cf6", "#0ea5e9", "#10b981"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sns.histplot(df["Tenure"], bins=18, kde=True, color="#2563eb", ax=axes[0, 0])
    axes[0, 0].set_title("Customer Tenure")
    sns.histplot(df["MonthlyCharges"], bins=18, kde=True, color="#7c3aed", ax=axes[0, 1])
    axes[0, 1].set_title("Monthly Charges")
    sns.histplot(df["TotalCharges"], bins=18, kde=True, color="#059669", ax=axes[1, 0])
    axes[1, 0].set_title("Total Charges")
    sns.countplot(
        x=df["Churn"].map({0: "Stay", 1: "Churn"}),
        hue=df["Churn"].map({0: "Stay", 1: "Churn"}),
        legend=False,
        palette=["#22c55e", "#ef4444"],
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Churn Distribution")
    fig.suptitle("Day 1 - Customer Data Overview", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(screenshots / "01_data_overview.png", dpi=180)
    plt.close(fig)

    elbow = clustering["elbow"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(elbow["K"], elbow["Inertia"], marker="o", color="#2563eb")
    axes[0].axvline(SELECTED_K, linestyle="--", color="#ef4444", label="Selected K=3")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("Within-cluster sum of squares")
    axes[0].legend()
    silhouette = elbow.dropna(subset=["Silhouette"])
    axes[1].plot(silhouette["K"], silhouette["Silhouette"], marker="o", color="#7c3aed")
    axes[1].axvline(SELECTED_K, linestyle="--", color="#ef4444")
    axes[1].set_title("Silhouette Diagnostic")
    axes[1].set_xlabel("Number of clusters (K)")
    axes[1].set_ylabel("Silhouette score")
    fig.suptitle("Day 1 - Selecting a Practical Three-Segment Solution", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(screenshots / "02_elbow_silhouette.png", dpi=180)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    points = pca.fit_transform(clustering["matrix"])
    plot_data = pd.DataFrame(
        {
            "PC1": points[:, 0],
            "PC2": points[:, 1],
            "Segment": clustering["assignments"]["Segment_Name"].to_numpy(),
        }
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=plot_data, x="PC1", y="PC2", hue="Segment",
        palette=colors, alpha=0.78, s=55, ax=ax
    )
    ax.set_title(
        f"K-Means Customer Segments in PCA Space ({pca.explained_variance_ratio_.sum():.1%} variance shown)"
    )
    ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(screenshots / "03_pca_segments.png", dpi=180)
    plt.close(fig)

    comparison = clustering["comparisons"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(data=comparison, x="Algorithm", y="Clusters", hue="Algorithm", legend=False, palette="Set2", ax=axes[0])
    axes[0].set_title("Clusters Found")
    axes[0].tick_params(axis="x", rotation=15)
    sns.barplot(data=comparison, x="Algorithm", y="Silhouette", hue="Algorithm", legend=False, palette="Set2", ax=axes[1])
    axes[1].set_title("Silhouette Comparison")
    axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle("Day 2 - Clustering Algorithm Comparison", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(screenshots / "04_algorithm_comparison.png", dpi=180)
    plt.close(fig)

    profile = clustering["profiles"].set_index("Segment_Name")
    heat_columns = [
        "AverageTenure", "AverageMonthlyCharges", "AverageTotalCharges", "ChurnRate"
    ]
    normalized = profile[heat_columns].copy()
    normalized = (normalized - normalized.mean()) / normalized.std(ddof=0)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(normalized, annot=True, fmt=".2f", cmap="RdYlGn_r", center=0, ax=ax)
    ax.set_title("Day 3 - Segment Characteristics (standardized profile values)")
    ax.set_xlabel("Profile measure")
    ax.set_ylabel("Customer segment")
    fig.tight_layout()
    fig.savefig(screenshots / "05_segment_profiles.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, segment_id in zip(axes, sorted(models["confusion_data"])):
        matrix, name = models["confusion_data"][segment_id]
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticklabels(["Stay", "Churn"])
        ax.set_yticklabels(["Stay", "Churn"], rotation=0)
    fig.suptitle("Day 5 - Segment Model Confusion Matrices", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(screenshots / "06_segment_confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.6))
    for segment_id in sorted(models["roc_data"]):
        actual, probability, name = models["roc_data"][segment_id]
        fpr, tpr, _ = roc_curve(actual, probability)
        auc_value = roc_auc_score(actual, probability)
        ax.plot(fpr, tpr, linewidth=2.2, label=f"{name} (AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Day 5 - ROC Curves on Unseen Segment Test Sets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(screenshots / "07_segment_roc_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, segment_id in zip(axes, sorted(models["importance"]["Segment_ID"].unique())):
        subset = models["importance"][models["importance"]["Segment_ID"] == segment_id].nsmallest(8, "Rank").sort_values("Importance")
        ax.barh(subset["Feature"], subset["Importance"], color=colors[segment_id - 1])
        ax.set_title(subset["Segment_Name"].iloc[0])
        ax.set_xlabel("Importance")
    fig.suptitle("Day 6 - Random Forest Feature Importance by Segment", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(screenshots / "08_feature_importance.png", dpi=180)
    plt.close(fig)

    results = models["results"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].pie(
        clustering["profiles"]["Customers"],
        labels=clustering["profiles"]["Segment_Name"],
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
    )
    axes[0].set_title("Customer Segment Share")
    metric_long = results.melt(
        id_vars="Segment_Name",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric", value_name="Score"
    )
    sns.barplot(data=metric_long, x="Metric", y="Score", hue="Segment_Name", palette=colors, ax=axes[1])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("Unseen-Test Model Performance")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(title="Segment", fontsize=8)
    fig.suptitle("Week 11 Project Summary", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "project_summary.png", dpi=180)
    plt.close(fig)


def run_project(data_path="customer_churn.csv", output_dir="."):
    """Run clustering, profiles, tuned models, impact scenario, and exports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(data_path)
    clustering = fit_clustering(df)
    models = train_segment_models(clustering["assignments"], output_dir)
    impact = estimate_business_impact(
        clustering["assignments"], models["fitted_models"]
    )

    clustering["assignments"].to_csv(
        output_dir / "segmentation_data.csv", index=False
    )
    clustering["profiles"].to_csv(
        output_dir / "segment_profiles.csv", index=False
    )
    clustering["elbow"].to_csv(output_dir / "elbow_results.csv", index=False)
    clustering["comparisons"].to_csv(
        output_dir / "clustering_comparison.csv", index=False
    )
    models["results"].to_csv(
        output_dir / "model_evaluation_results.csv", index=False
    )
    models["predictions"].to_csv(
        output_dir / "segment_test_predictions.csv", index=False
    )
    models["importance"].to_csv(
        output_dir / "segment_feature_importance.csv", index=False
    )
    impact.to_csv(output_dir / "business_impact_estimate.csv", index=False)
    bundle = {
        "cluster_features": CLUSTER_FEATURES,
        "scaler": clustering["scaler"],
        "kmeans": clustering["kmeans"],
        "raw_to_segment_id": clustering["raw_to_segment_id"],
        "raw_to_name": clustering["raw_to_name"],
        "selected_k": SELECTED_K,
    }
    joblib.dump(bundle, output_dir / "models" / "clustering_bundle.joblib")
    create_visuals(df, clustering, models, output_dir)
    return {
        "df": df,
        "clustering": clustering,
        "models": models,
        "impact": impact,
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    artifacts = run_project(base / "customer_churn.csv", base)
    print("CUSTOMER SEGMENTS")
    print(
        artifacts["clustering"]["profiles"][[
            "Segment_ID", "Segment_Name", "Customers", "Share", "ChurnRate"
        ]].round(4).to_string(index=False)
    )
    print("\nSEGMENT MODEL PERFORMANCE")
    print(
        artifacts["models"]["results"][[
            "Segment_Name", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"
        ]].round(4).to_string(index=False)
    )

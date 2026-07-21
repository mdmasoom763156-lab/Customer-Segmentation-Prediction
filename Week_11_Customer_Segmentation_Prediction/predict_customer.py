"""Load saved clustering and segment models to score a raw customer."""

from pathlib import Path

import joblib
import pandas as pd


def predict_customer(customer, project_dir=None):
    base = Path(project_dir or Path(__file__).resolve().parent)
    row = pd.DataFrame([customer]) if isinstance(customer, dict) else customer.copy()
    cluster_bundle = joblib.load(base / "models" / "clustering_bundle.joblib")
    cluster_matrix = cluster_bundle["scaler"].transform(
        row[cluster_bundle["cluster_features"]]
    )
    raw_cluster = int(cluster_bundle["kmeans"].predict(cluster_matrix)[0])
    segment_id = int(cluster_bundle["raw_to_segment_id"][raw_cluster])
    segment_name = cluster_bundle["raw_to_name"][raw_cluster]
    model_package = joblib.load(
        base / "models" / f"segment_{segment_id}_random_forest.joblib"
    )
    probability = float(
        model_package["pipeline"].predict_proba(
            row[model_package["features"]]
        )[0, 1]
    )
    prediction = int(probability >= model_package["threshold"])
    return {
        "Segment_ID": segment_id,
        "Segment_Name": segment_name,
        "Churn_Probability": probability,
        "Decision_Threshold": float(model_package["threshold"]),
        "Predicted_Churn": prediction,
    }


if __name__ == "__main__":
    example = {
        "Tenure": 10,
        "MonthlyCharges": 150,
        "TotalCharges": 2600,
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic Check",
        "PaperlessBilling": "Yes",
        "SeniorCitizen": 0,
    }
    print(predict_customer(example))

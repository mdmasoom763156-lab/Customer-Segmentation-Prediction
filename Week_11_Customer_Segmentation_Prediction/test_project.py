"""Automated tests for the Week 11 segmentation project."""

import json
import unittest
from pathlib import Path

import joblib
import pandas as pd
from pypdf import PdfReader

from predict_customer import predict_customer
from train_models import CLUSTER_FEATURES, load_data


class Week11ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(__file__).resolve().parent
        cls.original = load_data(cls.base / "customer_churn.csv")
        cls.segmented = pd.read_csv(cls.base / "segmentation_data.csv")
        cls.results = pd.read_csv(cls.base / "model_evaluation_results.csv")
        cls.comparison = pd.read_csv(cls.base / "clustering_comparison.csv")

    def test_dataset_integrity(self):
        self.assertEqual(self.original.shape, (500, 9))
        self.assertEqual(self.original["CustomerID"].nunique(), 500)
        self.assertEqual(int(self.original.isna().sum().sum()), 0)

    def test_clustering_excludes_target(self):
        self.assertNotIn("Churn", CLUSTER_FEATURES)
        self.assertEqual(CLUSTER_FEATURES, ["Tenure", "MonthlyCharges", "TotalCharges"])

    def test_three_customer_segments(self):
        self.assertEqual(self.segmented["Segment_ID"].nunique(), 3)
        self.assertEqual(self.segmented["Segment_Name"].nunique(), 3)
        self.assertEqual(len(self.segmented), 500)

    def test_multiple_clustering_algorithms(self):
        algorithms = set(self.comparison["Algorithm"])
        self.assertTrue({"K-Means", "Hierarchical (Ward)", "DBSCAN"}.issubset(algorithms))

    def test_three_tuned_segment_models_and_metrics(self):
        self.assertEqual(len(self.results), 3)
        required = {"Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "Best_Params"}
        self.assertTrue(required.issubset(self.results.columns))
        for column in ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]:
            self.assertTrue(self.results[column].between(0, 1).all())
        for params in self.results["Best_Params"]:
            self.assertIn("model__n_estimators", json.loads(params))

    def test_saved_models_score_raw_customer(self):
        sample = self.original.iloc[0].drop(labels=["CustomerID", "Churn"]).to_dict()
        result = predict_customer(sample, self.base)
        self.assertIn(result["Segment_ID"], {1, 2, 3})
        self.assertGreaterEqual(result["Churn_Probability"], 0)
        self.assertLessEqual(result["Churn_Probability"], 1)
        package = joblib.load(
            self.base / "models" / f"segment_{result['Segment_ID']}_random_forest.joblib"
        )
        self.assertIn("threshold", package)

    def test_business_pdf_and_visual_evidence(self):
        pdf = PdfReader(str(self.base / "business_recommendations.pdf"))
        self.assertGreaterEqual(len(pdf.pages), 3)
        screenshots = list((self.base / "screenshots").glob("*.png"))
        self.assertGreaterEqual(len(screenshots), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)

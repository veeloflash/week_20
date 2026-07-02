import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.metrics import compute_metrics
from analytics.statistics import analyze_distribution
from model.features import build_tfidf_features


class PipelineTests(unittest.TestCase):
    def test_metrics_are_computed(self):
        labels = ["Math", "Coding", "English", "Math"]
        predictions = ["Math", "Coding", "Coding", "Math"]
        metrics = compute_metrics(labels, predictions)
        self.assertIn("accuracy", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)

    def test_distribution_counts_labels(self):
        labels = ["Math", "Coding", "English", "Math"]
        stats = analyze_distribution(labels)
        self.assertEqual(stats["Math"], 2)
        self.assertEqual(stats["Coding"], 1)
        self.assertEqual(stats["English"], 1)

    def test_tfidf_features_are_generated(self):
        questions = ["solve math equations", "write python code"]
        features = build_tfidf_features(questions)
        self.assertEqual(len(features), 2)
        self.assertTrue(all(isinstance(item, dict) for item in features))


if __name__ == "__main__":
    unittest.main()

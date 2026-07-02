import json
from pathlib import Path
from typing import Dict, Any

from evaluation.confusion import compute_confusion_matrix
from evaluation.metrics import compute_metrics
from analytics.statistics import analyze_distribution


def build_dashboard_payload(labels: list[str], knn_predictions: list[str], logistic_predictions: list[str], questions: list[dict]) -> Dict[str, Any]:
    return {
        "summary": {
            "question_count": len(questions),
            "label_distribution": analyze_distribution(labels),
        },
        "metrics": {
            "knn": compute_metrics(labels, knn_predictions),
            "logistic": compute_metrics(labels, logistic_predictions),
        },
        "confusion": {
            "knn": compute_confusion_matrix(labels, knn_predictions),
            "logistic": compute_confusion_matrix(labels, logistic_predictions),
        },
    }


def save_dashboard_data(payload: Dict[str, Any], output_path: str | None = None) -> None:
    path = Path(output_path or "dashboard/data.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

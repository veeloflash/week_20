import json
from pathlib import Path

from analytics.generate_dashboard_data import build_dashboard_payload, save_dashboard_data
from analytics.statistics import analyze_distribution
from evaluation.confusion import compute_confusion_matrix
from evaluation.error_analysis import compare_models
from evaluation.metrics import compute_metrics
from model.predictor import run_model_predictions
from security.data_guard import analyze_data_boundary


def load_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    questions = load_json("data/questions.json")
    labels = load_json("data/labels.json")

    predictions = run_model_predictions(questions, labels, questions)
    knn_predictions = predictions["knn"]
    logistic_predictions = predictions["logistic"]

    metrics = {
        "knn": compute_metrics(labels, knn_predictions),
        "logistic": compute_metrics(labels, logistic_predictions),
    }
    confusion = {
        "knn": compute_confusion_matrix(labels, knn_predictions),
        "logistic": compute_confusion_matrix(labels, logistic_predictions),
    }
    error_analysis = compare_models(labels, knn_predictions, logistic_predictions)
    distribution = analyze_distribution(labels)
    safety = analyze_data_boundary(questions, labels)

    payload = {
        "questions": questions,
        "labels": labels,
        "summary": {
            "question_count": len(questions),
            "label_distribution": distribution,
        },
        "metrics": metrics,
        "confusion": confusion,
        "error_analysis": error_analysis,
        "security": safety,
    }

    save_dashboard_data(payload, "dashboard/data.json")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

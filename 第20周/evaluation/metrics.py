from typing import Dict, List


def compute_metrics(labels: List[str], predictions: List[str]) -> Dict[str, float]:
    correct = sum(1 for actual, predicted in zip(labels, predictions) if actual == predicted)
    total = max(len(labels), 1)
    accuracy = correct / total
    true_positive = sum(1 for actual, predicted in zip(labels, predictions) if actual == "Math" and predicted == "Math")
    false_positive = sum(1 for actual, predicted in zip(labels, predictions) if actual != "Math" and predicted == "Math")
    false_negative = sum(1 for actual, predicted in zip(labels, predictions) if actual == "Math" and predicted != "Math")
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }

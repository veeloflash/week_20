from typing import List, Dict, Tuple


def analyze_errors(labels: List[str], predictions: List[str]) -> List[Dict[str, str]]:
    errors = []
    for index, (actual, predicted) in enumerate(zip(labels, predictions)):
        if actual != predicted:
            errors.append({"index": str(index), "actual": actual, "predicted": predicted})
    return errors


def compare_models(labels: List[str], knn_predictions: List[str], logistic_predictions: List[str]) -> Dict[str, List[Dict[str, str]]]:
    return {
        "knn": analyze_errors(labels, knn_predictions),
        "logistic": analyze_errors(labels, logistic_predictions),
    }

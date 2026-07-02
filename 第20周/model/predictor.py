from typing import Any, Dict, List

from .knn_model import predict_knn
from .logistic_model import predict_logistic


def run_model_predictions(questions: List[Any], labels: List[str], new_questions: List[Any]) -> Dict[str, List[str]]:
    return {
        "knn": predict_knn(questions, labels, new_questions),
        "logistic": predict_logistic(questions, labels, new_questions),
    }

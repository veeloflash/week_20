import math
from typing import Any, List

from .features import tokenize


def _score_text(text: Any) -> dict:
    tokens = set(tokenize(text))
    score = {"Math": 0.0, "Coding": 0.0, "English": 0.0}

    math_terms = {"equation", "algebra", "derivative", "integral", "calculate", "triangle", "formula"}
    coding_terms = {"python", "code", "debug", "function", "loop", "syntax", "algorithm"}
    english_terms = {"grammar", "sentence", "vocabulary", "article", "verb", "noun", "essay"}

    for token in tokens:
        if token in math_terms:
            score["Math"] += 2.0
        if token in coding_terms:
            score["Coding"] += 2.0
        if token in english_terms:
            score["English"] += 2.0

    return score


def predict_logistic(questions: List[Any], labels: List[str], new_questions: List[Any]) -> List[str]:
    predictions: List[str] = []
    for item in new_questions:
        text = item["text"] if isinstance(item, dict) else item
        scores = _score_text(text)
        weights = [scores[label] for label in ("Math", "Coding", "English")]
        exps = [math.exp(weight) for weight in weights]
        total = sum(exps) or 1.0
        probabilities = [value / total for value in exps]
        best_index = max(range(len(probabilities)), key=lambda index: probabilities[index])
        predicted_label = ["Math", "Coding", "English"][best_index]
        predictions.append(predicted_label)
    return predictions

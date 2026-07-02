from typing import Any, List

from .features import build_tfidf_features


def _cosine_similarity(left: dict, right: dict) -> float:
    left_terms = set(left)
    right_terms = set(right)
    shared_terms = left_terms & right_terms
    if not shared_terms:
        return 0.0

    numerator = sum(left[token] * right[token] for token in shared_terms)
    left_norm = sum(value * value for value in left.values()) ** 0.5
    right_norm = sum(value * value for value in right.values()) ** 0.5
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def predict_knn(questions: List[Any], labels: List[str], new_questions: List[Any], k: int = 3) -> List[str]:
    training_features = build_tfidf_features(questions)
    new_features = build_tfidf_features(new_questions)
    predictions: List[str] = []

    for feature in new_features:
        scored_labels: List[tuple[float, str]] = []
        for index, training_feature in enumerate(training_features):
            similarity = _cosine_similarity(feature, training_feature)
            scored_labels.append((similarity, labels[index]))

        scored_labels.sort(key=lambda item: item[0], reverse=True)
        nearest_labels = [label for _, label in scored_labels[:k]]
        counts = {}
        for label in nearest_labels:
            counts[label] = counts.get(label, 0) + 1

        best_label = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
        predictions.append(best_label)

    return predictions

import math
import re
from collections import Counter
from typing import Any, Dict, List


def tokenize(text: Any) -> List[str]:
    return re.findall(r"[A-Za-z]+", str(text).lower())


def build_tfidf_features(questions: List[Any]) -> List[Dict[str, float]]:
    documents = [tokenize(item["text"] if isinstance(item, dict) else item) for item in questions]
    vocabulary = sorted({token for doc in documents for token in doc})
    document_frequency = Counter(token for doc in documents for token in set(doc))
    total_documents = len(documents)

    idf = {
        token: math.log((1 + total_documents) / (1 + document_frequency[token])) + 1.0
        for token in vocabulary
    }

    features: List[Dict[str, float]] = []
    for document in documents:
        counts = Counter(document)
        total_terms = len(document) or 1
        vector = {}
        for token in vocabulary:
            tf = counts[token] / total_terms
            vector[token] = round(tf * idf[token], 4)
        features.append(vector)

    return features

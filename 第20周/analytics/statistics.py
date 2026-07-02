from collections import Counter
from typing import Dict, List


def analyze_distribution(labels: List[str]) -> Dict[str, int]:
    return dict(Counter(labels))

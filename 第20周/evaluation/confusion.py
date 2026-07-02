from typing import Dict, List


def compute_confusion_matrix(labels: List[str], predictions: List[str]) -> Dict[str, int]:
    tp = tn = fp = fn = 0
    for actual, predicted in zip(labels, predictions):
        if actual == predicted:
            if actual == "Math":
                tp += 1
            else:
                tn += 1
        else:
            if predicted == "Math":
                fp += 1
            else:
                fn += 1
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}

"""Resampling test records changes the population a metric describes."""

from collections import Counter

ORIGINAL_IDS = tuple(range(100))
ORIGINAL_REPORT = "original_population_report"
BALANCED_REPORT = "balanced_class_report"


def report(approach: str, purpose: str = ORIGINAL_REPORT) -> dict:
    y = [0] * 90 + [1] * 10
    predictions = [0] * 72 + [1] * 18 + [0] * 4 + [1] * 6
    if approach == "bad":
        scored_ids = list(ORIGINAL_IDS[:90]) + list(ORIGINAL_IDS[90:]) * 9
    elif approach == "fixed":
        scored_ids = list(ORIGINAL_IDS)
    else:
        raise ValueError("Choose 'bad' or 'fixed'.")
    counts = Counter((y[row], predictions[row]) for row in scored_ids)
    tn, fp, fn, tp = (counts[pattern] for pattern in ((0, 0), (0, 1), (1, 0), (1, 1)))
    return {
        "approach": approach,
        "purpose": purpose,
        "scored_ids": scored_ids,
        "positive_record_weight": 9 if purpose == BALANCED_REPORT else 1,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": (tp + tn) / len(scored_ids),
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
    }


def require_report_population(result: dict) -> None:
    expected = Counter(ORIGINAL_IDS)
    if result["purpose"] == BALANCED_REPORT and result["positive_record_weight"] == 9:
        expected.update({row: 8 for row in ORIGINAL_IDS[90:]})
    elif result["purpose"] != ORIGINAL_REPORT or result["positive_record_weight"] != 1:
        raise ValueError("Report purpose and weights must be declared together.")
    if Counter(result["scored_ids"]) != expected:
        raise ValueError("The report must score every original ID exactly once at unit weight.")


def run() -> dict:
    return {
        "case": "resampled-test-population",
        "question": "Did an original-population report score every test ID exactly once?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": "Use all of the original IDs once for an unweighted population report.",
        "interpretation": "Repeating positives lowers accuracy and raises precision.",
        "limitation": "A labelled class-balanced report can answer a different question.",
    }


def verify(approach: str) -> None:
    require_report_population(report(approach))

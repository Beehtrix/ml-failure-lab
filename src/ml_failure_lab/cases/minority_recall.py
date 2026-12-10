"""A high accuracy score can coexist with zero detection of the target class."""

import math

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import train_test_split


def experiment() -> tuple[np.ndarray, np.ndarray]:
    """Return the test labels and the majority-class predictions scored against them."""
    features = np.zeros((1000, 1))
    targets = np.array([0] * 990 + [1] * 10)
    train_x, test_x, train_y, test_y = train_test_split(
        features, targets, test_size=0.5, random_state=42, stratify=targets
    )
    model = DummyClassifier(strategy="most_frequent").fit(train_x, train_y)
    return test_y, model.predict(test_x)


def report(approach: str) -> dict:
    test_y, predictions = experiment()
    result = {"approach": approach, "accuracy": float(accuracy_score(test_y, predictions))}
    if approach == "fixed":
        result.update(
            minority_recall=float(recall_score(test_y, predictions, pos_label=1)),
            balanced_accuracy=float(balanced_accuracy_score(test_y, predictions)),
            actual_minority_records=int(np.sum(test_y == 1)),
            detected_minority_records=int(np.sum((test_y == 1) & (predictions == 1))),
        )
    return result


def require_minority_detection_report(
    result: dict, *, test_labels: np.ndarray, predictions: np.ndarray
) -> None:
    """Reject a report whose recall or support does not match the real test labels."""
    if "minority_recall" not in result or "actual_minority_records" not in result:
        raise ValueError("This task requires reporting recall and support for the minority class.")

    recall = result["minority_recall"]
    support = result["actual_minority_records"]
    detected = result.get("detected_minority_records")
    if recall is None or support is None:
        raise ValueError("Minority recall and support must be numbers, not None.")

    actual_minority_records = int(np.sum(np.asarray(test_labels) == 1))
    detected_minority_records = int(
        np.sum((np.asarray(test_labels) == 1) & (np.asarray(predictions) == 1))
    )
    expected_recall = (
        detected_minority_records / actual_minority_records if actual_minority_records else 0.0
    )

    if int(support) != actual_minority_records:
        raise ValueError(
            f"Reported support {int(support)} does not match the "
            f"{actual_minority_records} minority records in the test labels."
        )

    if detected is not None and int(detected) != detected_minority_records:
        raise ValueError(
            f"Reported detections {int(detected)} do not match the "
            f"{detected_minority_records} minority records the predictions detected."
        )

    if not math.isclose(float(recall), expected_recall, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"Reported recall {float(recall)} does not match "
            f"{detected_minority_records}/{actual_minority_records} = {expected_recall}."
        )


def run() -> dict:
    return {
        "case": "minority-recall",
        "question": "Does this accuracy report tell us whether the rare target class is detected?",
        "measurements": [report("bad"), report("fixed")],
        "requirement": (
            "For this detection task, report minority recall and the number of examples."
        ),
        "interpretation": (
            "Both reports describe the same majority-class model. It gets 99% accuracy "
            "and detects none of the five minority examples. The correction improves "
            "the report; it does not improve the classifier."
        ),
        "limitation": (
            "Metric choice depends on the task and error costs. This example does not "
            "claim that accuracy is always unsuitable for imbalanced data."
        ),
    }


def verify(approach: str) -> None:
    test_labels, predictions = experiment()
    require_minority_detection_report(
        report(approach), test_labels=test_labels, predictions=predictions
    )

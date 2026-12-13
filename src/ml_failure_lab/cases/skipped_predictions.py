"""Reporting accuracy over the answered records hides the ones the model skipped."""

import numpy as np


def fixture() -> tuple[np.ndarray, np.ndarray]:
    """Ten records, four answered, all four correct."""
    truth = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 0])
    answered = np.array([True, False, True, False, False, True, False, False, True, False])
    prediction = truth.copy()
    return truth, prediction, answered


def accuracy_over_answered(truth: np.ndarray, prediction: np.ndarray, answered: np.ndarray) -> float:
    """Accuracy over the records the model chose to answer."""
    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    answered = np.asarray(answered, dtype=bool)

    return float(np.mean(truth[answered] == prediction[answered]))


def accuracy_over_all(truth: np.ndarray, prediction: np.ndarray, answered: np.ndarray) -> tuple[float, float]:
    """Accuracy over every record, plus the share of records that were answered."""
    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    answered = np.asarray(answered, dtype=bool)

    if truth.shape != prediction.shape or truth.shape != answered.shape:
        raise ValueError("truth, prediction and answered must describe the same records.")
    if not answered.any():
        return 0.0, 0.0

    correct = np.where(answered, truth == prediction, False)

    return float(np.mean(correct)), float(np.mean(answered))


def check_skipped_records(truth: np.ndarray, prediction: np.ndarray, answered: np.ndarray) -> None:
    """Raise when the answered-only number is not backed by coverage."""
    answered_only = accuracy_over_answered(truth, prediction, answered)
    over_all, coverage = accuracy_over_all(truth, prediction, answered)

    if np.isclose(answered_only, over_all) and np.isclose(coverage, 1.0):
        return

    raise ValueError(
        "Incorrect approach reports accuracy over answered records only: "
        f"{answered_only:.2f} over {coverage:.0%} coverage, not {over_all:.2f} over every record."
    )


def run() -> dict:
    truth, prediction, answered = fixture()

    reported = accuracy_over_answered(truth, prediction, answered)
    full_accuracy, coverage = accuracy_over_all(truth, prediction, answered)

    return {
        "case": "skipped-predictions",
        "question": "Does the reported accuracy count the records the model skipped?",
        "measurements": [
            {"approach": "bad", "accuracy": reported},
            {"approach": "fixed", "accuracy": full_accuracy, "coverage": coverage},
        ],
        "requirement": (
            "Reported accuracy must divide by every record, and the report must state the share answered."
        ),
        "interpretation": (
            "The model answered 4 of 10 records and was right on all 4. Accuracy over the answered records "
            "is 1.00, which reads as a perfect model; over all 10 records it is 0.40 with 40% coverage. "
            "Matching predictions to the original record IDs is what keeps the skipped six in the denominator."
        ),
        "limitation": (
            "This shows the effect of one skip pattern on a small synthetic fixture. It does not say when a "
            "model is allowed to abstain, and it does not cover partial answers or probed records."
        ),
    }


def verify(approach: str) -> None:
    truth, prediction, answered = fixture()

    if approach == "bad":
        check_skipped_records(truth, prediction, answered)
        raise ValueError("The fixture no longer shows a coverage effect.")

    elif approach == "fixed":
        accuracy, coverage = accuracy_over_all(truth, prediction, answered)

        if not np.isclose(accuracy, 0.4) or not np.isclose(coverage, 0.4):
            raise ValueError(f"Expected accuracy 0.40 at 40% coverage, got {accuracy:.2f} at {coverage:.0%}.")

        nothing_answered = np.zeros_like(answered, dtype=bool)
        empty_accuracy, empty_coverage = accuracy_over_all(truth, prediction, nothing_answered)

        if empty_accuracy != 0.0 or empty_coverage != 0.0:
            raise ValueError("A model that answers nothing must report 0 accuracy and 0 coverage.")

        return

    else:
        raise ValueError("Choose 'bad' or 'fixed'.")

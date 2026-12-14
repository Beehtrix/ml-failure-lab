"""Choosing a threshold on the final test labels turns the test into training data."""

import numpy as np

VALIDATION_IDS = ("v1", "v2", "v3", "v4")
TEST_IDS = ("t1", "t2", "t3", "t4")
THRESHOLDS = (0.3, 0.5, 0.7)


def fixture() -> dict:
    """Fixed probabilities and labels for a validation set and a final test set."""
    return {
        "validation_ids": VALIDATION_IDS,
        "validation_scores": np.array([0.2, 0.4, 0.6, 0.8]),
        "validation_labels": np.array([0, 0, 1, 1]),
        "test_ids": TEST_IDS,
        "test_scores": np.array([0.2, 0.5, 0.7, 0.8]),
        "test_labels": np.array([0, 0, 1, 1]),
    }


def accuracy_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    predicted = (np.asarray(scores) >= threshold).astype(int)

    return float(np.mean(predicted == np.asarray(labels)))


def tune_on(ids, scores, labels) -> tuple[float, float, tuple]:
    """Pick the threshold that scores best on the labels it is given.

    The metric is accuracy: a score at or above the threshold is predicted 1, so
    the comparison is `>=`. A tie keeps the first threshold in THRESHOLDS order.
    Returns the threshold, its accuracy, and the IDs it was given, so the caller
    can check the records that took part instead of trusting its own arguments.
    """
    ids = tuple(ids)
    best_threshold = THRESHOLDS[0]
    best_accuracy = -1.0
    for threshold in THRESHOLDS:
        accuracy = accuracy_at(scores, labels, threshold)
        if accuracy > best_accuracy:
            best_threshold, best_accuracy = threshold, accuracy

    return best_threshold, best_accuracy, ids


def select_on_validation(validation_ids, validation_scores, validation_labels, test_ids) -> float:
    """Tune on validation only, and refuse a selection input that holds a test record."""
    threshold, _, seen = tune_on(validation_ids, validation_scores, validation_labels)

    # The check runs on the IDs tuning actually saw, not on a second copy of the
    # caller's arguments.
    overlap = set(seen) & set(test_ids)
    if overlap:
        raise ValueError(f"final-test records reached threshold selection: {sorted(overlap)}")

    return threshold


def _select(data: dict) -> float:
    """Tune on the validation ids of this fixture, refusing any test id."""
    return select_on_validation(
        data["validation_ids"],
        data["validation_scores"],
        data["validation_labels"],
        data["test_ids"],
    )


def check_threshold_source(data: dict) -> None:
    """Raise when the chosen threshold was fitted on the final test labels."""
    test_threshold, test_accuracy, _ = tune_on(
        data["test_ids"], data["test_scores"], data["test_labels"]
    )
    validation_threshold = _select(data)
    test_after_freeze = accuracy_at(data["test_scores"], data["test_labels"], validation_threshold)

    same_threshold = np.isclose(test_threshold, validation_threshold)
    if same_threshold and np.isclose(test_accuracy, test_after_freeze):
        return

    raise ValueError(
        "Incorrect approach tunes the threshold on the final test labels: "
        f"threshold {test_threshold} scores {test_accuracy:.2f} on the test it was fitted on, "
        f"while the validation threshold {validation_threshold} scores "
        f"{test_after_freeze:.2f} there."
    )


def run() -> dict:
    data = fixture()

    test_threshold, test_accuracy, _ = tune_on(
        data["test_ids"], data["test_scores"], data["test_labels"]
    )
    validation_threshold = _select(data)
    frozen_accuracy = accuracy_at(data["test_scores"], data["test_labels"], validation_threshold)

    return {
        "case": "test-tuned-threshold",
        "question": "Was the decision threshold chosen without the final test labels?",
        "measurements": [
            {"approach": "bad", "threshold": test_threshold, "test_accuracy": test_accuracy},
            {
                "approach": "fixed",
                "threshold": validation_threshold,
                "test_accuracy": frozen_accuracy,
            },
        ],
        "requirement": (
            "Threshold selection must see only validation records, and no final-test "
            "record may reach it."
        ),
        "interpretation": (
            "Tuning on the test rows finds threshold 0.7, which scores 1.00 there because "
            "it was chosen on those same four rows. Tuning on validation picks 0.5, and "
            "frozen at that value it scores 0.75 on the test. The 1.00 was never a test "
            "score: the test answered the question the tuning asked."
        ),
        "limitation": (
            "This shows the effect of one threshold sweep on a small synthetic fixture. "
            "It does not cover a grid chosen after seeing test results, several thresholds "
            "compared across teams, or a metric other than accuracy, such as recall at a "
            "fixed precision."
        ),
    }


def verify(approach: str) -> None:
    data = fixture()

    if approach == "bad":
        check_threshold_source(data)
        raise ValueError("The fixture no longer shows a threshold effect.")

    elif approach == "fixed":
        validation_threshold = _select(data)
        if not np.isclose(validation_threshold, 0.5):
            raise ValueError(f"Expected validation to pick 0.5, got {validation_threshold}.")

        frozen_accuracy = accuracy_at(
            data["test_scores"], data["test_labels"], validation_threshold
        )
        if not np.isclose(frozen_accuracy, 0.75):
            raise ValueError(f"Expected 0.75 on the frozen test, got {frozen_accuracy:.2f}.")

        try:
            select_on_validation(
                data["test_ids"], data["test_scores"], data["test_labels"], data["test_ids"]
            )
        except ValueError:
            return

        raise ValueError("A final-test record passed threshold selection without an error.")

    else:
        raise ValueError("Choose 'bad' or 'fixed'.")

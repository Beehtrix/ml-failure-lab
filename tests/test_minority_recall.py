import pytest

from ml_failure_lab.cases import minority_recall


def evidence() -> tuple:
    return minority_recall.experiment()


def valid_report() -> dict:
    return minority_recall.report("fixed")


def test_minority_report_exposes_zero_detected_examples_without_changing_accuracy():
    bad = minority_recall.report("bad")
    fixed = minority_recall.report("fixed")

    assert bad["accuracy"] == fixed["accuracy"] == 0.99
    assert fixed["minority_recall"] == 0.0
    assert fixed["balanced_accuracy"] == 0.5
    assert fixed["actual_minority_records"] == 5
    assert fixed["detected_minority_records"] == 0


def test_minority_detection_report_rejects_an_accuracy_only_result():
    test_labels, predictions = evidence()

    with pytest.raises(ValueError, match="recall and support"):
        minority_recall.require_minority_detection_report(
            {"approach": "bad", "accuracy": 0.99},
            test_labels=test_labels,
            predictions=predictions,
        )


def test_minority_detection_report_rejects_none_values():
    test_labels, predictions = evidence()
    result = valid_report() | {"minority_recall": None, "actual_minority_records": None}

    with pytest.raises(ValueError, match="must be numbers"):
        minority_recall.require_minority_detection_report(
            result, test_labels=test_labels, predictions=predictions
        )


def test_minority_detection_report_rejects_recall_that_disagrees_with_the_counts():
    test_labels, predictions = evidence()
    result = valid_report() | {"minority_recall": 0.4}

    with pytest.raises(ValueError, match="Reported recall 0.4 does not match"):
        minority_recall.require_minority_detection_report(
            result, test_labels=test_labels, predictions=predictions
        )


def test_minority_detection_report_rejects_support_that_disagrees_with_the_labels():
    test_labels, predictions = evidence()
    result = valid_report() | {"actual_minority_records": 7}

    with pytest.raises(ValueError, match="Reported support 7 does not match"):
        minority_recall.require_minority_detection_report(
            result, test_labels=test_labels, predictions=predictions
        )


def test_minority_detection_report_rejects_detections_that_disagree_with_the_predictions():
    test_labels, predictions = evidence()
    result = valid_report() | {"detected_minority_records": 3, "minority_recall": 0.6}

    with pytest.raises(ValueError, match="Reported detections 3 do not match"):
        minority_recall.require_minority_detection_report(
            result, test_labels=test_labels, predictions=predictions
        )


def test_minority_detection_report_accepts_the_fixed_report_and_the_bad_report_fails_verify():
    test_labels, predictions = evidence()

    minority_recall.require_minority_detection_report(
        valid_report(), test_labels=test_labels, predictions=predictions
    )

    with pytest.raises(ValueError, match="recall and support"):
        minority_recall.verify("bad")

    minority_recall.verify("fixed")

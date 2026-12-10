import pytest

from ml_failure_lab.cases import minority_recall


def test_minority_report_exposes_zero_detected_examples_without_changing_accuracy():
    bad = minority_recall.report("bad")
    fixed = minority_recall.report("fixed")

    assert bad["accuracy"] == fixed["accuracy"] == 0.99
    assert fixed["minority_recall"] == 0.0
    assert fixed["balanced_accuracy"] == 0.5
    assert fixed["actual_minority_records"] == 5
    assert fixed["detected_minority_records"] == 0


def test_minority_detection_report_rejects_an_accuracy_only_result():
    with pytest.raises(ValueError, match="recall and support"):
        minority_recall.require_minority_detection_report({"approach": "bad", "accuracy": 0.99})

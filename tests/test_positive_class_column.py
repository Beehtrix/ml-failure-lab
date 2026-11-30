"""Tests for the positive-class-column case."""

import numpy as np
import pytest

from ml_failure_lab.cases import positive_class_column as case


def test_bad_approach_selects_wrong_column_and_is_rejected():
    result = case.report("bad", positive_class=2)
    assert result["declared_positive_class"] == 2
    assert result["model_classes"] == [2, 7]
    assert result["applied_column_index"] == 1
    assert result["applied_class"] == 7
    assert not result["class_matched"]
    # High feature value should have low probability for class 2
    assert result["probabilities"][0] < 0.2
    assert result["expected_probabilities"][0] > 0.8

    with pytest.raises(ValueError, match="declared positive class 2 is at column 0"):
        case.verify("bad")


def test_fixed_approach_selects_declared_column_and_meets_requirement():
    result = case.report("fixed", positive_class=2)
    assert result["declared_positive_class"] == 2
    assert result["model_classes"] == [2, 7]
    assert result["applied_column_index"] == 0
    assert result["applied_class"] == 2
    assert result["class_matched"]
    assert result["probabilities"] == pytest.approx(result["expected_probabilities"])

    case.verify("fixed")


def test_fixed_approach_works_when_positive_class_is_at_index_one():
    result = case.report("fixed", positive_class=7)
    assert result["declared_positive_class"] == 7
    assert result["applied_column_index"] == 1
    assert result["applied_class"] == 7
    assert result["class_matched"]
    assert result["probabilities"] == pytest.approx(result["expected_probabilities"])
    case.require_declared_class_probabilities(result)


def test_missing_positive_class_raises_error():
    with pytest.raises(ValueError, match="not found in model classes"):
        case.report("fixed", positive_class=99)

    invalid_result = {
        "declared_positive_class": 99,
        "model_classes": [2, 7],
        "applied_column_index": 0,
        "applied_class": 2,
        "probabilities": [0.5],
        "expected_probabilities": [0.5],
    }
    with pytest.raises(ValueError, match="not in model classes"):
        case.require_declared_class_probabilities(invalid_result)


def test_invalid_input_dimensions_are_rejected():
    with pytest.raises(ValueError, match="two-dimensional array with one column"):
        case.report("fixed", test_data=[])
    with pytest.raises(ValueError, match="two-dimensional array with one column"):
        case.report("fixed", test_data=np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_mismatched_probabilities_raise_in_require():
    invalid_result = {
        "declared_positive_class": 2,
        "model_classes": [2, 7],
        "applied_column_index": 0,
        "applied_class": 2,
        "probabilities": [0.1, 0.2],
        "expected_probabilities": [0.9, 0.8],
    }
    with pytest.raises(ValueError, match="do not match expected probabilities"):
        case.require_declared_class_probabilities(invalid_result)

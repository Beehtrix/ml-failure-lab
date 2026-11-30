import pytest

from ml_failure_lab.cases import validation_target_encoding as case


def test_validation_labels_change_only_the_leaking_fit():
    assert case.report("bad")["validation_values"] == [0.5, 0.5, 1.0]
    expected = [0.0, 0.0, 0.25]
    assert case.report("fixed")["validation_values"] == expected
    assert case.report("fixed", (0, 0, 0))["validation_values"] == expected
    assert case.report("bad", (0, 0, 0))["validation_values"] != [0.5, 0.5, 1.0]


def test_verifies_known_means_fallback_and_fit_ids():
    fixed = case.report("fixed")
    assert fixed["means"] == {"a": 0.0, "b": 0.5}
    assert fixed["fallback"] == 0.25
    assert set(fixed["fit_ids"]).isdisjoint(fixed["validation_ids"])
    with pytest.raises(ValueError, match="validation labels"):
        case.verify("bad")
    case.verify("fixed")

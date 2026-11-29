import pytest

from ml_failure_lab.cases import resampled_test_population as case


def test_resampling_reuses_predictions_but_changes_the_population():
    bad, fixed = case.run()["measurements"]
    assert fixed["confusion"] == {"tn": 72, "fp": 18, "fn": 4, "tp": 6}
    assert bad["confusion"] == {"tn": 72, "fp": 18, "fn": 36, "tp": 54}
    assert fixed["accuracy"] == pytest.approx(0.78)
    assert bad["accuracy"] == pytest.approx(0.70)
    assert fixed["precision"] == pytest.approx(0.25)
    assert bad["precision"] == pytest.approx(0.75)
    assert fixed["recall"] == bad["recall"] == pytest.approx(0.6)


def test_declared_report_requires_original_ids_once_each():
    with pytest.raises(ValueError, match="exactly once"):
        case.verify("bad")
    case.verify("fixed")
    weighted = case.report("bad", "balanced_class_report")
    case.require_report_population(weighted)

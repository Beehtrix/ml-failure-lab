import pytest

from ml_failure_lab.cases import fold_local_scaling as case


def test_reports_each_fold_fit_mean_and_validation_values():
    bad, fixed = case.run()["measurements"]
    assert [row["fitted_mean"] for row in bad["folds"]] == [52.0] * 3
    assert [row["fitted_mean"] for row in fixed["folds"]] == [77.5, 52.0, 26.5]
    for bad_fold, fixed_fold in zip(bad["folds"], fixed["folds"], strict=True):
        assert bad_fold["validation_ids"] == fixed_fold["validation_ids"]
        assert set(bad_fold["fit_ids"]) & set(bad_fold["validation_ids"])
        assert set(fixed_fold["fit_ids"]).isdisjoint(fixed_fold["validation_ids"])
        assert len(fixed_fold["validation_transformed"]) == 2
    first = fixed["folds"][0]
    assert first["validation_transformed"] == pytest.approx(
        [(0 - 77.5) / (1802.75**0.5), (2 - 77.5) / (1802.75**0.5)]
    )


def test_verifies_the_actual_fit_input_ids():
    with pytest.raises(ValueError, match="validation IDs"):
        case.verify("bad")
    case.verify("fixed")

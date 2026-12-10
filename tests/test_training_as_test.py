import pytest

from ml_failure_lab.cases import training_as_test as case


@pytest.mark.parametrize("seed", [11, 23, 39])
def test_fit_and_holdout_ids_describe_the_actual_evaluation(seed):
    bad = case.report("bad", seed)
    fixed = case.report("fixed", seed)
    assert bad["fit_ids"] == bad["evaluation_ids"]
    assert bad["claimed_holdout_accuracy"] == 1.0
    assert fixed["fit_ids"] == bad["fit_ids"]
    assert set(fixed["fit_ids"]).isdisjoint(fixed["evaluation_ids"])
    assert len(fixed["evaluation_ids"]) == 16
    assert 0 <= fixed["held_out_accuracy"] <= 1
    assert fixed["training_accuracy"] == 1.0


def test_explicit_training_accuracy_is_valid_but_cannot_be_called_holdout():
    bad = case.report("bad")
    case.require_disjoint_ids(bad["fit_ids"], bad["evaluation_ids"], "training")
    with pytest.raises(ValueError, match="overlap"):
        case.verify("bad")
    case.verify("fixed")


@pytest.mark.parametrize("role", ["hold-out", "Holdout", "test", ""])
def test_unknown_role_is_rejected_instead_of_trusted(role):
    bad = case.report("bad")
    with pytest.raises(ValueError, match="Unknown role"):
        case.require_disjoint_ids(bad["fit_ids"], bad["evaluation_ids"], role)

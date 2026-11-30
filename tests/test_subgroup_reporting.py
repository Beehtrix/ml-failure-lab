import pytest

from ml_failure_lab.cases import subgroup_reporting as case


def test_aggregate_accuracy_conceals_a_declared_group():
    bad, fixed = case.run()["measurements"]
    assert bad["accuracy"] == fixed["accuracy"] == pytest.approx(20 / 24)
    assert bad["groups"] == {}
    assert fixed["groups"] == {
        "A": {"support": 20, "accuracy": 1.0},
        "B": {"support": 4, "accuracy": 0.0},
    }
    assert sum(group["support"] for group in fixed["groups"].values()) == 24


def test_missing_group_has_no_score():
    report = case.report("fixed", ("A", "B", "C"))
    assert report["groups"]["C"] == {"support": 0, "accuracy": None}
    with pytest.raises(ValueError, match="C"):
        case.require_group_reporting(report, ("A", "B", "C"))


def test_verifies_group_coverage():
    with pytest.raises(ValueError, match="Missing group"):
        case.verify("bad")
    case.verify("fixed")

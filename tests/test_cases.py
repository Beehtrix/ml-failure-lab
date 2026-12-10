import pytest

from ml_failure_lab.registry import CASES


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_bad_approach_violates_declared_requirement(case):
    with pytest.raises(ValueError):
        case.verify("bad")


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_fixed_approach_meets_declared_requirement(case):
    case.verify("fixed")

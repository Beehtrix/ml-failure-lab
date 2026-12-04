import pytest

from ml_failure_lab.cases.mse_broadcasting import fixture, mse, verify


def test_bad_approach_is_rejected():
    with pytest.raises(ValueError):
        verify("bad")


def test_fixed_approach_is_accepted():
    verify("fixed")


def test_mse_calculation():
    assert mse([1, 2, 3], [0, 1, 2]) == 1.0


def test_mismatched_shapes_raise_error():
    target, prediction = fixture()

    with pytest.raises(ValueError):
        mse(target, prediction)


def test_invalid_approach():
    with pytest.raises(ValueError):
        verify("unknown")

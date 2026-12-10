import pytest

from ml_failure_lab.cases.mse_broadcasting import (
    broadcast_mse,
    check_broadcast_mismatch,
    fixture,
    mse,
    run,
    verify,
)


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


def test_bad_verification_compares_the_two_numbers():
    with pytest.raises(ValueError, match=r"2\.3333") as raised:
        verify("bad")

    message = str(raised.value)
    assert "differs from element-wise MSE 1.0000" in message


def test_run_reports_the_broadcast_and_elementwise_values():
    measurements = {item["approach"]: item["mse"] for item in run()["measurements"]}

    assert measurements["bad"] == pytest.approx(2.3333, abs=1e-4)
    assert measurements["fixed"] == pytest.approx(1.0)


def test_broadcast_and_elementwise_values_differ_for_the_fixture():
    target, prediction = fixture()

    assert broadcast_mse(target, prediction) == pytest.approx(7 / 3)
    assert mse(target, prediction.reshape(-1)) == pytest.approx(1.0)


def test_same_shape_inputs_do_not_raise():
    assert check_broadcast_mismatch([1, 2, 3], [0, 1, 2]) is None

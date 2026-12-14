import numpy as np
import pytest

from ml_failure_lab.cases import restored_units


def test_fixture_is_the_affine_one_from_the_issue():
    target_metres, predicted_scaled = restored_units.fixture()

    assert np.array_equal(target_metres, [100.0, 200.0, 300.0])
    assert np.allclose(predicted_scaled, [-0.9, 0.1, 1.1])
    assert np.allclose(restored_units.scale(target_metres), [-1.0, 0.0, 1.0])


def test_bad_report_compares_a_scaled_prediction_with_metres():
    target_metres, predicted_scaled = restored_units.fixture()

    assert restored_units.mse_from_transformed(target_metres, predicted_scaled) == pytest.approx(
        46494.01
    )


def test_restoring_the_transform_gives_exact_metre_values():
    _, predicted_scaled = restored_units.fixture()

    assert np.allclose(restored_units.restore(predicted_scaled), [110.0, 210.0, 310.0])


def test_fixed_report_is_in_square_metres_and_metres():
    target_metres, predicted_scaled = restored_units.fixture()

    mse_m2, rmse_m = restored_units.mse_and_rmse_in_units(target_metres, predicted_scaled)

    assert mse_m2 == pytest.approx(100.0)
    assert rmse_m == pytest.approx(10.0)


def test_scaled_unit_mse_is_a_separate_labelled_number():
    target_metres, predicted_scaled = restored_units.fixture()

    assert restored_units.mse_in_scaled_units(target_metres, predicted_scaled) == pytest.approx(
        0.01
    )


def test_check_units_rejects_the_bad_report_and_accepts_the_fixed_one():
    target_metres, predicted_scaled = restored_units.fixture()

    with pytest.raises(ValueError):
        restored_units.check_units(target_metres, predicted_scaled)

    mse_m2, _ = restored_units.mse_and_rmse_in_units(target_metres, predicted_scaled)
    assert not np.isclose(
        restored_units.mse_from_transformed(target_metres, predicted_scaled), mse_m2
    )


def test_verify_rejects_the_bad_approach_and_accepts_the_fixed_one():
    with pytest.raises(ValueError):
        restored_units.verify("bad")

    restored_units.verify("fixed")

    with pytest.raises(ValueError):
        restored_units.verify("other")

import pytest

from ml_failure_lab.cases import post_outcome_feature as case


def test_late_feature_changes_actual_input_vector_and_predictions():
    bad, fixed = case.run()["measurements"]
    assert bad["predictions"] == [0, 1, 0, 1]
    assert fixed["predictions"] == [0, 0, 0, 0]
    first = fixed["prediction_inputs"][0]
    assert first["prediction_time"] == 10
    assert first["features"] == [
        {"name": "sensor_level", "available_at": 9, "value": 0},
        {"name": "shift_index", "available_at": 10, "value": 0},
    ]
    assert bad["prediction_inputs"][0]["features"][-1]["name"] == "status_code"


def test_verification_uses_availability_not_the_feature_name():
    with pytest.raises(ValueError, match="status_code"):
        case.verify("bad")
    case.verify("fixed")

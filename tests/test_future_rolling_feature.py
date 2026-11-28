import pytest

from ml_failure_lab.cases.future_rolling_feature import (
    OBSERVATIONS,
    RollingFeature,
    require_available_sources,
    rolling_features,
    verify,
)


def test_verify_reports_current_and_future_sources():
    with pytest.raises(
        ValueError, match=r"Prediction at time 1 .* index 1 \(time 1\), index 2 \(time 2\)"
    ):
        verify("bad")
    verify("fixed")


def test_current_observation_alone_violates_availability():
    feature = RollingFeature(12, (0, 1, 2), (3, 7, 12), 4)
    with pytest.raises(ValueError, match=r"index 2 \(time 12\)"):
        require_available_sources([feature])


def test_feature_means_and_sources_around_the_jump():
    bad = {row.prediction_time: row for row in rolling_features(OBSERVATIONS, "bad")}
    fixed = {row.prediction_time: row for row in rolling_features(OBSERVATIONS, "fixed")}

    assert bad[3].source_indices == bad[3].source_times == (2, 3, 4)
    assert bad[3].value == pytest.approx((6 + 8 + 38) / 3, rel=0, abs=1e-12)
    assert fixed[3] == RollingFeature(3, (0, 1, 2), (0, 1, 2), 4)
    assert fixed[4] == RollingFeature(4, (1, 2, 3), (1, 2, 3), 6)
    assert fixed[5].source_indices == fixed[5].source_times == (2, 3, 4)
    assert fixed[5].value == pytest.approx((6 + 8 + 38) / 3, rel=0, abs=1e-12)


def test_centered_and_trailing_windows_omit_incomplete_boundaries():
    bad = rolling_features(OBSERVATIONS, "bad")
    fixed = rolling_features(OBSERVATIONS, "fixed")
    assert [row.prediction_time for row in bad] == [1, 2, 3, 4, 5]
    assert [row.prediction_time for row in fixed] == [3, 4, 5, 6]
    assert rolling_features(OBSERVATIONS[:3], "fixed") == []


def test_source_times_are_read_from_observations_with_gaps():
    observations = ((3, 1), (7, 5), (12, 9), (20, 50))
    fixed = rolling_features(observations, "fixed")
    assert fixed == [RollingFeature(20, (0, 1, 2), (3, 7, 12), 5)]
    require_available_sources(fixed)


@pytest.mark.parametrize("prediction_time", [3, 4, 5, 6])
def test_changing_current_and_future_values_preserves_the_fixed_feature(prediction_time):
    changed = tuple(
        (time, value + 300 if time >= prediction_time else value) for time, value in OBSERVATIONS
    )
    original = rolling_features(OBSERVATIONS, "fixed")
    updated = rolling_features(changed, "fixed")

    index = prediction_time - 3
    assert updated[index] == original[index]
    if prediction_time < 6:
        assert updated[index + 1].value == pytest.approx(
            original[index + 1].value + 100, rel=0, abs=1e-12
        )

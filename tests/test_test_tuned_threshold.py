"""The acceptance checks of #18, on the fixture the case ships with."""

import numpy as np
import pytest

from ml_failure_lab.cases.test_tuned_threshold import (
    accuracy_at,
    fixture,
    select_on_validation,
    tune_on,
)


def test_validation_selects_half_and_the_frozen_test_scores_three_quarters() -> None:
    data = fixture()

    threshold = select_on_validation(
        data["validation_ids"],
        data["validation_scores"],
        data["validation_labels"],
        data["test_ids"],
    )

    assert np.isclose(threshold, 0.5)
    assert np.isclose(accuracy_at(data["test_scores"], data["test_labels"], threshold), 0.75)


def test_a_final_test_id_in_the_selection_input_raises() -> None:
    data = fixture()

    with pytest.raises(ValueError, match="final-test records reached threshold selection"):
        select_on_validation(
            ("v1", "v2", "t1"),
            np.array([0.2, 0.4, 0.6]),
            np.array([0, 0, 1]),
            data["test_ids"],
        )


def test_changing_only_the_test_labels_leaves_the_validation_threshold() -> None:
    # The second acceptance check in #18: the corrected selection cannot see the
    # test labels, so flipping them changes the test score and nothing else.
    data = fixture()
    flipped = {**data, "test_labels": np.array([1, 1, 0, 0])}

    before = select_on_validation(
        data["validation_ids"],
        data["validation_scores"],
        data["validation_labels"],
        data["test_ids"],
    )
    after = select_on_validation(
        flipped["validation_ids"],
        flipped["validation_scores"],
        flipped["validation_labels"],
        flipped["test_ids"],
    )

    assert before == after == 0.5
    assert accuracy_at(data["test_scores"], data["test_labels"], before) != accuracy_at(
        flipped["test_scores"], flipped["test_labels"], after
    )


def test_tuning_reports_the_ids_it_saw() -> None:
    # tune_on used to take `ids` and drop it, so the overlap check compared two
    # copies of the caller's arguments rather than the input tuning used.
    threshold, accuracy, seen = tune_on(("v1", "v2"), np.array([0.2, 0.8]), np.array([0, 1]))

    assert seen == ("v1", "v2")
    assert threshold in (0.3, 0.5, 0.7)
    assert accuracy <= 1.0

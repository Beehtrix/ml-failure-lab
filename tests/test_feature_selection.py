import numpy as np
import pytest
from sklearn.feature_selection import SelectKBest

from ml_failure_lab.cases import feature_selection


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_selector_audit_tracks_actual_test_rows_in_fit_input(seed):
    bad, test_ids, bad_score = feature_selection.experiment("bad", seed)
    fixed, fixed_test_ids, fixed_score = feature_selection.experiment("fixed", seed)

    assert len(bad.fitted_rows & set(test_ids)) == 50
    assert not fixed.fitted_rows & set(fixed_test_ids)
    assert len(fixed.fitted_rows) == 150
    assert 0 <= bad_score <= 1
    assert 0 <= fixed_score <= 1
    # A score ordering is deliberately not part of the evaluation requirement.


def test_unseen_test_labels_rejects_a_selector_fitted_on_test_rows():
    fitted = feature_selection.SelectorFit(selector=SelectKBest(), fitted_rows=frozenset({1, 2, 3}))
    with pytest.raises(ValueError, match="must not fit"):
        feature_selection.require_unseen_test_labels(fitted, np.array([3, 4]))


def test_selector_fit_on_every_row_is_rejected(monkeypatch):
    # Break the fit on purpose: the selector receives every row, while the recorded
    # audit rows still claim the training split only.
    original = feature_selection.fit_input

    def every_row(features, targets, rows):
        return original(features, targets, np.arange(len(targets)))

    monkeypatch.setattr(feature_selection, "fit_input", every_row)
    with pytest.raises(ValueError, match="training rows alone"):
        feature_selection.verify("fixed")

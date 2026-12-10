import pytest

from ml_failure_lab.cases import tuning_on_test as case


def test_bad_approach_selects_on_every_final_test_record():
    chosen = case.select("bad")
    assert chosen["selection_ids"] == chosen["test_ids"]
    assert chosen["selected_k"] in case.K_GRID
    result = case.report("bad")
    # The reported score is exactly the best score seen while scanning the grid on test.
    assert result["test_accuracy"] == result["selection_accuracy"]
    assert result["test_rows_used_for_selection"] == len(chosen["test_ids"])


def test_fixed_approach_selects_without_the_final_test_records():
    chosen = case.select("fixed")
    assert chosen["selection_ids"].isdisjoint(chosen["test_ids"])
    assert chosen["selected_k"] in case.K_GRID
    assert case.report("fixed")["test_rows_used_for_selection"] == 0


def test_verifies_the_selection_boundary():
    with pytest.raises(ValueError, match="final test"):
        case.verify("bad")
    case.verify("fixed")


def test_selection_is_reproducible():
    assert case.report("bad") == case.report("bad")
    assert case.report("fixed") == case.report("fixed")

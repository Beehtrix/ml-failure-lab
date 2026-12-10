import pytest

from ml_failure_lab.cases import group_leakage


def test_group_fixture_exposes_recognition_instead_of_new_entity_prediction():
    result = group_leakage.run()["measurements"]
    assert result[0]["overlapping_entities"] == 40
    assert result[0]["accuracy"] == 1.0
    assert result[1]["overlapping_entities"] == 0
    assert result[1]["accuracy"] == 0.5


def test_new_entity_requirement_uses_ids_even_for_different_records():
    sample = group_leakage.Sample
    train = [
        sample(10, 1.0, 1, 0),
        sample(10, 2.0, 1, 1),
        sample(10, 2.5, 1, 2),
        sample(20, 9.0, 0, 0),
    ]
    test = [sample(10, 5.0, 1, 3), sample(30, 10.0, 0, 0)]
    assert len(train) != len(test)
    assert set(train).isdisjoint(test)
    assert group_leakage.overlapping_entities(train, test) == {10}
    with pytest.raises(ValueError, match="disjoint"):
        group_leakage.require_new_entities(train, test)

    disjoint_test = [sample(40, 5.0, 1, 3), test[1]]
    group_leakage.require_new_entities(train, disjoint_test)

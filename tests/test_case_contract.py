import json
from pathlib import Path

import pytest

from ml_failure_lab.registry import CASES

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"case", "question", "measurements", "requirement", "interpretation", "limitation"}


@pytest.mark.parametrize("name", CASES)
def test_run_result_has_the_shared_shape(name):
    result = CASES[name].run()
    assert KEYS <= set(result)
    assert result["case"] == name
    for key in ("question", "requirement", "interpretation", "limitation"):
        assert isinstance(result[key], str) and result[key].strip()
    measurements = result["measurements"]
    assert isinstance(measurements, list) and measurements
    assert all(isinstance(row, dict) and "approach" in row for row in measurements)
    assert {"bad", "fixed"} <= {row["approach"] for row in measurements}
    json.dumps(result)


@pytest.mark.parametrize("name", CASES)
def test_case_has_a_page_and_a_readme_row(name):
    assert (ROOT / "docs" / "cases" / f"{name}.md").is_file()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"| [{name}](docs/cases/{name}.md) |" in readme

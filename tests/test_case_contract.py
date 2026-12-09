import json
import re
import tomllib
from pathlib import Path

import pytest

import ml_failure_lab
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


def test_readme_headline_count_matches_the_registry():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"(\d+) evaluation bugs that make ML scores lie\.", readme)
    assert match, "README needs the sentence '<N> evaluation bugs that make ML scores lie.'"
    assert int(match.group(1)) == len(CASES), (
        f"README says {match.group(1)} evaluation bugs but the registry has {len(CASES)}; "
        "update the count in the README headline."
    )


def test_version_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert ml_failure_lab.__version__ == pyproject["project"]["version"]

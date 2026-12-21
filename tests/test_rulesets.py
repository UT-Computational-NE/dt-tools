"""Tests for the rulesets in .github/rulesets/ (#117).

Each file is the request body an admin sends to GitHub's ruleset API, to
create the ruleset or to update it. These tests check the files against the
CI workflow they name, so that renaming a CI job without updating the
ruleset fails here, not as a required check that never reports.
"""

import itertools
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
RULESETS = ROOT / ".github" / "rulesets"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

#: The top-level fields of a ruleset request body, from GitHub's REST API
#: description. Creating a ruleset and updating one take the same fields.
BODY_KEYS = {"name", "target", "enforcement", "bypass_actors", "conditions", "rules"}

#: The app ID that GitHub Actions reports its check runs under.
GITHUB_ACTIONS_APP_ID = 15368

#: A ``${{ matrix.<key> }}`` expression in a job's name.
MATRIX_EXPRESSION = re.compile(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}")

#: Each ruleset file, and the ones the scan must find.
RULESET_FILES = sorted(path.name for path in RULESETS.glob("*.json"))
KNOWN_RULESET_FILES = {"master.json", "release-tags.json"}


def _ruleset(filename: str) -> dict:
    """The ruleset in ``.github/rulesets/<filename>``."""
    return json.loads((RULESETS / filename).read_text(encoding="utf-8"))


def _rule(ruleset: dict, kind: str) -> dict:
    """The ruleset's one rule of type ``kind``."""
    rules = [r for r in ruleset["rules"] if r["type"] == kind]
    assert len(rules) == 1, (
        f'the {ruleset["name"]} ruleset has {len(rules)} rules of type {kind}. '
        "Give it exactly one"
    )
    return rules[0]


def _required_checks() -> list[dict]:
    """The checks the master ruleset requires, each a context and an app ID."""
    rule = _rule(_ruleset("master.json"), "required_status_checks")
    return rule["parameters"]["required_status_checks"]


def _ci_job_names() -> set[str]:
    """Each CI job's name as GitHub reports it, one per matrix entry."""
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    names = set()
    for job_id, job in jobs.items():
        template = job.get("name", job_id)
        matrix = job.get("strategy", {}).get("matrix", {})
        assert not {"include", "exclude"} & set(matrix), (
            f"job {job_id} has a matrix include or exclude, which this test does "
            "not expand; teach _ci_job_names to expand it"
        )
        # Without a matrix expression in the name, GitHub appends the values
        # itself, as "build (3.11, ubuntu-latest)".
        assert not matrix or MATRIX_EXPRESSION.search(template), (
            f"job {job_id} has a matrix, but its name has no ${{{{ matrix.<key> }}}} "
            "expression, so GitHub appends the matrix values to it. Name it with "
            "one, as the tests job does"
        )
        keys = list(matrix)
        for values in itertools.product(*(matrix[k] for k in keys)):
            entry = dict(zip(keys, values))
            names.add(
                MATRIX_EXPRESSION.sub(
                    lambda m, entry=entry: str(entry[m.group(1)]), template
                )
            )
    return names


def test_master_requires_every_ci_job() -> None:
    """One required check per CI job, named as GitHub reports it. A check CI
    does not run never reports, and every PR waits on it."""
    required = {c["context"] for c in _required_checks()}
    jobs = _ci_job_names()
    assert required == jobs, (
        f"master.json requires {sorted(required - jobs)}, which CI does not run, "
        f"and CI runs {sorted(jobs - required)}, which master.json does not "
        "require. Update required_status_checks in .github/rulesets/master.json "
        "to match the job names in .github/workflows/ci.yml"
    )


def test_master_takes_each_check_from_github_actions() -> None:
    """Without the app ID, any app or commit status with a matching name
    passes the check."""
    others = [
        c["context"]
        for c in _required_checks()
        if c.get("integration_id") != GITHUB_ACTIONS_APP_ID
    ]
    assert not others, (
        f"{others} in master.json can be reported by any app, not only by CI. "
        f'Give each the "integration_id": {GITHUB_ACTIONS_APP_ID} of GitHub Actions'
    )


def test_the_scan_finds_each_ruleset() -> None:
    """A scan that misses a file drops its cases, and one that finds nothing
    leaves the test below with no cases, which pytest skips."""
    missing = KNOWN_RULESET_FILES - set(RULESET_FILES)
    assert not missing, (
        f"the scan of .github/rulesets/ found {RULESET_FILES}, not {sorted(missing)}. "
        "Check RULESET_FILES' glob"
    )


@pytest.mark.parametrize("filename", RULESET_FILES)
def test_a_ruleset_is_a_request_body(filename: str) -> None:
    """The file goes to the API as is, so it holds what creating or updating
    a ruleset accepts and nothing a GET adds, such as ``id`` or ``source``."""
    keys = set(_ruleset(filename))
    assert keys <= BODY_KEYS, (
        f"{filename} has {sorted(keys - BODY_KEYS)}, which the ruleset API does "
        "not accept, such as fields GitHub returns from a GET. "
        f"Keep only {sorted(BODY_KEYS)}"
    )
    assert {"name", "enforcement"} <= keys, (
        f"{filename} lacks {sorted({'name', 'enforcement'} - keys)}, which "
        "creating a ruleset requires. Add them"
    )

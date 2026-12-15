"""Tests for the install hints in the package's messages and docstrings.

CONTRIBUTING rule 2 asks that advice be tested by following it. A test cannot
run pip, so these follow each hint as far as the installed metadata goes: the
distribution a hint names is the one that installs ``dt_tools``, and the
extra it names is one that distribution provides.
"""

import re
from importlib import metadata
from pathlib import Path

import pytest

import dt_tools

PACKAGE = Path(dt_tools.__file__).parent

# One argument to pip, double-quoted so that zsh does not glob its brackets:
# a distribution with extras, or a name and a direct URL.
REQUIREMENT = re.compile(
    r'"(?P<name>[A-Za-z0-9._-]+)'
    r"(?:\[(?P<extras>[a-z0-9,-]+)\]| @ (?P<url>git\+https://\S+))\""
)


def _hints() -> list[tuple[str, str]]:
    """Every ``pip install`` in the package source, as (where, what follows)."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            for match in re.finditer(r"pip install\s+(.*)", line):
                where = f"{path.relative_to(PACKAGE.parent)}:{number}"
                found.append((where, match.group(1)))
    return found


HINTS = _hints()
IDS = [where for where, _ in HINTS]
EXTRA_HINTS = [(where, hint) for where, hint in HINTS if "[" in hint]


def test_the_scan_finds_the_hints() -> None:
    """An empty scan would pass every test below without checking one."""
    assert any(where.startswith("dt_tools/components/kinetics.py") for where in IDS)


@pytest.mark.parametrize(("where", "hint"), HINTS, ids=IDS)
def test_a_hint_is_one_quoted_requirement(where: str, hint: str) -> None:
    """Unquoted, ``reactor-dt-tools[physics]`` is a glob pattern to zsh,
    which refuses the command."""
    assert REQUIREMENT.match(hint), (
        f"{where}: write the hint as pip install \"<name>[<extra>]\", "
        f"not pip install {hint}"
    )


@pytest.mark.parametrize(
    ("where", "hint"), EXTRA_HINTS, ids=[where for where, _ in EXTRA_HINTS]
)
def test_a_hint_names_an_extra_of_the_distribution_that_installs_dt_tools(
    where: str, hint: str
) -> None:
    """Following the hint installs this package with the extra it names."""
    match = REQUIREMENT.match(hint)
    assert match, (
        f"{where}: write the hint as pip install \"<name>[<extra>]\", "
        f"not pip install {hint}"
    )
    # A checkout's egg-info lists the installed distribution a second time.
    owners = set(metadata.packages_distributions()["dt_tools"])
    # Uninstalling the stale one deletes the files both own, so reinstall.
    assert len(owners) == 1, (
        f"dt_tools is installed by {sorted(owners)}; pip uninstall all but "
        "reactor-dt-tools, then reinstall it (pip install -e . in a checkout)"
    )
    (distribution,) = owners
    assert match["name"] == distribution, (
        f"{where}: the hint installs {match['name']!r}, but dt_tools is "
        f"installed as {distribution!r}; name that in the hint"
    )
    provided = metadata.metadata(distribution).get_all("Provides-Extra") or []
    for extra in match["extras"].split(","):
        assert extra in provided, (
            f"{where}: {distribution} has no extra {extra!r}, only "
            f"{provided}; name one of those in the hint"
        )

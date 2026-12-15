"""Tests for the install hints in the package and its READMEs.

CONTRIBUTING rule 2 asks that advice be tested by following it. A test cannot
run pip, so these follow each hint as far as the installed metadata goes: the
distribution a hint names is the one that installs ``dt_tools``, and the
extra it names is one that distribution provides.
"""

import re
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

# The package source, and the READMEs that repeat its hints.
SOURCES = [
    *sorted((ROOT / "dt_tools").rglob("*.py")),
    ROOT / "README.md",
    *sorted((ROOT / "examples").rglob("*.md")),
]

# One argument to pip, double-quoted so that zsh does not glob its brackets.
REQUIREMENT = re.compile(r'"(?P<name>[A-Za-z0-9._-]+)\[(?P<extras>[a-z0-9,-]+)\]"')

# The one hint that names another package: xs_tools is not on PyPI, and PyPI
# refuses an upload that depends on it by URL, so it is installed by hand.
XS_TOOLS = '"xs_tools @ git+https://github.com/veracity-nuclear/xs_tools"'

# "pip install" and what follows, even past a line break. "pip install -e"
# installs a checkout, which is not a hint.
PIP_INSTALL = re.compile(r"pip install\s+(?!-e\s)(\S[^\n]*)")


def _hints() -> list[tuple[str, str]]:
    """Every install hint in SOURCES, as (where, what follows)."""
    found = []
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        for match in PIP_INSTALL.finditer(text):
            number = text.count("\n", 0, match.start(1)) + 1
            found.append((f"{path.relative_to(ROOT)}:{number}", match.group(1)))
    return found


def _distribution() -> str:
    """The one distribution that installs ``dt_tools``."""
    # A checkout's egg-info lists the installed distribution a second time.
    owners = set(metadata.packages_distributions()["dt_tools"])
    # Uninstalling the stale one deletes the files both own, so reinstall.
    assert len(owners) == 1, (
        f"dt_tools is installed by {sorted(owners)}; pip uninstall all but "
        "reactor-dt-tools, then reinstall it (pip install -e . in a checkout)"
    )
    (distribution,) = owners
    return distribution


HINTS = _hints()
IDS = [where for where, _ in HINTS]
EXTRA_HINTS = [(where, hint) for where, hint in HINTS if not hint.startswith(XS_TOOLS)]


def test_the_scan_finds_the_hints() -> None:
    """An empty scan would pass every test below without checking one."""
    xs_tools_hints = [where for where, hint in HINTS if hint.startswith(XS_TOOLS)]
    for source in (
        "dt_tools/components/kinetics.py",
        "README.md",
        "examples/02_simple_triga/README.md",
    ):
        assert any(where.startswith(source) for where, _ in EXTRA_HINTS), source
    for source in ("dt_tools/components/multigroup/xs_set.py", "README.md"):
        assert any(where.startswith(source) for where in xs_tools_hints), source


@pytest.mark.parametrize(("where", "hint"), HINTS, ids=IDS)
def test_a_hint_is_named_by_the_line_that_holds_it(where: str, hint: str) -> None:
    """The test id and every failure message point at this line."""
    path, number = where.rsplit(":", 1)
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    assert hint in lines[int(number) - 1], f"{where} does not hold {hint}"


@pytest.mark.parametrize(("where", "hint"), HINTS, ids=IDS)
def test_a_hint_is_one_quoted_requirement(where: str, hint: str) -> None:
    """Unquoted, ``reactor-dt-tools[physics]`` is a glob pattern to zsh,
    which refuses the command."""
    assert REQUIREMENT.match(hint) or hint.startswith(XS_TOOLS), (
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
    distribution = _distribution()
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


def test_a_stale_dt_tools_distribution_says_to_reinstall(monkeypatch) -> None:
    """Two distributions owning dt_tools is the stale install the CHANGELOG
    describes; uninstalling the old one alone deletes the files both own."""
    monkeypatch.setattr(
        metadata,
        "packages_distributions",
        lambda: {"dt_tools": ["dt_tools", "reactor-dt-tools"]},
    )
    with pytest.raises(AssertionError, match="then reinstall it"):
        _distribution()


def test_a_checkout_listing_the_distribution_twice_is_one_owner(
    monkeypatch,
) -> None:
    """A checkout's egg-info lists the installed distribution a second time."""
    monkeypatch.setattr(
        metadata,
        "packages_distributions",
        lambda: {"dt_tools": ["reactor-dt-tools", "reactor-dt-tools"]},
    )
    assert _distribution() == "reactor-dt-tools"

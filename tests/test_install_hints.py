"""Tests for the install hints in the package and its READMEs.

CONTRIBUTING rule 2 asks that advice be tested by following it. A test cannot
run pip, so these follow each hint as far as the installed metadata goes: the
distribution a hint names is the one that installs ``dt_tools``, and any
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

# A bare distribution name (PEP 508), which needs no quotes: it has no
# brackets. Only a shell comment (after whitespace) may follow, or the
# backtick that closes a hint written in prose, which may have a space before it.
NAME = r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
END = r"\s+#|\s*`|\s*$"
BARE = re.compile(NAME + f"(?={END})")
# In Python source a hint sits in a string, so the quote or parenthesis that
# closes it may follow the name too. Elsewhere either would reach the shell.
BARE_IN_PYTHON = re.compile(NAME + f"(?={END}|[\"')])")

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


def _requirement(where: str, hint: str) -> re.Match:
    """The requirement a hint names, as a bare name or a quoted requirement:
    unquoted, ``reactor-dt-tools[physics]`` is a glob pattern to zsh, which
    refuses the command, and a bare name has no brackets to quote."""
    in_python = where.split(":", 1)[0].endswith(".py")
    bare = BARE_IN_PYTHON if in_python else BARE
    match = REQUIREMENT.match(hint) or bare.match(hint)
    assert match, (
        f"{where}: pip install {hint} is not a bare name or a quoted "
        "requirement; "
        'write it as pip install <name>, or as pip install "<name>[<extra>]"'
    )
    return match


def _follow(where: str, hint: str) -> None:
    """Follow a hint as far as the installed metadata goes: it names the
    distribution that installs ``dt_tools``, and each extra it names is one
    that distribution provides."""
    match = _requirement(where, hint)
    distribution = _distribution()
    assert match["name"] == distribution, (
        f"{where}: the hint installs {match['name']!r}, but dt_tools is "
        f"installed as {distribution!r}; name that in the hint"
    )
    provided = metadata.metadata(distribution).get_all("Provides-Extra") or []
    extras = match.groupdict().get("extras")  # BARE names no extras
    for extra in extras.split(",") if extras else []:
        assert extra in provided, (
            f"{where}: {distribution} has no extra {extra!r}, only "
            f"{provided}; name one of those in the hint"
        )


HINTS = _hints()
IDS = [where for where, _ in HINTS]
# Every hint but xs_tools names this package, bare or with extras.
DT_TOOLS_HINTS = [
    (where, hint) for where, hint in HINTS if not hint.startswith(XS_TOOLS)
]


def test_the_scan_finds_the_hints() -> None:
    """An empty scan would pass every test below without checking one."""
    xs_tools_hints = [where for where, hint in HINTS if hint.startswith(XS_TOOLS)]
    for source in (
        "dt_tools/components/kinetics.py",
        "README.md",
        "examples/02_simple_triga/README.md",
    ):
        assert any(where.startswith(source) for where, _ in DT_TOOLS_HINTS), source
    for source in ("dt_tools/components/multigroup/xs_set.py", "README.md"):
        assert any(where.startswith(source) for where in xs_tools_hints), source
    # The README says how to install from PyPI, with no extra.
    bare_hints = [where for where, hint in DT_TOOLS_HINTS if BARE.match(hint)]
    assert any(where.startswith("README.md") for where in bare_hints), "README.md"


@pytest.mark.parametrize(("where", "hint"), HINTS, ids=IDS)
def test_a_hint_is_named_by_the_line_that_holds_it(where: str, hint: str) -> None:
    """The test id and every failure message point at this line."""
    path, number = where.rsplit(":", 1)
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    assert hint in lines[int(number) - 1], f"{where} does not hold {hint}"


@pytest.mark.parametrize(
    ("where", "hint"), DT_TOOLS_HINTS, ids=[where for where, _ in DT_TOOLS_HINTS]
)
def test_a_hint_names_the_distribution_that_installs_dt_tools(
    where: str, hint: str
) -> None:
    """Following the hint installs this package, with any extra it names."""
    _follow(where, hint)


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


def _advised(where: str, hint: str, refusal: str) -> list[str]:
    """The hints a refusal's advice leads to, read from the refusal itself,
    with any placeholder filled in from the installed metadata."""
    distribution = _distribution()
    provided = metadata.metadata(distribution).get_all("Provides-Extra") or []
    advice = refusal.rsplit("; ", 1)[1]
    if advice == "name that in the hint":
        (named,) = re.findall(r"installed as '([^']+)'", refusal)
        return [hint.replace(_requirement(where, hint)["name"], named, 1)]
    if advice == "name one of those in the hint":
        (listed,) = re.findall(r"only \[([^\]]*)\]", refusal)
        extras = re.findall(r"'([^']+)'", listed)
        assert extras, f"the refusal lists no extra to name: {refusal}"
        bad = _requirement(where, hint)["extras"]
        return [hint.replace(f"[{bad}]", f"[{extras[0]}]", 1)]
    forms = re.findall(r'pip install ("[^"]*"|[^\s,]+)', advice)
    assert forms, f"the refusal advises no form to write: {refusal}"
    return [
        form.replace("<name>", distribution).replace("<extra>", provided[0])
        for form in forms
    ]


README = "README.md:1"
PYTHON = "dt_tools/made_up.py:1"


@pytest.mark.parametrize(
    ("where", "hint", "refusal"),
    [
        # Bare, but not the distribution that installs dt_tools: one name
        # sorts before reactor-dt-tools and one after.
        (README, "dt_tools", "name that in the hint"),
        (README, "reactor_dt_tools", "name that in the hint"),
        # Unquoted brackets are a glob pattern to zsh.
        (README, "reactor-dt-tools[viz]", "write it as"),
        (README, '"reactor-dt-tools[nope]"', "name one of those"),
        # A flag or a path is not a distribution name.
        (README, "-U", "write it as"),
        (README, "--pre", "write it as"),
        (README, "-U reactor-dt-tools", "write it as"),
        (README, ".", "write it as"),
        # A name ends in a letter or digit, so a sentence's period is not one.
        (README, "reactor-dt-tools.", "write it as"),
        # A second requirement is not part of the hint.
        (README, "reactor-dt-tools numpy", "write it as"),
        # The shell reads # as a comment only after whitespace.
        (README, "reactor-dt-tools#x", "write it as"),
        # Outside Python source, a quote or parenthesis would reach the shell.
        (README, 'reactor-dt-tools"', "write it as"),
        (README, "reactor-dt-tools)", "write it as"),
        # In Python source, the closing mark comes right after the name.
        (PYTHON, "reactor-dt-tools )", "write it as"),
    ],
)
def test_a_hint_that_cannot_be_followed_is_refused_with_advice_that_works(
    where: str, hint: str, refusal: str
) -> None:
    """Each rule refuses on its own, whatever the README holds today, and the
    hints its advice leads to are accepted (CONTRIBUTING rule 2)."""
    with pytest.raises(AssertionError, match=re.escape(refusal)) as refused:
        _follow(where, hint)
    for advised in _advised(where, hint, str(refused.value).split("\n", 1)[0]):
        _follow(where, advised)


@pytest.mark.parametrize(
    ("where", "hint"),
    [
        (README, "reactor-dt-tools   # the core alone"),
        (README, "reactor-dt-tools`."),
        (README, "reactor-dt-tools `."),
        (README, "reactor-dt-tools   "),
        (PYTHON, 'reactor-dt-tools" to use it'),
        (PYTHON, "reactor-dt-tools' to use it"),
        (PYTHON, "reactor-dt-tools)"),
    ],
)
def test_a_bare_hint_may_end_in_a_comment_or_a_closing_mark(
    where: str, hint: str
) -> None:
    """A shell comment is not part of the requirement, nor is the backtick
    closing a hint in prose. In Python source, the quote or parenthesis
    closing the string that holds the hint is not part of it either."""
    _follow(where, hint)

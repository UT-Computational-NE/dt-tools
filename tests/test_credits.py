"""Tests that every file crediting the authors agrees with pyproject.toml (#125).

pyproject.toml's authors and maintainers are the source. CI's build job
checks that the wheel carries them. These tests check the other places that
name them: CITATION.cff, which GitHub and Zenodo read, the docs' author, and
the mailmap, through which ``git shortlog`` shows each person once. The
mailmap tests read the git history, so they run in a checkout, not in an
extracted sdist.
"""

import ast
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent

#: An ORCID iD in CITATION.cff, with its four groups of digits.
ORCID = re.compile(r"https://orcid\.org/(\d{4})-(\d{4})-(\d{4})-(\d{3}[\dX])")

#: The parts of a CFF person's name, in the order they are written.
CFF_NAME_PARTS = ("given-names", "name-particle", "family-names")


def _pyproject() -> dict:
    """The ``[project]`` table of pyproject.toml."""
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]


def _author_names() -> list[str]:
    """The name of each author in pyproject.toml, in order."""
    return [person["name"] for person in _pyproject()["authors"]]


def _maintainer() -> str:
    """The name of the first maintainer in pyproject.toml."""
    return _pyproject()["maintainers"][0]["name"]


def _pyproject_people() -> list[tuple[str, str]]:
    """The (name, email) of each author and maintainer, once each."""
    project = _pyproject()
    people = []
    for person in project["authors"] + project["maintainers"]:
        if (person["name"], person["email"]) not in people:
            people.append((person["name"], person["email"]))
    return people


def _citation_authors() -> list[dict]:
    """The authors in CITATION.cff."""
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    return yaml.safe_load(text)["authors"]


def _cff_name(author: dict) -> str:
    """A CITATION.cff author's full name, as pyproject.toml writes it."""
    return " ".join(author[part] for part in CFF_NAME_PARTS if part in author)


def _citation_names() -> list[str]:
    """The full name of each author in CITATION.cff, in order."""
    return [_cff_name(author) for author in _citation_authors()]


def _docs_author() -> str:
    """The ``author`` that docs/conf.py assigns, read without running it."""
    tree = ast.parse((ROOT / "docs" / "conf.py").read_text(encoding="utf-8"))
    (value,) = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["author"]
    ]
    return value


def _committers() -> set[tuple[str, str]]:
    """Each (name, email) that commits are authored under, after the mailmap."""
    log = subprocess.run(
        ["git", "log", "--use-mailmap", "--format=%aN%x00%aE"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {tuple(line.split("\0")) for line in log.splitlines()}


def _strays(
    committers: set[tuple[str, str]], name: str, email: str
) -> set[tuple[str, str]]:
    """The identities that ``git shortlog`` shows as another copy of a person.

    That is each identity with the person's name or email that is not the
    person's (name, email) itself.
    """
    return {
        (n, e)
        for n, e in committers
        if (n == name or e.lower() == email.lower()) and (n, e) != (name, email)
    }


def _orcid_check_digit(digits: str) -> str:
    """The ISO 7064 MOD 11-2 check digit of an ORCID iD's first 15 digits."""
    total = 0
    for digit in digits:
        total = (total + int(digit)) * 2
    result = (12 - total % 11) % 11
    return "X" if result == 10 else str(result)


def test_each_source_names_the_maintainer():
    """Each scan below finds the maintainer, so none compares two empty lists."""
    maintainer = _maintainer()
    assert maintainer in _author_names()
    assert maintainer in [name for name, _ in _pyproject_people()]
    assert maintainer in _citation_names()
    assert maintainer in _docs_author()


def test_the_history_scan_finds_committers():
    """The scan of the history finds (name, email) pairs to check.

    It asks for any committer, not the maintainer: a shallow clone of a fork
    may hold only someone else's commit.
    """
    committers = _committers()
    assert committers
    assert all(len(c) == 2 and "@" in c[1] for c in committers), committers


def test_the_citation_file_lists_the_authors():
    """CITATION.cff lists pyproject.toml's authors, by full name, in order."""
    expected = _author_names()
    listed = _citation_names()
    assert listed == expected, (
        f"CITATION.cff lists authors {listed}, but pyproject.toml lists "
        f"{expected}; make CITATION.cff's names agree"
    )


@pytest.mark.parametrize(
    ("author", "name"),
    [
        ({"given-names": "Ben", "family-names": "Collins"}, "Ben Collins"),
        (
            {
                "given-names": "Ludwig",
                "name-particle": "van",
                "family-names": "Beethoven",
            },
            "Ludwig van Beethoven",
        ),
    ],
)
def test_a_cff_name_is_written_in_order(author, name):
    """A CFF author's name parts join in the order a name is written."""
    assert _cff_name(author) == name


def test_the_maintainer_has_an_orcid():
    """The maintainer's entry in CITATION.cff gives an ORCID."""
    (entry,) = [a for a in _citation_authors() if _cff_name(a) == _maintainer()]
    assert "orcid" in entry, (
        f"CITATION.cff gives {_maintainer()} no ORCID; add it from orcid.org"
    )


def test_each_orcid_has_a_valid_check_digit():
    """Each ORCID in CITATION.cff ends in the check digit its digits give.

    The CFF schema checks only the pattern, and Zenodo refuses an ORCID with
    the wrong check digit when it archives a release.
    """
    for orcid in [a["orcid"] for a in _citation_authors() if "orcid" in a]:
        match = ORCID.fullmatch(orcid)
        assert match, (
            f"CITATION.cff's ORCID {orcid!r} is not of the form "
            "https://orcid.org/0000-0000-0000-0000; copy it from orcid.org"
        )
        digits = "".join(match.groups())
        assert digits[-1] == _orcid_check_digit(digits[:-1]), (
            f"CITATION.cff's ORCID {orcid!r} has the wrong check digit; "
            "copy it from orcid.org"
        )


@pytest.mark.parametrize(
    ("digits", "check"),
    [
        # orcid.org's own examples of a valid iD.
        ("000000021825009", "7"),
        ("000000021694233", "X"),
        # An iD from ORCID's API documentation, whose check digit is 0.
        ("000000015109370", "0"),
    ],
)
def test_the_check_digit_matches_orcids_examples(digits, check):
    """The check digit agrees with the examples orcid.org gives."""
    assert _orcid_check_digit(digits) == check


def test_the_docs_name_the_authors():
    """docs/conf.py's author names pyproject.toml's authors, in order."""
    names = _author_names()
    expected = ", ".join(names[:-1]) + " and " + names[-1]
    author = _docs_author()
    assert author == expected, (
        f"docs/conf.py's author is {author!r}, but pyproject.toml's authors "
        f"give {expected!r}; set author in docs/conf.py to that"
    )


@pytest.mark.parametrize(("name", "email"), _pyproject_people())
def test_the_mailmap_shows_each_person_once(name, email):
    """Every commit by an author or maintainer shows as pyproject.toml names them.

    A commit made under another name or email shows as a second person in
    ``git shortlog``, unless the mailmap maps it.
    """
    strays = _strays(_committers(), name, email)
    assert not strays, (
        f"git log --use-mailmap shows {sorted(strays)} besides "
        f"{name} <{email}>; map them to {name} <{email}> in .mailmap"
    )


@pytest.mark.parametrize(
    ("committer", "stray"),
    [
        (("Ben Collins", "ben.collins@utexas.edu"), False),
        (("bscollin", "ben.collins@utexas.edu"), True),
        (("Ben Collins", "ben@example.com"), True),
        (("bscollin", "Ben.Collins@utexas.edu"), True),
        # Sorts before the person, where the strays above sort after.
        (("Ben Collins", "BEN.COLLINS@utexas.edu"), True),
        (("Jonathan Salem", "js97242@my.utexas.edu"), False),
    ],
)
def test_a_stray_shares_the_name_or_the_email(committer, stray):
    """Only another name with the email, or another email with the name, is stray."""
    strays = _strays({committer}, "Ben Collins", "ben.collins@utexas.edu")
    assert (committer in strays) is stray

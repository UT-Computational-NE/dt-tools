"""Tests that every file crediting the authors agrees with pyproject.toml (#125).

pyproject.toml's authors and maintainers are the source. CI's build job
checks that the wheel carries them. These tests check the other places that
name them: CITATION.cff, which GitHub and Zenodo read, the docs' author, and
the mailmap, through which ``git shortlog`` shows each person once.

An extracted sdist has no git history and no docs/conf.py. There the tests
that read either one skip, and the rest still run.
"""

import ast
import os
import re
import shutil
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


def _docs_author(root: Path = ROOT) -> str:
    """The ``author`` that docs/conf.py assigns, read without running it.

    Skips the test when there is no docs/conf.py, as in an sdist.
    """
    conf = root / "docs" / "conf.py"
    if not conf.exists():
        pytest.skip("needs docs/conf.py, which the sdist leaves out")
    tree = ast.parse(conf.read_text(encoding="utf-8"))
    (value,) = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["author"]
    ]
    return value


def _committers(root: Path = ROOT) -> set[tuple[str, str]]:
    """Each (name, email) that commits are authored under, after the mailmap.

    Skips the test outside a git checkout, as in an sdist. It looks for
    ``.git`` in root itself, so a repository that root sits inside is not
    read in its place.
    """
    if not (root / ".git").exists():
        pytest.skip("needs the git history of a checkout, which an sdist lacks")
    log = subprocess.run(
        ["git", "log", "--use-mailmap", "--format=%aN%x00%aE"],
        cwd=root,
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {tuple(line.split("\0")) for line in log.splitlines()}


def _git_env() -> dict[str, str]:
    """The environment to run git in: the caller's, without its git settings.

    A git hook is given GIT_DIR, which would point git at the caller's
    repository instead of the one asked for, and a global or system config
    can ask for signed commits. Neither reaches git here.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _init_repo(repo: Path, git: str) -> None:
    """Make repo a git repository with one empty commit, by A <a@example.com>."""
    env = _git_env()
    subprocess.run([git, "init", "-q"], cwd=repo, env=env, check=True)
    subprocess.run(
        [git, "-c", "user.name=A", "-c", "user.email=a@example.com",
         "commit", "-q", "--allow-empty", "-m", "first"],
        cwd=repo,
        env=env,
        check=True,
    )


def _add_worktree(repo: Path, worktree: Path, git: str) -> None:
    """Add a linked worktree of repo at worktree, whose ``.git`` is a file."""
    subprocess.run(
        [git, "worktree", "add", "-q", "--detach", str(worktree)],
        cwd=repo,
        env=_git_env(),
        check=True,
    )


def _git() -> str:
    """The git executable, skipping the test when there is none on PATH."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("needs git on PATH")
    return git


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


def _orcid_problem(orcid: str) -> str | None:
    """What is wrong with an ORCID iD, or None when nothing is."""
    match = ORCID.fullmatch(orcid)
    if not match:
        return f"{orcid!r} is not of the form https://orcid.org/0000-0000-0000-0000"
    digits = "".join(match.groups())
    if digits[-1] != _orcid_check_digit(digits[:-1]):
        return f"{orcid!r} has the wrong check digit"
    return None


def test_each_source_names_the_maintainer():
    """Each scan below finds the maintainer, so none compares two empty lists."""
    maintainer = _maintainer()
    assert maintainer in _author_names()
    assert maintainer in [name for name, _ in _pyproject_people()]
    assert maintainer in _citation_names()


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
    orcids = [a["orcid"] for a in _citation_authors() if "orcid" in a]
    problems = [p for p in map(_orcid_problem, orcids) if p]
    assert not problems, (
        f"CITATION.cff's ORCIDs: {'; '.join(problems)}; copy them from orcid.org"
    )


def test_the_docs_name_the_authors():
    """docs/conf.py's author names pyproject.toml's authors, in order.

    pyproject.toml's authors include the maintainer, so a scan of
    docs/conf.py that found nothing would fail here.
    """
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


@pytest.mark.parametrize(
    ("orcid", "problem"),
    [
        # orcid.org's own examples of a valid iD, one ending in X.
        ("https://orcid.org/0000-0002-1825-0097", None),
        ("https://orcid.org/0000-0002-1694-233X", None),
        # An iD from ORCID's API documentation, whose check digit is 0.
        ("https://orcid.org/0000-0001-5109-3700", None),
        ("https://orcid.org/0000-0002-1825-0098", "has the wrong check digit"),
        ("https://orcid.org/0000-0002-1694-2330", "has the wrong check digit"),
        ("https://orcid.org/0000-0001-5313-604", "is not of the form"),
        ("https://orcid.org/0000-0002-1694-233Y", "is not of the form"),
    ],
)
def test_an_orcid_problem_is_named(orcid, problem):
    """A valid iD has no problem, and an invalid one says what is wrong."""
    found = _orcid_problem(orcid)
    if problem is None:
        assert found is None
    else:
        assert problem in found


def test_the_history_is_read_only_from_a_checkout(tmp_path):
    """Outside a checkout the history tests skip, and inside one they read it.

    A linked worktree counts as a checkout: its ``.git`` is a file, not a
    directory.
    """
    git = _git()
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(pytest.skip.Exception, match="git history"):
        _committers(repo)
    _init_repo(repo, git)
    worktree = tmp_path / "worktree"
    _add_worktree(repo, worktree, git)
    for checkout in (repo, worktree):
        try:
            assert _committers(checkout) == {("A", "a@example.com")}
        except pytest.skip.Exception:
            pytest.fail(f"the history scan skipped in the git checkout {checkout}")


def test_the_docs_are_read_only_where_they_exist(tmp_path):
    """Without docs/conf.py the docs test skips, and with it the test reads it."""
    with pytest.raises(pytest.skip.Exception, match="docs/conf.py"):
        _docs_author(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "conf.py").write_text('author = "A and B"\n', encoding="utf-8")
    try:
        assert _docs_author(tmp_path) == "A and B"
    except pytest.skip.Exception:
        pytest.fail("the docs scan skipped although docs/conf.py exists")


def test_git_is_found_only_on_path(monkeypatch):
    """The checkout test skips where git is not installed, as in a build sandbox."""
    if shutil.which("git") is not None:
        try:
            assert Path(_git()).name.startswith("git")
        except pytest.skip.Exception:
            pytest.fail("_git skipped although git is on PATH")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(pytest.skip.Exception, match="git on PATH"):
        _git()


def test_git_runs_without_the_callers_git_settings(tmp_path, monkeypatch):
    """A hook's GIT_DIR and a global config that signs commits are not read.

    git exports GIT_DIR and GIT_WORK_TREE to its hooks (githooks(5)), so a
    suite run from a hook would otherwise commit to the caller's repository.
    The global config that signs is both the one GIT_CONFIG_GLOBAL names and
    the one in HOME, where git looks when GIT_CONFIG_GLOBAL is unset.
    """
    git = _git()
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    subprocess.run([git, "init", "-q"], cwd=decoy, env=_git_env(), check=True)
    home = tmp_path / "home"
    home.mkdir()
    config = home / ".gitconfig"
    config.write_text(
        "[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = false\n", encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo, git)
    _add_worktree(repo, tmp_path / "worktree", git)
    for checkout in (repo, tmp_path / "worktree"):
        try:
            assert _committers(checkout) == {("A", "a@example.com")}
        except pytest.skip.Exception:
            pytest.fail(f"no git history at {checkout}: git wrote elsewhere")

    def in_decoy(*args: str) -> str:
        return subprocess.run(
            [git, *args],
            cwd=decoy,
            env=_git_env(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    assert in_decoy("rev-list", "--all", "--count").strip() == "0", (
        "a commit landed in the GIT_DIR repository"
    )
    assert len(in_decoy("worktree", "list").splitlines()) == 1, (
        "a worktree was added to the GIT_DIR repository"
    )


def test_the_git_environment_drops_the_callers_git_settings(monkeypatch):
    """Every GIT_* variable is dropped, and no global or system config is read."""
    monkeypatch.setenv("GIT_DIR", "/elsewhere/.git")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/elsewhere/gitconfig")
    monkeypatch.setenv("DT_TOOLS_PROBE", "kept")
    env = _git_env()
    assert "GIT_DIR" not in env
    assert "GIT_CONFIG_SYSTEM" not in env
    assert env["DT_TOOLS_PROBE"] == "kept"
    assert env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"

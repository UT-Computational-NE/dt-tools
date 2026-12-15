# The package version comes from git tags

dt-tools takes its version from annotated `vX.Y.Z` git tags through setuptools-scm, and `dt_tools.__version__` reads the installed package's metadata; no code or build file holds a version number. Every checkpoint and HDF5 output records `dt_tools_version` as provenance, and only a version derived from git makes that stamp name the code that wrote it: a tagged commit builds as its release, and any later commit as a `.devN+g<hash>` version naming the exact commit. Before this, a hand-typed `0.1.0` stamped every file from 121 commits alike.

Each release commit sets `version` and `date-released` in `CITATION.cff`, so a citation can say which release was used. The file is for citation only: nothing reads it at build or run time.

## Considered Options

- **A static version in `pyproject.toml`**, read through package metadata: simpler, but a tag can disagree with it, and every commit between releases claims the last release's number.
- **Static versions in both `pyproject.toml` and `dt_tools/__init__.py`, with a CI check that they match**: the most moving parts, with the same weakness between releases.

## Consequences

- CI must check out full history and tags (`fetch-depth: 0`), or builds report a `0.1.dev…` version.
- An editable install keeps the version it had when `pip install -e` last ran.
- A build needs a git checkout or an sdist; a bare copy of the source tree has no version.
- Cutting a release touches no code or build file. The release commit holds the changelog heading, the comparison links at the bottom of `CHANGELOG.md`, and `version` and `date-released` in `CITATION.cff`; the tag on that commit is the release.
- Between releases, `CITATION.cff` still names the last release, and a release commit that forgets it leaves it disagreeing with the tag: the weaknesses that ruled out a static version. Here they make only a citation wrong: the `dt_tools_version` stamp, not the citation, says which commit wrote a file.

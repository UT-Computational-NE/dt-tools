# Changelog

All notable changes to dt-tools are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
in its `0.x` form: until `1.0.0`, a minor version bump marks a breaking API
change, and a patch bump marks fixes and compatible additions.

Versions before 0.2.0 were not tracked: everything before was labeled `0.1.0`.

## [Unreleased]

### Added

- `CITATION.cff`, so dt-tools can be cited, and a `.mailmap`.
- All authors, and a maintainer, in the package metadata.
- A Contributor Covenant 3.0 code of conduct.
- `SECURITY.md`, on how to report a vulnerability privately.
- A note in the README and `pyproject.toml` that the `xs` extra needs read
  access to the private `xs_tools` repository.

### Changed

- Relicensed from Apache-2.0 to BSD-3-Clause, copyright Board of Regents,
  The University of Texas System.
- Code comments cite published sources instead of private repositories.
- The package version comes from git tags. A build between releases names
  its commit, and so does the `dt_tools_version` stamp in checkpoints and
  HDF5 output. A source tree that isn't installed reports `0+unknown`.

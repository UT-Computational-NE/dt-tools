# Changelog

All notable changes to dt-tools are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
in its `0.x` form: until `1.0.0`, a minor version bump marks a breaking API
change, and a patch bump marks fixes and compatible additions.

Versions before 0.2.0 were not tracked: everything before was labeled `0.1.0`.

## [Unreleased]

### Added

- A DOI. Each release is archived on Zenodo, under the concept DOI
  `10.5281/zenodo.25498126`, which `CITATION.cff` and a README badge now give.
- A `KineticsParameters` parameter can be reassigned in any form its
  constructor takes, such as `params.beta_eff = 0.0072`.
- `Checkpointable.configuration_attrs` names the constructor parameters a
  person may edit after construction, so that a checkpoint writes them as
  they are now.
- `MultigroupBalance` accepts `normalisation=None` as not given, with or
  without a `power_key`.

### Changed

- `MultigroupBalance.normalisation` is None when the balance has a
  `power_key`. It was `Constant(1.0)`, which the balance never read. Its
  `requires` then leaves out what a normalisation reads, for the same
  reason.
- `InversePointKinetics` with `between_samples="linear_power"` runs about
  4 times as fast on evenly spaced data, and every result is the same to
  the bit. `KineticsParameters` evaluates parameters that are all `Constant`
  once, which speeds up `PointKinetics` too, and the arrays it returns are
  read-only.
- `CITATION.cff`'s message asks to cite dt-tools by its DOI.
- Nicholas Patrick Luciano is named in full as author and maintainer, and
  `CITATION.cff` gives his ORCID.
- `SubcriticalRequiredError`'s message says "source-driven equilibrium", the
  glossary's term, where it said "steady state".
- Settings an object builds something from once, when it is built, are
  read-only, and reassigning one raises `AttributeError` saying to build a
  new object with the value you want. Before, a reassignment raised nothing
  and was ignored or half-applied. This breaks code that reassigns one, so
  the next release is a minor one. They are `BatemanComponent.key_prefix`
  and `.nuclide_names`, `ChainBatemanComponent.chain`, `DecayChain.nuclides`,
  `PointKinetics.parameters`, `InversePointKinetics.parameters` and
  `.between_samples`, `MultigroupKinetics.cross_sections` and `.data`,
  `FuelPin.stack` and `.length`, `FuelTemperature.pin`, every field of a
  `Material`, the attributes of the thermal properties `Polynomial`,
  `Tabulated` and `Function` (and the density and specific heat behind
  `Material.from_density`'s heat capacity), `PredictionComponent.strategy`
  (and so `XsSetComponent.strategy`), `PredictionParameter.strategy`, and
  `XsSetCrossSections.key` and `.names`. The arrays of a `Polynomial` or
  `Tabulated` property are read-only copies.

### Fixed

- A bool is no longer read as a number by the thermal code, which took
  `True` as 1 and `False` as 0. `FuelPin` refuses one for any of its
  numbers as it is built, in its `coolant_temperature` setter, and as the
  power, step size or `surface_htc` given to `solve`, `surface_heat_flow`,
  `wall_temperature` and `volumetric_source`. `FuelTemperature` and
  `SurfaceHTC` refuse one in the context where they read a power, a
  coefficient, a step size or a coolant temperature. Each raises
  `TypeError` naming the argument or key and saying to give a number. A
  flag in the context under `coolant_key` set the pin's coolant to 1 K,
  and the solve failed far from the mistake, outside a correlation's range.
  A setting reassigned after the pin is built is not checked yet (#156).
- A `FuelPin` finds its property band again when its coolant temperature
  changes, as `FuelTemperature` with a `coolant_key` changes it. The band
  stayed where the pin was built, so a coolant moved across a root of a
  correlation was solved on the wrong band, and the profile came out wrong
  with no error. Setting the temperature it already has costs nothing.
- A checkpoint of `KineticsParameters` keeps a reassigned parameter or
  `data`. It rebuilt them from the constructor's first arguments, as it
  still does for a subclass with its own constructor.
- `PredictionParameter` predicts again when an input array in the context
  is edited in place, where it handed back the last prediction. An input
  that changes only its sign of zero, its dtype or its type counts as a
  change too, and an input numpy can't make a plain array of, such as a
  dict or `None`, is predicted every time. Each evaluation hands back its
  own copy of the prediction, so editing one no longer changes what the
  next evaluation returns.
- `PointKinetics` no longer hands back the last step when the fractions or
  the decay constants keep their values but take a new shape. It solves the
  step again, so a set reshaped to 2-D now raises the step's own
  broadcast `ValueError`.
- `FuelTemperature` solves again when the pin's `coolant_temperature` is
  changed between two sweeps of a step, where it handed back the last
  solve.
- The set `KineticsParameters.evaluate` returns can't have a field rebound
  or deleted. With `Constant` parameters every caller gets the same set,
  so `evaluated.beta_eff = 0.5` changed what every later evaluation
  returned, past the `> 0` check.
- A checkpoint of a parameter keeps an edit made after construction, such
  as `constant.value = 0.0072` or an array edited in place. The `Constant`,
  `Interpolated`, `Polynomial`, `FromKey` and `Function` parameters were
  rebuilt from their constructors' first arguments.
- A checkpoint keeps the reassigned settings of components, filters and the
  objects they own, such as `bank.rods[0].worth`, `bank.reference` or a
  `ScalarKalman`'s `process_variance`, and a list or dict of them edited in
  place, such as `bank.rods`. A checkpoint of a `RodBank` or a
  `ReactivitySum` writes the rods or terms it holds, not the list or dict it
  was built from, so a later change to the caller's list or dict no longer
  reaches it. A `ControlSearch` is rebuilt from where its knob is now, so
  narrowed bounds that leave out where it started still load.
- `PredictionParameter` predicts again once `predict` is reassigned to
  another object, or `feature` to another name, where it handed back the
  last prediction for inputs it had seen. A strategy retrained in place
  still isn't seen, so build a new `PredictionParameter` for it.
- `FuelTemperature` solves again when the pin's `surface_htc`, `pin_count`,
  `atol`, `rtol` or `max_iterations` is changed between two sweeps of a
  step, where it handed back the last solve. A callable `surface_htc` is
  compared by identity, so a change inside it isn't seen; set a new one.

## [0.2.1] - 2026-12-21

### Added

- Documentation at https://dt-tools.readthedocs.io/, with an API reference
  generated from the docstrings, and a `docs` extra that builds it.
- An abstract in `CITATION.cff`, for Zenodo to use as the description of each
  archived release.

### Changed

- The README says to install from PyPI: `pip install reactor-dt-tools`, and
  each extra as `pip install "reactor-dt-tools[<extra>]"`.

## [0.2.0] - 2026-12-21

### Added

- `CITATION.cff`, so dt-tools can be cited, and a `.mailmap`.
- All authors, and a maintainer, in the package metadata.
- A Contributor Covenant 3.0 code of conduct.
- `SECURITY.md`, on how to report a vulnerability privately.
- A note in the README that installing xs_tools needs read access to its
  private repository.
- `U235_FAST_6GROUP`, Keepin's six-group delayed neutron data for U-235 fast
  fission.
- Links to the repository, the issues and the changelog in the package
  metadata, for the PyPI page.

### Changed

- Relicensed from Apache-2.0 to BSD-3-Clause, copyright Board of Regents,
  The University of Texas System.
- Code comments cite published sources instead of private repositories.
- The package version comes from git tags. A build between releases names
  its commit, and so does the `dt_tools_version` stamp in checkpoints and
  HDF5 output. A source tree that isn't installed reports `0+unknown`.
- The package is installed as `reactor-dt-tools`; the import is still
  `dt_tools`. If you installed dt-tools from a checkout before this, run
  `pip uninstall dt_tools` before reinstalling, or two distributions will own
  the same package. If you already reinstalled, run `pip uninstall dt_tools`
  and then reinstall once more: the uninstall deletes the files both own.
  Install hints now read
  `pip install "reactor-dt-tools[<extra>]"`.
- The README links to the other files in the repository by full URL, so the
  links also work on PyPI, which shows the README as the project description.

### Removed

- The `xs` extra: PyPI refuses a package that depends on a git URL. Install
  xs_tools by hand, as the README describes:
  `pip install "xs_tools @ git+https://github.com/veracity-nuclear/xs_tools"`.

### Fixed

- `U235_THERMAL_6GROUP` held Keepin's U-235 *fast*-fission data, two of whose
  decay constants were also off in the last digit. It now holds his
  thermal-fission set, as printed in Lamarsh & Baratta, 3rd ed., Table 3.5.
  Results computed with it change: delayed-neutron transients by about 1%,
  and the asymptotic rate at $1 from 7.48 to 7.25 1/s.

[Unreleased]: https://github.com/UT-Computational-NE/dt-tools/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/UT-Computational-NE/dt-tools/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/UT-Computational-NE/dt-tools/releases/tag/v0.2.0

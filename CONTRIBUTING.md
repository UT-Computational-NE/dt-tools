# Contributing to dt_tools

These are the coding standards for this repo. Each one is a judgment call
that reviews kept raising, written down so the next change gets it right the
first time. Each rule comes with its reason and one small example.

## Checks before you push

CI runs these, and a change must pass all of them:

```bash
pip install -e ".[dev,viz,physics,hdf5]"
pytest --cov=dt_tools --cov-report=term-missing --cov-fail-under=95
pylint dt_tools
pylint tests \
    --disable=missing-class-docstring \
    --disable=too-few-public-methods \
    --disable=too-many-lines \
    --disable=abstract-class-instantiated \
    --disable=use-implicit-booleaness-not-comparison
pylint verification
```

The docs build needs Python 3.13:

```bash
pip install -e ".[docs,viz,physics,hdf5,net]"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

CI runs other jobs too.
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) is the authority on
all of them, and on these commands.

## 1. Every check has a test that fails when the check is broken

A guard, a branch, an error's advice or a cache key's fields: removing or
weakening any of them must turn a test red. Show it by breaking the check
once, by hand, before calling the test done. If the suite stays green, the
test doesn't pin the check.

**Why:** a check with no failing test can be deleted in a refactor and
nobody notices. This came up in every review round, more than any other rule.

**Example:** `GapError` says "1 consecutive sample", not "1 consecutive
samples", when `max_held=1`. Change `max_held == 1` to `max_held == 2` in
`GapError.__init__`, and `test_a_limit_of_one_says_sample` fails.

A comparison guard has two sides to break. Test it with an input on each
side of its boundary: for `!=`, changing it to `<` and to `>` must each turn
a test red, and for `==`, changing it to `<=` and to `>=` must. A test from
one side pins only that side.

**Example:** `dt_tools.__getattr__` raises `AttributeError` when
`name != "__version__"`. `test_any_other_missing_attribute_still_raises`
tries `Twinn` and `twinn`, which sort before and after `"__version__"`.
With `Twinn` alone, changing `!=` to `<` passed the whole suite, and
`dt_tools.twinn` returned the version string (#88).

A test parametrized over a scan of files can break in the scan itself: in a
source it reads, or in a filter that builds a list from what it found. Give
the scan a test that asserts at least one known item from each source it
reads, and at least one in each list a test is parametrized over. A scan
that misses a source drops that source's cases, and one that finds nothing
leaves a test with no cases, which pytest skips. Either way the suite stays
green.

**Example:** `tests/test_install_hints.py` scans the package source,
`README.md` and `examples/**/*.md` for install hints.
`test_the_scan_finds_the_hints` asserts that `DT_TOOLS_HINTS`, the hints
that name this package, holds one from each of those. Change the filter
that builds it to `if False`, or drop `examples/**/*.md`, and the test
fails. Two reviews of #115 found each change passing every test in that
file.

## 2. Advice in an error message is tested by following it

When an error tells the user what to do, a test does what it says, and the
advised value is then accepted.

**Why:** advice that is checked only for being present can be wrong. A test
that follows it proves it works.

**Example:** `UnresolvedStepError` advises "Take dt <= ... s".
`test_following_the_advice_commits` reads that `dt` from the message and
steps with it, which must commit. It found that a reactivity of 0.6121 β_eff
at 10 s was advised a `dt` that was then refused again.

## 3. An error message ends with what to do

Say what went wrong, then what the user can change to fix it.

**Why:** the user reading the message is the one who has to act on it, and
the code raising it usually knows the fix.

**Example:** the `FilterError` subclasses. `FilterKeyError` ends "Check the
spelling, or seed it with set_initial(...)." `FilterCollisionError` ends
"Rename the filtered key, or whatever else writes that name."

## 4. A bool is not a number

A parameter or context value read as a number rejects `True` and `False`, or
skips them. Use:

```python
isinstance(x, Real) and not isinstance(x, bool)
```

**Why:** `bool` is a subclass of `int`, so `isinstance(True, Real)` is true.
Without the second test, `settle=True` is a settle time of one second, and a
flag in the context is scored as a measurement.

**Example:** `_is_number` in `dt_tools/io/comparison.py`, which
`ComparisonReporter` uses for `settle` and for a pair's reference. Its `lag`
check does the same for `Integral`, and
`test_a_lag_is_a_whole_number_of_steps` passes it `True`. `HoldLastGood`'s
`max_held` check in `dt_tools/core/filters.py` is another.

## 5. A constructor checks each argument as it was given

Validate every argument in the constructor, whatever happens to it later.
Validation doesn't depend on a later code path reading the argument.

**Why:** a check that runs only on some code path lets a bad value construct
on every other path. It fails later, far from the mistake, or never.

**Example:** in #49, `ComparisonReporter` checked a scalar `settle` only when
mapping it over the gates that have a condition. With no such gate,
`settle=-1` and `settle="abc"` both constructed. Now `_settles` checks the
number before mapping it. `test_a_bad_number_is_refused_with_no_gate_to_settle`
and `test_a_settle_that_is_not_a_number_is_refused` pin both cases.

## 6. A storage concern stays in storage

A conversion made to suit a file format belongs in `state_dict` and its
loader. It never reshapes what the user sees in an error's attributes or in
the context.

**Why:** the user needs the value as it arrived to find what went wrong.
The file format's limits are the checkpoint's problem, not theirs.

**Example:** `HoldLastGood` must checkpoint a last input of `10**400`, an int
too large for a float or for the 64 bits a checkpoint stores an int in. In #52,
converting it in `apply_to` changed `GapError.value`. The conversion now lives
in `Filter.state_dict`, for every filter (#65), and
`test_a_gap_error_in_a_twin_carries_the_raw_sample` checks that
`GapError.value` is still the int `10**400`.

## 7. A re-exported name is listed where it is defined

When a package's `__all__` re-exports a name, the module that defines it
lists the name too: in its own `__all__`, or, if it has none, as a public
name. Re-export it under its own name, and only from inside dt_tools.

**Why:** the API reference documents each object once, on the page of the
module that defines it, and a package's page links each name in its
`__all__` there. A name its definer doesn't list has nowhere to link, and
the docs build fails (#91).

**Example:** `dt_tools.__all__` lists `GapError`, which
`dt_tools/core/filters.py` defines and lists in its own `__all__`. Take it
out of the latter and the docs build fails: "dt_tools.GapError is
re-exported, but dt_tools.core.filters does not list it".

## 8. A change of terms is checked in what readers see

When a change brings a term or a unit into line with `GLOSSARY.md`, search
the built output as well as the source: the docs site and
`verification/report.tex`. A term reaches readers in forms that a source
grep for it won't match.

**Why:** the same value is spelled several ways on its way to a page. In
#102 a grep of the source for `$` and "dollar" came back clean, and the
reviews of #131 still found more: cents written `¢`, LaTeX's `\,\$` in the
verification report, and check labels in the test files, which the report
prints as its tables.

**Example:** after `python verification/report.py --no-pdf`,
`grep -cF '\$' verification/report.tex` counts the report's lines that show
a dollar figure. It found 78 during review 2 of #131, all from `quantity=`
and `note=` strings in `tests/test_verification.py` and its sibling test
files. Now it finds none.

## 9. Reused work is keyed on all it reads, bit for bit

When a result is stored and handed back in place of being computed again,
its key holds every input the computation reads, each compared by its bits
and its shape. No caller can change the stored result, and neither can a
copy or a pickle of its owner.

**Why:** a key that misses a change hands back a stale result with no error,
and so does a stored result that a caller changed. A test that repeats the
same input passes either way. The reviews of #140 found four: three values
that compared equal to the stored ones but computed differently, and a
copied set whose arrays came back writable.

**Example:** `KineticsParameters._constant_key` in
`dt_tools/components/kinetics.py` fingerprints each `Constant`'s value by
its float bits and shape. Compared with `==`, `-0.0` matched `0.0`, and a
list edited in place matched itself. Compared by `tobytes()` alone, an
array reshaped to (2, 3) matched the stored (6,) one. The stored arrays are
read-only, and `__getstate__` leaves the stored set out of a copy, because
a `deepcopy` brought its arrays back writable. `test_a_negative_zero_is_seen`,
`test_a_new_shape_is_seen` and `test_a_copy_freezes_its_own_set` each fail
when their part is undone.

A stored result kept safe by copying is copied as deep as a caller can
reach. What a caller is handed shares nothing it can edit with the stored
result, or with an object that whatever computed the result keeps.

**Example:** `PredictionParameter` in `dt_tools/components/ml.py` stores a
copy of each prediction and hands back a copy on every evaluation. Review 1
of #145 found it handing back the predictor's own array on a miss, and
review 3 found `ndarray.copy()` on an object array, which shares the lists
the array holds. `_copy` now sends an object array to `deepcopy`.
`test_a_new_prediction_is_handed_back_as_a_copy` and
`test_an_object_array_prediction_is_copied_deeply` each fail when their
part is undone.

## Changelog

A PR that changes user-visible behavior adds a line under `[Unreleased]` in
[`CHANGELOG.md`](CHANGELOG.md), under the heading that fits (Added, Changed,
Fixed, ...). Tests, CI and refactors need no entry. Review checks this, not
CI.

## Rulesets

[`.github/rulesets/`](.github/rulesets/) defines what protects `master` and
the release tags. Each file is the request body for GitHub's ruleset API.

When a PR renames, adds or removes a CI job, it updates
`required_status_checks` in `master.json` to match. That includes a new
Python version in the test matrix. After the PR merges, an admin re-applies
the ruleset. A PR that renames or removes a job waits on the old check, so an
admin merges it past the ruleset.

**Why:** `master` takes a PR only once every required check has passed. A
check that no job reports any more never passes, so every PR waits on it.
`tests/test_rulesets.py` fails when `master.json` and the CI workflow
disagree, but only an admin can update the live ruleset.

**Example:** adding `"3.14"` to the `tests` matrix adds the job
`tests (python 3.14)`. The same PR adds
`{"context": "tests (python 3.14)", "integration_id": 15368}` to
`master.json`. Once it merges, an admin finds the ruleset's id and sends the
file:

```bash
gh api repos/UT-Computational-NE/dt-tools/rulesets
gh api --method PUT repos/UT-Computational-NE/dt-tools/rulesets/<id> \
    --input .github/rulesets/master.json
```

## Releasing

The maintainer releases by hand, whenever `[Unreleased]` holds something
worth shipping. The package takes its version from the tag (ADR 0002).
`CITATION.cff` is the one file that names it, so a citation can say which
release was used.

1. In one commit, rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD`, open a new
   empty `[Unreleased]` above it, update the comparison links at the bottom
   of `CHANGELOG.md` (the first release adds them), and set `version` and
   `date-released` in `CITATION.cff`. It lands through a PR, like any other
   change.
2. Tag the commit that merge creates on `master`, not the commit on the PR
   branch: squashing makes a new one, and only it is on `master`. Run
   `git fetch origin`, find the release commit with `git log origin/master`,
   then `git tag -a vX.Y.Z <commit> -m "dt-tools X.Y.Z"` and
   `git push origin vX.Y.Z`. Only admins can create a `v*` tag.
3. Create a GitHub Release from the tag, with that version's changelog
   section as its notes. Publishing it runs
   [`publish.yml`](.github/workflows/publish.yml), which uploads the release
   to PyPI as `reactor-dt-tools` once a maintainer approves the `pypi`
   deployment. PyPI never takes a version twice, so check the tag first.
   Publishing it also archives the release on Zenodo, which mints a DOI for
   that version under the concept DOI in `CITATION.cff`
   (`10.5281/zenodo.25498126`). Zenodo reads the record's metadata from
   `CITATION.cff` at the tag, and never deletes a published record.

The README's opening paragraphs appear twice more: as the `abstract` in
`CITATION.cff`, which becomes each Zenodo record's description, and, shorter,
as `description` in `pyproject.toml`, the summary on PyPI. When the opening
changes, update the abstract to match before the next release, and check that
the summary still fits.

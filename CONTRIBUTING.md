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

## 2. Advice in an error message is tested by following it

When an error tells the user what to do, a test does what it says, and the
advised value is then accepted.

**Why:** advice that is checked only for being present can be wrong. A test
that follows it proves it works.

**Example:** `UnresolvedStepError` advises "Take dt <= ... s".
`test_following_the_advice_commits` reads that `dt` from the message and
steps with it, which must commit. It found that a reactivity of $0.6121 at
10 s was advised a `dt` that was then refused again.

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

## Changelog

A PR that changes user-visible behavior adds a line under `[Unreleased]` in
[`CHANGELOG.md`](CHANGELOG.md), under the heading that fits (Added, Changed,
Fixed, ...). Tests, CI and refactors need no entry. Review checks this, not
CI.

## Releasing

The maintainer releases by hand, whenever `[Unreleased]` holds something
worth shipping. The package takes its version from the tag (ADR 0002).
`CITATION.cff` is the one file that names it, so a citation can say which
release was used.

1. In one commit, rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD`, open a new
   empty `[Unreleased]` above it, update the comparison links at the bottom
   of `CHANGELOG.md` (the first release adds them), and set `version` and
   `date-released` in `CITATION.cff`.
2. Create the annotated tag `vX.Y.Z` on that commit and push it:
   `git tag -a vX.Y.Z -m "dt-tools X.Y.Z"` then `git push origin vX.Y.Z`.
3. Create a GitHub Release from the tag, with that version's changelog
   section as its notes. Publishing it runs
   [`publish.yml`](.github/workflows/publish.yml), which uploads the release
   to PyPI as `reactor-dt-tools` once a maintainer approves the `pypi`
   deployment. PyPI never takes a version twice, so check the tag first.

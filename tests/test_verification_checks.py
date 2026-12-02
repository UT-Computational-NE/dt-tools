"""The record every verification report row rests on.

A :class:`Check` decides pass or fail, and the ``verify`` fixture refuses
a failed one.  If either always said yes, every verification suite would
stay green whatever the code computed, so both are tested here directly.
"""

import math

import pytest

from tests.conftest import STORE
from tests.reference import Check, read_checks, write_checks


class TestError:
    """Relative by default, absolute when asked or when the reference is 0."""

    def test_relative(self) -> None:
        """|computed / reference - 1|."""
        check = Check(key="k", quantity="q", reference=2.0, computed=2.5)
        assert check.error == pytest.approx(0.25)

    def test_absolute_when_asked(self) -> None:
        """|computed - reference|."""
        check = Check(key="k", quantity="q", reference=2.0, computed=2.5,
                      absolute=True)
        assert check.error == pytest.approx(0.5)

    def test_absolute_against_a_zero_reference(self) -> None:
        """A relative error against zero is undefined."""
        check = Check(key="k", quantity="q", reference=0.0, computed=-3e-9)
        assert check.error == pytest.approx(3e-9)

    @pytest.mark.parametrize("reference, computed",
                             [(None, 1.0), (1.0, None), (None, None)])
    def test_none_without_both_numbers(self, reference, computed) -> None:
        """Nothing to compare."""
        check = Check(key="k", quantity="q", reference=reference,
                      computed=computed)
        assert check.error is None


class TestPassed:
    """Inside the bound passes, outside fails, no bound is informational."""

    def test_inside_the_tolerance(self) -> None:
        """Equal to the bound counts as inside."""
        check = Check(key="k", quantity="q", reference=1.0, computed=1.5,
                      tolerance=0.5, absolute=True)
        assert check.passed is True

    def test_outside_the_tolerance(self) -> None:
        """Just past the bound fails."""
        check = Check(key="k", quantity="q", reference=1.0,
                      computed=1.0 + 2e-13, tolerance=1e-13)
        assert check.passed is False

    def test_a_nan_fails(self) -> None:
        """NaN is not inside any bound."""
        check = Check(key="k", quantity="q", reference=1.0,
                      computed=math.nan, tolerance=1.0)
        assert check.passed is False

    def test_no_tolerance_is_informational(self) -> None:
        """Recorded and shown, never asserted."""
        check = Check.reported(key="k", quantity="q", computed=7.0,
                               reference=1.0)
        assert not check.asserted
        assert check.passed is None

    @pytest.mark.parametrize("reference, computed",
                             [(None, 1.0), (1.0, None)])
    def test_a_bound_with_nothing_to_compare_fails(self, reference,
                                                   computed) -> None:
        """A bound was promised, so a missing number cannot pass it."""
        check = Check(key="k", quantity="q", reference=reference,
                      computed=computed, tolerance=1e-12)
        assert check.asserted
        assert check.passed is False

    @pytest.mark.parametrize("condition, passed", [(True, True),
                                                   (False, False)])
    def test_holds_is_one_against_zero(self, condition, passed) -> None:
        """A qualitative check has the same arithmetic as the rest."""
        check = Check.holds(key="k", quantity="q", condition=condition)
        assert check.qualitative
        assert check.passed is passed


class TestVerify:
    """The fixture records every check and refuses a failed one."""

    def test_a_passing_check_is_recorded_and_returned(self, verify) -> None:
        """The check comes back, and it is the last one recorded."""
        check = Check(key="k", quantity="q", reference=1.0, computed=1.0,
                      tolerance=0.0)
        assert verify(check) is check
        assert STORE[-1] is check

    def test_an_informational_check_is_accepted(self, verify) -> None:
        """No bound, nothing to assert."""
        check = Check.reported(key="k", quantity="q", computed=1e9)
        assert verify(check) is check

    def test_a_failed_check_raises_with_its_numbers(self, verify) -> None:
        """The message is the check's summary, so the failure says why."""
        check = Check(key="chapter/test/x", quantity="q", reference=1.0,
                      computed=2.0, tolerance=1e-12)
        with pytest.raises(AssertionError, match="chapter/test/x"):
            verify(check)
        STORE.remove(check)

    def test_a_bound_with_no_reference_raises(self, verify) -> None:
        """A check the report would count as failed cannot pass here."""
        check = Check(key="k", quantity="q", computed=1.0, tolerance=1e-12)
        with pytest.raises(AssertionError):
            verify(check)
        STORE.remove(check)


def test_checks_round_trip_through_json(tmp_path) -> None:
    """What the suites write is what the report reads."""
    checks = [
        Check(key="a", quantity="q", reference=1.0, computed=1.0,
              tolerance=1e-12, note="n"),
        Check.reported(key="b", quantity="r", computed=3.0),
        Check.holds(key="c", quantity="s", condition=True),
    ]
    path = write_checks(checks, tmp_path / "deep" / "checks.json")
    assert read_checks(path) == checks

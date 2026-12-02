"""Fixtures for the verification suites.

The ``verify`` fixture is how a verification test states its comparison:
it asserts the recorded tolerance and keeps the record, so that the
verification report can be built from what the tests actually recorded
rather than from a second copy of the same calculation.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    # tests.reference needs numpy, and this conftest is collected for every
    # test, the core-only ones included; so it is imported only when used.
    from tests.reference import Check

#: Where the recorded checks are written, if anywhere.
CHECKS_ENV = "DT_TOOLS_CHECKS"

#: Every check recorded in this session, in the order it was recorded.
STORE: list[Check] = []


@pytest.fixture(scope="session", autouse=True)
def _record_checks():
    """Write the recorded checks out at session end.

    Only when ``DT_TOOLS_CHECKS`` names a file, which is how
    ``verification/report.py`` collects them.
    """
    STORE.clear()
    yield
    destination = os.environ.get(CHECKS_ENV)
    if destination:
        # pylint: disable-next=import-outside-toplevel
        from tests.reference import write_checks
        write_checks(STORE, destination)


@pytest.fixture
def verify():
    """Record a :class:`Check` and assert its tolerance.

    A check with no tolerance is informational: it is recorded and shown in
    the report, and nothing is asserted about it.

    Returns:
        ``verify(check) -> check``, which raises AssertionError if the
        check failed.
    """
    def record(check: Check) -> Check:
        STORE.append(check)
        assert check.passed is not False, check.summary
        return check

    return record

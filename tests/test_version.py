"""Tests for the package version."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _version_when_metadata(lookup: str) -> str:
    """``dt_tools.__version__`` in a fresh interpreter, with the metadata
    lookup for dt_tools replaced by ``lookup`` before dt_tools imports."""
    code = (
        "import importlib.metadata as metadata\n"
        "real = metadata.version\n"
        "def version(name):\n"
        "    if name != 'dt_tools':\n"
        "        return real(name)\n"
        f"    {lookup}\n"
        "metadata.version = version\n"
        "import dt_tools\n"
        "print(dt_tools.__version__)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def test_the_version_is_the_installed_package_metadata() -> None:
    """``__version__`` is whatever the installed distribution says, so the
    provenance stamp names the commit setuptools-scm built."""
    assert (
        _version_when_metadata("return '4.5.6.dev7+gabc1234'")
        == "4.5.6.dev7+gabc1234"
    )


def test_importing_dt_tools_does_not_import_importlib_metadata() -> None:
    """It doubles the import's time, so only reading the version loads it.
    A fresh interpreter, since this one may have it already."""
    code = (
        "import sys, dt_tools; "
        "assert 'importlib.metadata' not in sys.modules; "
        "dt_tools.__version__; "
        "assert 'importlib.metadata' in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, check=False
    )
    assert completed.returncode == 0


def test_any_other_missing_attribute_still_raises() -> None:
    """Only ``__version__`` is looked up lazily; a typo is still an error."""
    import dt_tools  # pylint: disable=import-outside-toplevel

    with pytest.raises(AttributeError, match="no attribute 'Twinn'"):
        _ = dt_tools.Twinn


def test_a_source_tree_that_is_not_installed_is_0_unknown() -> None:
    """With no installed metadata, importing still works, and the version
    says it is unknown rather than raising."""
    assert (
        _version_when_metadata("raise metadata.PackageNotFoundError(name)")
        == "0+unknown"
    )

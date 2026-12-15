"""Tests for the package version."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_the_version_is_the_installed_package_metadata() -> None:
    """``__version__`` is whatever the installed distribution says, so the
    provenance stamp names the commit setuptools-scm built. A fresh
    interpreter, with the metadata lookup replaced before dt_tools imports."""
    code = (
        "import importlib.metadata as metadata\n"
        "real = metadata.version\n"
        "metadata.version = lambda name: (\n"
        "    '4.5.6.dev7+gabc1234' if name == 'dt_tools' else real(name)\n"
        ")\n"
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
    assert completed.stdout.strip() == "4.5.6.dev7+gabc1234"

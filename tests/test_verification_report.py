"""The report generator's exit status, which CI and people both trust.

The generator must fail when a number it shows was never recorded, and
when pdflatex fails -- even if an earlier ``report.pdf`` is still on disk.
"""

import stat
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))

# pylint: disable=import-error,wrong-import-position
import harness  # noqa: E402
import report  # noqa: E402

from tests.reference import Check, write_checks  # noqa: E402


def fake_pdflatex(directory: Path, monkeypatch, status: int,
                  writes: bool) -> None:
    """Put a ``pdflatex`` on PATH that exits *status*, writing a PDF first
    if *writes*."""
    script = directory / "pdflatex"
    output = 'printf "%%PDF-fake" > "${last%.tex}.pdf"\n' if writes else ""
    script.write_text(
        "#!/bin/sh\n"
        "for last; do :; done\n"
        f"{output}"
        f"exit {status}\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{directory}:{Path(sys.executable).parent}")


def test_recorded_refuses_a_number_no_test_produced(tmp_path) -> None:
    """A chapter asking for an unrecorded key is an error, not a blank."""
    path = write_checks([Check.reported(key="a/b/c", quantity="q",
                                        computed=1.0)],
                        tmp_path / "checks.json")
    harness.load_checks(path)
    assert [check.key for check in harness.recorded("a/b")] == ["a/b/c"]
    with pytest.raises(LookupError, match="a/x"):
        harness.recorded("a/x")


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX shell script")
class TestPdfBuild:
    """A failed pdflatex is a failed build, whatever is already on disk."""

    def build(self, tmp_path, monkeypatch, status: int,
              writes: bool = True) -> int:
        """Run ``main`` on a one-check report with a fake pdflatex."""
        out = tmp_path / "out"
        out.mkdir()
        (out / "report.pdf").write_text("%PDF-stale", encoding="utf-8")
        checks = write_checks(
            [Check(key="a/b/c", quantity="q", reference=1.0, computed=1.0,
                   tolerance=0.0)],
            tmp_path / "checks.json",
        )
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake_pdflatex(bin_dir, monkeypatch, status, writes)

        def sections():
            return [harness.Section(
                title="One", equations="", discretization="",
                tests=[harness.Test(title="t", method="m",
                                    checks=harness.recorded("a/b"))],
            )]

        monkeypatch.setattr(report, "build_sections", sections)
        monkeypatch.setattr(
            report, "write",
            lambda s, title, path: harness.write(s, title,
                                                 out / "report.tex"),
        )
        return report.main(["--checks", str(checks)])

    def test_a_failed_pdflatex_fails_despite_an_earlier_pdf(
        self, tmp_path, monkeypatch, capsys
    ) -> None:
        """The stale PDF is not evidence that this build worked."""
        assert self.build(tmp_path, monkeypatch, status=1) == 1
        assert "built" not in capsys.readouterr().out

    def test_no_pdf_fails_despite_an_earlier_pdf(
        self, tmp_path, monkeypatch, capsys
    ) -> None:
        """pdflatex exited 0 but wrote nothing: the old PDF is not this one."""
        assert self.build(tmp_path, monkeypatch, status=0, writes=False) == 1
        assert "built" not in capsys.readouterr().out

    def test_a_successful_pdflatex_builds(self, tmp_path,
                                          monkeypatch) -> None:
        """The fresh PDF replaces the stale one."""
        assert self.build(tmp_path, monkeypatch, status=0) == 0
        pdf = tmp_path / "out" / "report.pdf"
        assert pdf.read_text(encoding="utf-8") == "%PDF-fake"

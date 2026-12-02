"""Infrastructure for the verification report: results, tables, figures.

The report is generated rather than written, so that every number in it
comes from a run of the code it describes.  A hand-copied table is wrong
the first time the tolerance moves.

The numbers themselves are not computed here.  They are recorded by the
verification suites through the ``verify`` fixture, written to JSON, and
fetched by prefix with :func:`recorded` -- so a row can only appear in the
report if a test recorded it, and a row with a bound is one the test
asserted.  The figures do march components again, to draw the paths the
tables summarize.
"""

# matplotlib.use() has to run before pyplot is imported, so the imports
# here are deliberately not all at the top.
# pylint: disable=wrong-import-position
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# pylint: disable-next=import-error
from tests.reference import Check, read_checks  # noqa: E402

BUILD = Path(__file__).parent / "build"
#: One consistent look for every figure in the report.
plt.rcParams.update({
    "figure.figsize": (6.2, 3.4),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})

#: Every check the suites recorded, in the order they recorded them.
_RECORDED: list[Check] = []


def load_checks(path) -> list[Check]:
    """Load the checks the verification suites recorded.

    Args:
        path: The JSON file written by the ``verify`` fixture.

    Returns:
        The checks.
    """
    _RECORDED.clear()
    _RECORDED.extend(read_checks(path))
    return list(_RECORDED)


def recorded(prefix: str) -> list[Check]:
    """The recorded checks whose key starts with *prefix*, in order.

    Args:
        prefix: A key prefix, ``chapter/test`` or ``chapter/test/quantity``.

    Returns:
        The matching checks.

    Raises:
        LookupError: If no recorded check matches, which means the report
            is asking for a number no test produced.
    """
    found = [check for check in _RECORDED if check.key.startswith(prefix)]
    if not found:
        raise LookupError(
            f"no recorded check matches {prefix!r}; the report cannot show "
            f"a number the test suite did not record"
        )
    return found


def escape(text: str) -> str:
    """Make a plain string safe to drop into LaTeX."""
    for bad, good in (("\\", r"\textbackslash{}"), ("_", r"\_"),
                      ("&", r"\&"), ("%", r"\%"), ("#", r"\#"),
                      ("$", r"\$"), ("{", r"\{"), ("}", r"\}"),
                      ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        text = text.replace(bad, good)
    return text


def maths(value: float, digits: int = 6) -> str:
    """Format a number as LaTeX maths, without the delimiters.

    Fixed notation where *digits* significant figures fit in it, and
    scientific notation otherwise -- rather than leaving it to ``%g``,
    which switches to a bare ``e+04`` of its own accord.
    """
    if value == 0.0:
        return "0"
    if 1e-3 <= abs(value) < 10.0 ** digits:
        return f"{value:.{digits}g}"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def number(value: float | None, digits: int = 6) -> str:
    """Format a number for a results table, or an em dash for None."""
    if value is None:
        return "---"
    return rf"\({maths(value, digits)}\)"


def bound(check: Check) -> str:
    """The asserted bound, as a table entry.

    An absolute bound is written with the inequality, a relative one bare,
    which is how the two are told apart in the tables.
    """
    if check.tolerance is None:
        return "---"
    if check.qualitative:
        return "required"
    if check.absolute:
        return rf"\(\le {maths(check.tolerance, 2)}\)"
    return rf"\({maths(check.tolerance, 2)}\)"


def verdict(check: Check) -> str:
    """Pass, fail, or nothing asserted."""
    if check.passed is None:
        return "---"
    return "pass" if check.passed else r"\textbf{FAIL}"


@dataclass
class Test:
    """One test in the report.

    Attributes:
        title: Short name.
        method: What the test does, in prose.
        expectation: The analytic statement being checked, as LaTeX.
        checks: The recorded comparisons, from :func:`recorded`.
        figure: Basename of a figure to include, if any.
        caption: Figure caption.
    """

    title: str
    method: str
    expectation: str = ""
    checks: list[Check] = field(default_factory=list)
    figure: str | None = None
    caption: str = ""


@dataclass
class Section:
    """One component's chapter.

    Attributes:
        title: Component name.
        equations: The equations solved, as LaTeX.
        discretization: How they are discretized, in prose.
        tests: The tests.
    """

    title: str
    equations: str
    discretization: str
    tests: list[Test] = field(default_factory=list)

    @property
    def checks(self) -> list[Check]:
        """Every check shown in this chapter."""
        return [check for test in self.tests for check in test.checks]


def save(name: str) -> str:
    """Write the current figure into the build directory.

    Args:
        name: Basename, without extension.

    Returns:
        The basename, for embedding.
    """
    BUILD.mkdir(parents=True, exist_ok=True)
    plt.savefig(BUILD / f"{name}.pdf")
    # A PNG alongside, for previewing the figure without a TeX toolchain.
    plt.savefig(BUILD / f"{name}.png", dpi=130)
    plt.close()
    return name


def write(sections: list[Section], title: str, path: Path) -> Path:
    """Write the LaTeX source.

    Args:
        sections: The chapters.
        title: Document title.
        path: Where to write the ``.tex``.

    Returns:
        *path*.
    """
    path.write_text(_document(sections, title), encoding="utf-8")
    return path


def compile_pdf(path: Path) -> Path | None:
    """Run pdflatex twice, for the table of contents.

    The previous PDF is deleted first, so a PDF on disk afterwards is one
    this run produced.

    Args:
        path: The ``.tex`` file.

    Returns:
        The PDF, or None if either pdflatex run failed or produced nothing.
    """
    pdf = path.with_suffix(".pdf")
    pdf.unlink(missing_ok=True)
    for _ in range(2):
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
             path.name],
            cwd=path.parent, check=False, capture_output=True,
        )
        if result.returncode != 0:
            return None
    return pdf if pdf.exists() else None


def _checks_table(checks: list[Check]) -> str:
    """A results table for one test."""
    if not checks:
        return ""
    rows = []
    for check in checks:
        qualitative = check.qualitative
        rows.append(
            " & ".join([
                check.quantity,
                "---" if qualitative else number(check.reference, 4),
                ("holds" if check.passed else "fails") if qualitative
                else number(check.computed, 4),
                "---" if qualitative else number(check.error, 2),
                bound(check),
                verdict(check),
            ]) + r" \\"
        )
    notes = [c.note for c in checks if c.note]
    table = "\n".join([
        r"\begin{center}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lrrrll@{}}",
        r"\toprule",
        r"Quantity & Analytic & Computed & Error & Asserted & Result \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])
    if notes:
        table += "\n" + "\n".join(rf"\emph{{{n}}}\par" for n in notes)
    return table


def _document(sections: list[Section], title: str) -> str:
    """The whole LaTeX source."""
    parts = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[margin=2.4cm]{geometry}",
        r"\usepackage{amsmath,amssymb,booktabs,graphicx,microtype}",
        r"\usepackage[colorlinks=true,linkcolor=black,"
        r"urlcolor=blue]{hyperref}",
        r"\graphicspath{{build/}}",
        r"\setlength{\parskip}{0.4em}",
        r"\setlength{\parindent}{0pt}",
        rf"\title{{{title}}}",
        r"\author{Generated by \texttt{verification/report.py}}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        _preamble(),
        r"\tableofcontents",
        r"\clearpage",
    ]
    parts.append(_summary(sections))
    parts.append(r"\clearpage")
    for section in sections:
        parts.append(rf"\section{{{section.title}}}")
        parts.append(r"\subsection*{Equations solved}")
        parts.append(section.equations)
        parts.append(r"\subsection*{Discretization}")
        parts.append(section.discretization)
        for test in section.tests:
            parts.append(rf"\subsection{{{test.title}}}")
            parts.append(test.method)
            if test.expectation:
                parts.append(test.expectation)
            parts.append(_checks_table(test.checks))
            if test.figure:
                parts.append("\n".join([
                    r"\begin{figure}[h]",
                    r"\centering",
                    rf"\includegraphics{{{test.figure}}}",
                    rf"\caption{{{test.caption}}}",
                    r"\end{figure}",
                ]))
        parts.append(r"\clearpage")
    parts.append(r"\end{document}")
    return "\n\n".join(parts)


def failures(sections: list[Section]) -> list[Check]:
    """Every check in the report that failed its own tolerance."""
    return [check for section in sections for check in section.checks
            if check.passed is False]


def _summary(sections: list[Section]) -> str:
    """A one-page table of what each chapter asserted, and how it went."""
    rows, total, asserted, failed = [], 0, 0, 0
    for section in sections:
        checks = section.checks
        bounded = [c for c in checks if c.asserted]
        lost = [c for c in bounded if not c.passed]
        errors = [c.error for c in bounded
                  if c.error is not None and not c.qualitative]
        total += len(checks)
        asserted += len(bounded)
        failed += len(lost)
        rows.append(" & ".join([
            section.title,
            str(len(section.tests)),
            str(len(checks)),
            str(len(bounded)),
            str(len(bounded) - len(lost)),
            str(len(lost)),
            number(max(errors), 3) if errors else "---",
        ]) + r" \\")

    lost = failures(sections)
    if lost:
        keys = ", ".join(escape(check.key) for check in lost)
        plural = "check" if len(lost) == 1 else "checks"
        prose = (rf"\textbf{{{len(lost)} asserted {plural} failed}}: "
                 rf"{keys}. The generator exits nonzero when this "
                 r"happens.")
    else:
        prose = (rf"Every one of the {asserted} asserted checks passed. The "
                 rf"remaining {total - asserted} rows are informational: a "
                 r"measurement with no closed form to compare against, "
                 r"recorded and shown but not asserted.")

    return "\n".join([
        r"\section*{Summary}",
        r"Each chapter's checks, and the worst relative error over the ones "
        r"that carry a bound. Qualitative checks --- monotone, bounded, "
        r"exactly equal --- are counted and asserted but have no magnitude, "
        r"so they are left out of the error column. In the chapter tables "
        r"an asserted bound is written $\le \varepsilon$ when it is "
        r"absolute and $\varepsilon$ when it is relative.",
        prose,
        r"\begin{center}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Chapter & Tests & Checks & Asserted & Passed & Failed "
        r"& Worst error \\",
        r"\midrule",
        *rows,
        r"\midrule",
        " & ".join(["Total", "", str(total), str(asserted),
                    str(asserted - failed), str(failed), ""]) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])


def _preamble() -> str:
    """The introduction, which explains what the numbers mean."""
    return r"""
\section*{What this report is}

Every number here is produced by running the code it describes; nothing is
transcribed. The generator \texttt{verification/report.py} first runs the
five verification suites, \texttt{tests/test\_verification.py},
\texttt{tests/test\_transitions.py},
\texttt{tests/test\_component\_verification.py},
\texttt{tests/test\_thermal\_verification.py} and
\texttt{tests/test\_system\_verification.py}, with each comparison recorded
through a \texttt{verify} fixture that asserts its tolerance and keeps the
record. The tables below are those records. A row can therefore only
appear here if a test recorded it, and where a row has a bound, the
tolerance in the \emph{Asserted} column is the one the suite enforced
rather than a label. The figures are drawn by marching the same components
again with the same builders, so they show the paths the tables summarize.
The closed forms, the component builders and the marching helpers all live
in the \texttt{tests/reference} package, which both the suites and the
figures import.

A check with no bound is marked informational: it is a measurement worth
reporting for which there is no closed form to compare against.

Four kinds of evidence appear, in rough order of strength.

\textbf{Exact solutions.} Where the equations have a closed form the
computed answer is compared to it directly. A relative error near machine
precision means the discretization is not the limiting factor.

\textbf{Order of accuracy.} Where a step or a mesh stands between the code
and the exact answer, the error is measured as that step is refined and the
observed order compared to the scheme's design order. Both forms of the
statement are asserted: the pairwise error ratio, which is what one
refinement gives, and the least-squares slope over the whole study, which
two points that happen to line up cannot satisfy. This is the strongest
evidence available for a discretization: a scheme can pass a loose
tolerance while being wrong, but it cannot fake its convergence rate.

\textbf{Null transients.} A model that is not being driven must not move.
The sharp form is that it must not move \emph{at any step size}: implicit
Euler at a state where $A x + S = 0$ returns $x$ identically, so a null
transient that decays away for large steps is an error in the balance
rather than discretization error.

\textbf{Transitions bounded by steady states.} Where no closed form for the
transient exists, the exact solutions are used at the ends. The model must
start at the first steady state, finish at the second, and never leave the
interval between them --- which catches an overshoot or a sign error that a
comparison of endpoints alone would not. The \emph{time} taken is checked
against the eigenvalues of the generator, which makes the asymptotic
behavior analytic too: a transition between steady states of
$\dot x = Ax + s$ decays at the eigenvalues of $A$, so its final approach
has the time constant $1/\min|\operatorname{Re}\lambda|$ over the decaying
modes.
"""

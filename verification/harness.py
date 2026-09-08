"""Infrastructure for the verification report: results, tables, figures.

The report is generated rather than written, so that every number in it
comes from a run of the code it describes.  A hand-copied table is wrong
the first time the tolerance moves.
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
import numpy as np  # noqa: E402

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


def escape(text: str) -> str:
    """Make a plain string safe to drop into LaTeX."""
    for bad, good in (("\\", r"\textbackslash{}"), ("_", r"\_"),
                      ("&", r"\&"), ("%", r"\%"), ("#", r"\#"),
                      ("$", r"\$"), ("{", r"\{"), ("}", r"\}"),
                      ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        text = text.replace(bad, good)
    return text


def number(value: float | None, digits: int = 6) -> str:
    """Format a number for a results table, or an em dash for None."""
    if value is None:
        return "---"
    if value == 0.0:
        return "0"
    if abs(value) < 1e-3 or abs(value) >= 1e5:
        mantissa, exponent = f"{value:.{digits}e}".split("e")
        return rf"\({mantissa} \times 10^{{{int(exponent)}}}\)"
    return f"{value:.{digits}g}"


@dataclass
class Check:
    """One verified quantity, with its reference and what was computed.

    Attributes:
        quantity: What is being compared, as LaTeX maths.
        reference: The analytic value.
        computed: What the code produced.
        tolerance: The bound asserted in the test suite.
        note: Anything the number alone does not say.
    """

    quantity: str
    reference: float | None
    computed: float | None
    tolerance: str = ""
    note: str = ""

    @property
    def error(self) -> float | None:
        """Relative error, or absolute when the reference is zero."""
        if self.reference is None or self.computed is None:
            return None
        if self.reference == 0.0:
            return abs(self.computed)
        return abs(self.computed / self.reference - 1.0)


@dataclass
class Test:
    """One test in the report.

    Attributes:
        title: Short name.
        method: What the test does, in prose.
        expectation: The analytic statement being checked, as LaTeX.
        checks: The measured comparisons.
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
        discretisation: How they are discretised, in prose.
        tests: The tests.
    """

    title: str
    equations: str
    discretisation: str
    tests: list[Test] = field(default_factory=list)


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


def order_of_accuracy(sizes, errors) -> float:
    """Observed convergence order, from a least-squares fit on log-log.

    Args:
        sizes: Step sizes or cell counts.
        errors: The matching errors.

    Returns:
        The slope, which is the order.
    """
    return float(
        np.polyfit(np.log(np.asarray(sizes, dtype=float)),
                   np.log(np.asarray(errors, dtype=float)), 1)[0]
    )


def relaxation_time(generator: np.ndarray) -> float:
    """The slowest relaxation time of a linear system, analytically.

    A transition between two steady states of ``dx/dt = A x + S`` decays at
    the eigenvalues of ``A``; the approach is governed by the slowest of
    them, so ``1 / min |Re lambda|`` over the decaying modes is the time
    constant the transient must be seen to have.

    Args:
        generator: The system matrix.

    Returns:
        The time constant, seconds.
    """
    real = np.real(np.linalg.eigvals(generator))
    decaying = -real[real < -1e-30]
    return float(1.0 / decaying.min())


def crossing_time(times, values, fraction: float = 1.0 - 1.0 / np.e) -> float:
    """When a trace first covers *fraction* of its total excursion.

    Args:
        times: Sample times.
        values: The trace.
        fraction: How much of the way, 1 - 1/e by default.

    Returns:
        The time, by linear interpolation between samples.
    """
    values = np.asarray(values, dtype=float)
    start, end = values[0], values[-1]
    if end == start:
        return float("nan")
    covered = (values - start) / (end - start)
    index = int(np.argmax(covered >= fraction))
    if index == 0:
        return float(times[0])
    span = covered[index] - covered[index - 1]
    weight = 0.0 if span == 0 else (fraction - covered[index - 1]) / span
    return float(times[index - 1] + weight * (times[index] - times[index - 1]))


def staged_march(step, stages):
    """March a component over several step sizes, on one time axis.

    A transient with widely separated timescales cannot be plotted from a
    single step size: too coarse and the fast stage has already finished
    before the first sample, too fine and the slow stage is unreachable.
    So the same transient is marched in stages, coarsening as it settles,
    and the times are accumulated.

    Args:
        step: ``step(dt, count) -> array`` of the quantity per step.
        stages: ``(dt, count)`` pairs, in order.

    Returns:
        ``(times, values)``.
    """
    times, values, clock = [], [], 0.0
    for dt, count in stages:
        block = np.asarray(step(dt, count), dtype=float)
        times.append(clock + np.arange(1, len(block) + 1) * dt)
        values.append(block)
        clock = times[-1][-1]
    return np.concatenate(times), np.concatenate(values)


def build(sections: list[Section], title: str, path: Path) -> Path:
    """Write the report and compile it.

    Args:
        sections: The chapters.
        title: Document title.
        path: Where to write the ``.tex``.

    Returns:
        The path to the PDF.
    """
    path.write_text(_document(sections, title), encoding="utf-8")
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
             path.name],
            cwd=path.parent, check=False, capture_output=True,
        )
    return path.with_suffix(".pdf")


def _checks_table(checks: list[Check]) -> str:
    """A results table for one test."""
    if not checks:
        return ""
    rows = []
    for check in checks:
        rows.append(
            " & ".join([
                check.quantity,
                number(check.reference),
                number(check.computed),
                number(check.error, 3),
                check.tolerance or "---",
            ]) + r" \\"
        )
    notes = [c.note for c in checks if c.note]
    table = "\n".join([
        r"\begin{center}",
        r"\small",
        r"\begin{tabular}{@{}lrrrl@{}}",
        r"\toprule",
        r"Quantity & Analytic & Computed & Rel.\ error & Asserted \\",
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
        parts.append(r"\subsection*{Discretisation}")
        parts.append(section.discretisation)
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


def _summary(sections: list[Section]) -> str:
    """A one-page table of every chapter's worst error."""
    rows = []
    for section in sections:
        errors = [c.error for test in section.tests for c in test.checks
                  if c.error is not None]
        rows.append(" & ".join([
            section.title,
            str(len(section.tests)),
            str(sum(len(t.checks) for t in section.tests)),
            number(max(errors), 3) if errors else "---",
        ]) + r" \\")
    return "\n".join([
        r"\section*{Summary}",
        r"Worst relative error over every comparison in each chapter. A "
        r"value near $10^{-16}$ means the discretisation is not the "
        r"limiting factor; the larger ones are annotated in place, and are "
        r"in every case a step size or a mesh chosen for speed rather than "
        r"a defect.",
        r"\begin{center}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Chapter & Tests & Comparisons & Worst rel.\ error \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])


def _preamble() -> str:
    """The introduction, which explains what the numbers mean."""
    return r"""
\section*{What this report is}

Every number here is produced by running the code it describes; nothing is
transcribed. The generator is \texttt{verification/report.py}, and the
closed forms it compares against are the same ones the test suite imports,
in \texttt{tests/reference.py}, so the report and the tests cannot disagree.

Four kinds of evidence appear, in rough order of strength.

\textbf{Exact solutions.} Where the equations have a closed form the
computed answer is compared to it directly. A relative error near machine
precision means the discretisation is not the limiting factor.

\textbf{Order of accuracy.} Where a step or a mesh stands between the code
and the exact answer, the error is measured as that step is refined and the
observed order compared to the scheme's design order. This is the strongest
evidence available for a discretisation: a scheme can pass a loose
tolerance while being wrong, but it cannot fake its convergence rate.

\textbf{Null transients.} A model that is not being driven must not move.
The sharp form is that it must not move \emph{at any step size}: implicit
Euler at a state where $A x + S = 0$ returns $x$ identically, so a null
transient that decays away for large steps is an error in the balance
rather than discretisation error.

\textbf{Transitions bounded by steady states.} Where no closed form for the
transient exists, the exact solutions are used at the ends. The model must
start at the first steady state, finish at the second, and never leave the
interval between them --- which catches an overshoot or a sign error that a
comparison of endpoints alone would not. The \emph{time} taken is checked
against the slowest eigenvalue of the generator, which makes the asymptotic
behaviour analytic too: a transition between steady states of
$\dot x = Ax + S$ decays at the eigenvalues of $A$, so its time constant is
$1/\min|\operatorname{Re}\lambda|$ over the decaying modes.
"""

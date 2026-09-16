"""Generate the verification report.

    python verification/report.py [--no-pdf] [--checks FILE]

Runs the two verification suites with every comparison recorded, writes
``verification/report.tex`` from those records, and compiles
``verification/report.pdf``.  Exits nonzero if any recorded check failed,
if a chapter has no checks, or if pdflatex produced no PDF.
"""

# The script adds the repository root to the path before importing from
# it, so the imports are deliberately not all at the top.
# pylint: disable=wrong-import-position
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sections_mg import balance_section, kinetics_section  # noqa: E402
from sections_more import (  # noqa: E402
    chain_section,
    numerics_section,
    thermal_section,
)

from harness import (  # noqa: E402
    BUILD,
    Section,
    Test,
    compile_pdf,
    failures,
    load_checks,
    recorded,
    save,
    write,
)

# pylint: disable=import-error
from tests.reference import (  # noqa: E402
    BETA,
    GENERATION,
    SOURCE,
    critical_state,
    inhour,
    kinetics_exact,
    kinetics_matrix,
    march_kinetics,
    point_kinetics,
    relaxation_time,
    source_equilibrium,
    source_kinetics,
)

#: The suites whose recorded checks the report is built from.
SUITES = ("tests/test_verification.py", "tests/test_transitions.py")


def step_sizes(prefix: str) -> list[float]:
    """The step sizes a recorded family of checks was taken at.

    Args:
        prefix: Key prefix ending in ``dt=`` or ``cells=``.

    Returns:
        One value per recorded check, in recorded order.
    """
    return [float(check.key.rsplit("=", 1)[1]) for check in recorded(prefix)]


def computed(prefix: str) -> list[float]:
    """What was computed for a recorded family of checks."""
    return [check.computed for check in recorded(prefix)]


def run_suites(destination: Path) -> None:
    """Run the verification suites, recording every check.

    Args:
        destination: Where the suites write their JSON record.

    Raises:
        SystemExit: If the suites did not pass.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, DT_TOOLS_CHECKS=str(destination))
    print(f"running {' '.join(SUITES)}", flush=True)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *SUITES, "-q", "-p",
         "no:cacheprovider"],
        cwd=ROOT, env=environment, check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"the verification suites failed (pytest exit "
            f"{result.returncode}); the report is not built from a failing "
            f"suite"
        )


def point_kinetics_section() -> Section:
    """The point kinetics chapter."""
    equations = r"""
The neutron population $n$ and six delayed precursor concentrations $C_i$
obey
\begin{align}
  \frac{\mathrm{d}n}{\mathrm{d}t}
    &= \frac{\rho - \beta}{\Lambda}\, n
     + \sum_{i=1}^{6} \lambda_i C_i + S, \\
  \frac{\mathrm{d}C_i}{\mathrm{d}t}
    &= \frac{\beta_i}{\Lambda}\, n - \lambda_i C_i,
\end{align}
with $\beta = \sum_i \beta_i$ the total delayed fraction, $\Lambda$ the
prompt neutron generation time, $\lambda_i$ the precursor decay constants
and $S$ an external source. Written as one system,
$\dot{x} = A(\rho)\,x + s$ with
\begin{equation}
  A = \begin{pmatrix}
    (\rho-\beta)/\Lambda & \lambda_1 & \cdots & \lambda_6 \\
    \beta_1/\Lambda      & -\lambda_1 &        &            \\
    \vdots               &            & \ddots &            \\
    \beta_6/\Lambda      &            &        & -\lambda_6
  \end{pmatrix},
  \qquad s = (S, 0, \ldots, 0)^{\mathsf{T}} .
\end{equation}

Parameters throughout: $\beta = %.4f$, $\Lambda = %.0f\,\mu\mathrm{s}$,
U-235 thermal six-group $\beta_i/\beta$ and $\lambda_i$, and where a source
appears $S = %.2f$.
""" % (BETA, GENERATION * 1e6, SOURCE)

    discretisation = r"""
Implicit (backward) Euler, optionally in substeps:
\begin{equation}
  (I - \Delta t\, A)\, x^{n+1} = x^{n} + \Delta t\, s .
\end{equation}
Implicit because the prompt term $(\rho-\beta)/\Lambda \approx -1.5\times
10^{2}\,\mathrm{s}^{-1}$ per dollar makes the system stiff at any step a
plant model would use --- $\Delta t / \Lambda \approx 10^{3}$ at
$\Delta t = 50\,\mathrm{ms}$ --- so an explicit scheme would be pinned to
$\Lambda$ rather than to the physics.

Two consequences the tests below rely on. The scheme is unconditionally
stable, so $\Delta t$ may be chosen for accuracy alone; and its fixed point
is \emph{exactly} the fixed point of the differential equations, since
$A x + s = 0$ makes the update return $x$ for any $\Delta t$ whatsoever.
"""

    section = Section("Point kinetics", equations, discretisation)
    section.tests.append(_pke_null_transient())
    section.tests.append(_pke_source_equilibrium())
    section.tests.append(_pke_exact_transient())
    section.tests.append(_pke_order())
    section.tests.append(_pke_asymptotic())
    section.tests.append(_pke_transition())
    section.tests.append(_pke_ramp())
    return section


def _pke_null_transient() -> Test:
    """Null transient at both equilibria, across step sizes."""
    checks = recorded("pke/null/")
    dts = step_sizes("pke/null/critical/dt=")
    critical = computed("pke/null/critical/dt=")
    driven = computed("pke/null/source/dt=")
    bounds = [check.tolerance for check in recorded("pke/null/critical/dt=")]

    plt.figure()
    plt.loglog(dts, np.maximum(critical, 1e-17), "o-",
               label=r"measured, $\rho=0$")
    plt.loglog(dts, np.maximum(driven, 1e-17), "s-",
               label=r"measured, source-driven")
    plt.loglog(dts, bounds, "k--",
               label=r"$100\,\varepsilon\,\kappa(I-\Delta t A)$")
    plt.xlabel(r"$\Delta t$ (s)")
    plt.ylabel("relative drift after 200 steps")
    plt.legend()
    figure = save("pke_null")

    return Test(
        "Null transient",
        r"""Committed at an equilibrium and marched 200 steps with the
        reactivity held, the power must not move. Two equilibria are used:
        the critical state with no source, and the source-driven
        subcritical state at $\rho = -2\,\$$.

        The test is run across seven decades of step size, because the
        fixed point is exact for any $\Delta t$ --- a null transient that
        only holds for small steps indicates an error in the balance
        itself.""",
        expectation=r"""In exact arithmetic the drift is zero. In floating
        point it is bounded by roundoff in the linear solve, and the bound
        is the conditioning of $I - \Delta t A$. Since $A$ carries
        $1/\Lambda \approx 2\times10^{4}$ on its diagonal, that grows
        linearly in $\Delta t$, so the tolerance is written against
        $\kappa$ rather than chosen --- which is why the bound in the
        table differs from row to row.""",
        checks=checks,
        figure=figure,
        caption=r"""Null-transient drift against step size, for both
        equilibria, with the conditioning bound. The measured drift tracks
        $\kappa(I-\Delta t A)$ over seven decades, confirming it is
        roundoff in the solve and not a defect in the balance.""",
    )


def _pke_source_equilibrium() -> Test:
    """The source-driven equilibrium, which is independent of the group data."""
    return Test(
        "Source-driven equilibrium",
        r"""A subcritical reactor with a source sits at a finite power.
        Setting every derivative to zero gives
        $C_i = \beta_i n/(\lambda_i \Lambda)$, and substituting that into
        the neutron balance cancels the delayed term completely.""",
        expectation=r"""\begin{equation}
          \frac{\rho}{\Lambda} n + S = 0
          \quad\Longrightarrow\quad
          n_{\mathrm{eq}} = -\frac{S\Lambda}{\rho}
        \end{equation}
        which involves neither $\beta_i$ nor $\lambda_i$: the equilibrium
        power is independent of the entire delayed-group structure. That is
        what makes it worth testing against --- it cannot be satisfied by a
        model whose group data has been tuned.""",
        checks=recorded("pke/equilibrium/"),
    )


def _pke_exact_transient() -> Test:
    """The full transient against the matrix exponential."""
    rho, dt, total = 0.25 * BETA, 1e-3, 20.0
    trace = march_kinetics(point_kinetics().initialise(power=100.0), rho, dt,
                           int(total / dt))
    times = np.arange(1, len(trace) + 1) * dt
    exact = np.array([
        kinetics_exact(rho, critical_state(100.0), t)[0] for t in times[::200]
    ])

    plt.figure()
    plt.plot(times, trace, label="computed")
    plt.plot(times[::200], exact, "o", ms=3, label=r"exact, $e^{At}x_0$")
    omega = inhour(rho)
    asymptote = trace[-1] * np.exp(omega * (times - times[-1]))
    plt.plot(times, asymptote, "k--",
             label=rf"asymptotic, $\omega={omega:.4f}\,$s$^{{-1}}$")
    plt.xlabel("time (s)")
    plt.ylabel("power (W)")
    plt.legend()
    figure = save("pke_transient")

    return Test(
        "Exact transient",
        r"""With $\rho$ held constant the system is linear, so it has a
        closed-form solution for all time and not merely asymptotically:
        \begin{equation}
          x(t) = e^{At}\!\left(x_0 + A^{-1}s\right) - A^{-1}s ,
        \end{equation}
        evaluated by eigendecomposition of $A$. This is the analytic
        solution to machine precision, not another integrator.

        A step of $\rho = 0.25\,\$$ is applied to a critical reactor at
        $100\,\mathrm{W}$ and the power compared at four decades of
        elapsed time, so the prompt jump, the precursor turnover and the
        asymptotic growth are each covered. The last row adds a source, for
        which the closed form carries the $A^{-1}s$ terms.""",
        checks=recorded("pke/exact/"),
        figure=figure,
        caption=r"""Computed power against the matrix exponential over
        $20\,\mathrm{s}$, with the asymptotic exponential from the dominant
        inhour root. The transient leaves the asymptote near $t=0$ --- that
        is the prompt jump and the precursor build-up --- and joins it once
        the shortest-lived groups have turned over.""",
    )


def _pke_order() -> Test:
    """Order of accuracy in time."""
    checks = recorded("pke/order/")
    dts = step_sizes("pke/order/error/dt=")
    errors = computed("pke/order/error/dt=")
    slope = recorded("pke/order/slope/rho=0.1$")[0].computed

    plt.figure()
    plt.loglog(dts, errors, "o-", label=r"measured, $0.1\,\$$")
    reference = errors[0] * np.asarray(dts) / dts[0]
    plt.loglog(dts, reference, "k--", label=r"first order")
    plt.xlabel(r"$\Delta t$ (s)")
    plt.ylabel(r"relative error at $t=10\,$s")
    plt.legend()
    figure = save("pke_order")

    return Test(
        "Order of accuracy in time",
        r"""The error at $t = 10\,\mathrm{s}$ after a reactivity step, as
        the step is halved three times from $50\,\mathrm{ms}$, at four
        reactivities between $-0.5\,\$$ and $0.5\,\$$. Implicit Euler is
        first order, so each halving must halve the error.""",
        expectation=r"""$\|x_{\Delta t}(T) - x(T)\| = O(\Delta t)$, giving
        an error ratio of two per halving and a slope of one on log--log.
        Both are asserted: the ratio furthest from two over the study, and
        the least-squares slope, which two points that happen to line up
        cannot satisfy. The per-step errors are listed for the
        $0.1\,\$$ case, which is the one plotted.""",
        checks=checks,
        figure=figure,
        caption=r"Temporal convergence against the exact solution. The "
                rf"observed order is {slope:.3f} against a design order "
                r"of one.",
    )


def _pke_asymptotic() -> Test:
    """The inhour equation, and how long the asymptote takes to establish."""
    return Test(
        "Asymptotic rate (inhour equation)",
        r"""At constant reactivity the power eventually grows or decays as
        a single exponential $e^{\omega t}$, where $\omega$ is the dominant
        root of the inhour equation
        \begin{equation}
          \rho = \omega \Lambda
               + \sum_{i=1}^{6} \frac{\beta_i\,\omega}{\omega + \lambda_i} .
        \end{equation}
        Equivalently $\omega$ is the largest real eigenvalue of $A(\rho)$,
        which is how it is evaluated here.

        The rate is measured by regression on $\log n$ over the last
        quarter of the march, once the short-lived precursor groups have
        turned over. The window is set by how long that takes --- several
        precursor lifetimes for a negative insertion, a few seconds for a
        large positive one --- and the step is then chosen so that the
        scheme's own bias on the rate, $\omega\Delta t/2$, stays inside the
        tolerance. Also reported is how long the local rate takes to come
        within one percent of the asymptote, which is the time the
        asymptotic description becomes valid at all.""",
        checks=recorded("pke/inhour/"),
    )


def _pke_transition() -> Test:
    """Between two source-driven steady states."""
    first, second = -1.0 * BETA, -3.0 * BETA
    dt, steps = 0.05, 40_000
    trace = march_kinetics(source_kinetics(first), second, dt, steps)
    times = np.arange(1, steps + 1) * dt
    start, end = source_equilibrium(first), source_equilibrium(second)
    tau = relaxation_time(kinetics_matrix(second))
    residual = np.abs(trace - end)

    case = "pke/transition/-1.0$:-3.0$/"
    measured_rate = recorded(case + "tail-rate")[0].computed
    transition = recorded(case + "crossing")[0].computed

    _, axes = plt.subplots(2, 1, figsize=(6.2, 4.4), sharex=True,
                           height_ratios=[1, 1])
    axes[0].plot(times, trace, label="computed")
    axes[0].axhline(start, color="0.4", ls=":",
                    label=r"$n_{\mathrm{eq}}(\rho_1)$")
    axes[0].axhline(end, color="k", ls="--",
                    label=r"$n_{\mathrm{eq}}(\rho_2)$")
    level = trace[0] + (end - trace[0]) * (1.0 - 1.0 / np.e)
    axes[0].plot([transition], [level], "ro", ms=5,
                 label=rf"$1-1/e$ at {transition:.1f} s")
    axes[0].set_ylabel("power (W)")
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].semilogy(times, residual, label=r"$|n(t)-n_\infty|$")
    anchor = int(np.argmax(times > 3.0 * tau))
    axes[1].semilogy(
        times, residual[anchor] * np.exp(-(times - times[anchor]) / tau),
        "k--", label=rf"$e^{{-t/\tau}}$, $\tau={tau:.1f}$ s",
    )
    axes[1].set_ylim(1e-9 * end, 2.0 * residual.max())
    axes[1].set_ylabel("residual (W)")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    axes[0].set_xlim(0, 400)
    figure = save("pke_transition")

    return Test(
        "Transition between steady states",
        r"""The reactivity is stepped between two source-driven states,
        three ways: $-1\,\$ \to -3\,\$$, back again, and
        $-0.5\,\$ \to -9\,\$$. Both ends of each have the closed form
        $-S\Lambda/\rho$, so the transient needs no exact solution of its
        own to be checked: it must begin at the first, end at the second,
        and stay inside them.""",
        expectation=r"""The approach is a sum of the seven modes of
        $A(\rho_2)$. The bulk of the excursion is carried by the fast ones,
        so the $1-1/e$ time is short; the \emph{final} approach is governed
        by the slowest, giving
        \begin{equation}
          |n(t) - n_\infty| \sim e^{-t/\tau},
          \qquad \tau = 1 \big/ \min|\operatorname{Re}\lambda| ,
        \end{equation}
        and it is that rate which is asserted.""",
        checks=recorded("pke/transition/"),
        figure=figure,
        caption=r"""Transition between two source-driven equilibria,
        $-1\,\$ \to -3\,\$$. \emph{Top}: the power, bounded by both steady
        states, with the $1-1/e$ crossing at $%0.1f\,$s. \emph{Bottom}: the
        residual on a log axis, against the slowest eigenvalue's
        exponential. The measured tail rate is $%0.5f\,$s$^{-1}$ against an
        analytic $%0.5f\,$s$^{-1}$.""" % (transition, measured_rate,
                                          1.0 / tau),
    )


def _pke_ramp() -> Test:
    """A ramp out and back, which must close."""
    start, turn = -3.0 * BETA, -1.0 * BETA
    dt, ramp, hold = 0.05, 4_000, 40_000
    schedule = np.concatenate([
        np.linspace(start, turn, ramp), np.full(hold, turn),
        np.linspace(turn, start, ramp), np.full(hold, start),
    ])
    trace = march_kinetics(source_kinetics(start), schedule, dt)
    times = np.arange(1, len(trace) + 1) * dt
    low, high = source_equilibrium(start), source_equilibrium(turn)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.2, 4.0),
                             height_ratios=[1, 2])
    axes[0].plot(times, schedule / BETA, color="0.3")
    axes[0].set_ylabel(r"$\rho$ (\$)")
    axes[1].plot(times, trace)
    axes[1].axhline(low, color="k", ls="--")
    axes[1].axhline(high, color="0.4", ls=":")
    axes[1].set_ylabel("power (W)")
    axes[1].set_xlabel("time (s)")
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("pke_ramp")
    plt.close(fig)

    return Test(
        "Ramp out and back",
        r"""A linear ramp from $-3\,\$$ to $-1\,\$$ over
        $200\,\mathrm{s}$, a $2000\,\mathrm{s}$ hold, a linear ramp back,
        and a second hold. The precursors lag both ramps, so the holds are
        what the state needs in order to catch up.""",
        expectation=r"""Having caught up it must be the state it started
        from. Any accumulated error --- a hysteresis, a leak in the
        precursor inventory --- shows up as a round trip that does not
        close, which no single-direction test would reveal.""",
        checks=recorded("pke/ramp/"),
        figure=figure,
        caption=r"""Reactivity schedule and the power response. Both holds
        arrive at the closed-form equilibrium for their reactivity, and the
        return closes on the starting state.""",
    )


def system_section() -> Section:
    """Kinetics closed by a feedback, whose steady state is analytic."""
    equations = r"""
Closing the kinetics with a linear feedback,
\begin{equation}
  \rho_{\mathrm{total}} = \rho_{\mathrm{ext}}
    + \alpha\,(P - P_{\mathrm{ref}}) ,
\end{equation}
leaves the reactor steady only where $\rho_{\mathrm{total}} = 0$, so
\begin{equation}
  P_\infty = P_{\mathrm{ref}}
    - \frac{\rho_{\mathrm{ext}}}{\alpha} ,
\end{equation}
which contains neither $\Lambda$ nor $\beta_i$ nor $\lambda_i$. The
feedback picks the power; the kinetics only decide how long it takes to get
there.

Parameters: $\alpha = -10^{-9}\,$/W, $P_{\mathrm{ref}} = 100\,$kW, and
$\rho_{\mathrm{ext}}$ as tabulated. Three components in one loop ---
kinetics, feedback, and the sum that closes it --- solved as a coupled
group at each step.
"""
    discretisation = r"""
Implicit Euler on the kinetics, with the loop converged by Gauss--Seidel
at every step. Taken at $\Delta t = 5\,$s, far too coarse to resolve the
approach and costing nothing here, because the fixed point of implicit
Euler is exactly the fixed point of the equations. The march runs until the
power stops moving rather than for a fixed number of steps: the restoring
force near the fixed point is $\alpha P$, so a case that lands at a lower
power takes proportionally longer to get there.
"""
    section = Section("Closed loop (system level)", equations,
                      discretisation)
    section.tests.append(Test(
        "Feedback-determined steady state",
        r"""The strongest benchmark in the set, because the answer does not
        depend on the kinetics parameters at all: a model tuned to
        reproduce a transient cannot be tuned to satisfy this. Steady also
        means critical, so $\rho_{\mathrm{total}}$ is checked at the same
        state --- the two together say the loop found the root rather than
        merely stopped moving.""",
        checks=recorded("system/feedback/"),
    ))
    return section


def build_sections() -> list[Section]:
    """Every chapter of the report, in order."""
    return [point_kinetics_section(), balance_section(), kinetics_section(),
            thermal_section(), chain_section(), numerics_section(),
            system_section()]


def _parse(argv) -> argparse.Namespace:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-pdf", action="store_true",
        help="stop after writing report.tex, for a run without TeX",
    )
    parser.add_argument(
        "--checks", type=Path, default=None,
        help="use an existing checks file instead of running the suites",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Build the report.

    Args:
        argv: Command line, or None for ``sys.argv``.

    Returns:
        The exit status: nonzero if a check failed, a chapter has no
        checks, or no PDF was produced.
    """
    args = _parse(argv)
    checks_file = args.checks or BUILD / "checks.json"
    if args.checks is None:
        run_suites(checks_file)
    loaded = load_checks(checks_file)
    print(f"loaded {len(loaded)} recorded checks from {checks_file}")

    sections = build_sections()
    path = write(sections, "dt\\_tools verification report",
                 Path(__file__).parent / "report.tex")
    print(f"wrote {path}")

    status = 0
    empty = [section.title for section in sections if not section.checks]
    if empty:
        print(f"chapters with no checks: {', '.join(empty)}")
        status = 1
    lost = failures(sections)
    if lost:
        for check in lost:
            print(f"FAILED {check.summary}")
        status = 1

    if args.no_pdf:
        return status
    pdf = compile_pdf(path)
    if not pdf.exists():
        print("pdflatex did not produce a PDF")
        return 1
    print(f"built {pdf} ({pdf.stat().st_size // 1024} kB)")
    return status


if __name__ == "__main__":
    sys.exit(main())

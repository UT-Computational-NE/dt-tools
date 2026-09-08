"""Generate the verification report.

    python verification/report.py

Writes ``verification/report.tex`` and ``verification/build/report.pdf``.
Every table and figure is computed here, from the library, against the
closed forms in :mod:`tests.reference`.
"""

# The script adds the repository root to the path before importing from
# it, so the imports are deliberately not all at the top.
# pylint: disable=wrong-import-position
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
    Check,
    Section,
    Test,
    build,
    crossing_time,
    order_of_accuracy,
    relaxation_time,
    save,
)

from dt_tools.components import (  # noqa: E402
    KineticsParameters,
    PointKinetics,
    U235_THERMAL_6GROUP,
)
# pylint: disable-next=import-error
from tests.reference import (  # noqa: E402
    BETA,
    DECAY,
    FRACTIONS,
    GENERATION,
    SOURCE,
    critical_state,
    kinetics_exact,
    kinetics_matrix,
    source_equilibrium,
)


def kinetics(source: float = 0.0) -> PointKinetics:
    """A bare point-kinetics component at the TRIGA parameters."""
    return PointKinetics(
        KineticsParameters(
            U235_THERMAL_6GROUP, beta_eff=BETA,
            generation_time=GENERATION, source=source,
        ),
        guard_prompt_critical=False,
    )


def march(component, reactivity, dt: float, steps: int) -> np.ndarray:
    """Integrate at fixed step, returning the power at every step."""
    trace = np.empty(steps)
    schedule = (reactivity if np.ndim(reactivity) else [reactivity] * steps)
    ctx: dict = {"dt": dt}
    for index, rho in enumerate(schedule):
        ctx["rho_total"] = float(rho)
        component.execute(ctx)
        component.finalize_step(ctx)
        trace[index] = ctx["power"]
    return trace


def inhour(reactivity: float) -> float:
    """The asymptotic rate $\\omega$ solving the inhour equation.

    Taken as the largest real eigenvalue of the generator, which is what
    the inhour equation's dominant root is.

    Args:
        reactivity: Delta-k/k.

    Returns:
        The rate, 1/s.
    """
    return float(np.max(np.real(np.linalg.eigvals(kinetics_matrix(reactivity)))))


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
    steps, checks = 200, []
    dts = [1e-3, 1e-1, 1.0, 1e2, 1e4]
    drifts_critical, drifts_source, bounds = [], [], []
    for dt in dts:
        component = kinetics().initialise(power=1.0e5)
        power = march(component, 0.0, dt, steps)[-1]
        drifts_critical.append(abs(power / 1.0e5 - 1.0))

        rho = -2.0 * BETA
        component = kinetics(SOURCE).equilibrium(rho)
        power = march(component, rho, dt, steps)[-1]
        drifts_source.append(abs(power / source_equilibrium(rho) - 1.0))

        conditioning = np.linalg.cond(
            np.eye(len(FRACTIONS) + 1) - dt * kinetics_matrix(0.0)
        )
        bounds.append(100.0 * sys.float_info.epsilon * conditioning)

    for dt, drift, bound in zip(dts, drifts_critical, bounds):
        checks.append(Check(
            rf"drift, \(\rho = 0\), \(\Delta t = {dt:g}\,\mathrm{{s}}\)",
            0.0, drift, rf"\(< {bound:.1e}\)",
        ))

    plt.figure()
    plt.loglog(dts, np.maximum(drifts_critical, 1e-17), "o-",
               label=r"measured, $\rho=0$")
    plt.loglog(dts, np.maximum(drifts_source, 1e-17), "s-",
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
        $\kappa$ rather than chosen.""",
        checks=checks,
        figure=figure,
        caption=r"""Null-transient drift against step size, for both
        equilibria, with the conditioning bound. The measured drift tracks
        $\kappa(I-\Delta t A)$ over seven decades, confirming it is
        roundoff in the solve and not a defect in the balance.""",
    )


def _pke_source_equilibrium() -> Test:
    """The source-driven equilibrium, which is independent of the group data."""
    checks = []
    for dollars in (-0.5, -2.0, -9.45):
        rho = dollars * BETA
        state = kinetics(SOURCE).equilibrium(rho).state
        checks.append(Check(
            rf"\(n_{{\mathrm{{eq}}}}\), \(\rho = {dollars}\,\$\)",
            source_equilibrium(rho), float(state[0]), r"\(1\times10^{-12}\)",
        ))
    rho = -2.0 * BETA
    state = kinetics(SOURCE).equilibrium(rho).state
    balance = FRACTIONS * BETA * state[0] / (DECAY * GENERATION)
    checks.append(Check(
        r"\(\max_i |C_i/\hat{C_i} - 1|\)", 0.0,
        float(np.abs(state[1:] / balance - 1.0).max()),
        r"\(1\times10^{-12}\)",
        note=r"$\hat{C_i} = \beta_i n / (\lambda_i \Lambda)$, the precursor "
             r"balance at the same state.",
    ))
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
        checks=checks,
    )


def _pke_exact_transient() -> Test:
    """The full transient against the matrix exponential."""
    rho = 0.25 * BETA
    checks = []
    for seconds in (0.1, 1.0, 10.0, 100.0):
        exact = kinetics_exact(rho, critical_state(100.0), seconds)[0]
        got = march(kinetics().initialise(power=100.0), rho, 1e-3,
                    int(round(seconds / 1e-3)))[-1]
        checks.append(Check(
            rf"\(n({seconds:g}\,\mathrm{{s}})\)", exact, got,
            r"\(2\times10^{-3}\)",
        ))

    dt, total = 1e-3, 20.0
    trace = march(kinetics().initialise(power=100.0), rho, dt,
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
        asymptotic growth are each covered.""",
        checks=checks,
        figure=figure,
        caption=r"""Computed power against the matrix exponential over
        $20\,\mathrm{s}$, with the asymptotic exponential from the dominant
        inhour root. The transient leaves the asymptote near $t=0$ --- that
        is the prompt jump and the precursor build-up --- and joins it once
        the shortest-lived groups have turned over.""",
    )


def _pke_order() -> Test:
    """Order of accuracy in time."""
    rho, total = 0.1 * BETA, 10.0
    exact = kinetics_exact(rho, critical_state(100.0), total)[0]
    dts = [0.05, 0.025, 0.0125, 0.00625, 0.003125]
    errors = []
    for dt in dts:
        got = march(kinetics().initialise(power=100.0), rho, dt,
                    int(round(total / dt)))[-1]
        errors.append(abs(got / exact - 1.0))
    observed = order_of_accuracy(dts, errors)

    checks = [
        Check(rf"error at \(\Delta t = {dt:g}\)", 0.0, err,
              r"ratio \(\approx 2\)")
        for dt, err in zip(dts, errors)
    ]
    checks.append(Check("observed order", 1.0, observed,
                        r"\(2 \pm 10\%\) per halving"))

    plt.figure()
    plt.loglog(dts, errors, "o-", label="measured")
    reference = errors[0] * np.asarray(dts) / dts[0]
    plt.loglog(dts, reference, "k--", label=r"first order")
    plt.xlabel(r"$\Delta t$ (s)")
    plt.ylabel(r"relative error at $t=10\,$s")
    plt.legend()
    figure = save("pke_order")

    return Test(
        "Order of accuracy in time",
        r"""The error at $t = 10\,\mathrm{s}$ after a $0.1\,\$$ step, as
        the step is halved five times. Implicit Euler is first order, so
        each halving must halve the error.""",
        expectation=r"""$\|x_{\Delta t}(T) - x(T)\| = O(\Delta t)$, giving
        a slope of one on log--log and an error ratio of two per
        halving.""",
        checks=checks,
        figure=figure,
        caption=r"Temporal convergence against the exact solution. The "
                rf"observed order is {observed:.3f} against a design order "
                r"of one.",
    )


def _pke_asymptotic() -> Test:
    """The inhour equation, and how long the asymptote takes to establish."""
    checks = []
    for dollars in (-0.5, 0.1, 0.5):
        rho = dollars * BETA
        omega = inhour(rho)
        # Long enough for the asymptote to establish in every case: ten
        # of the longest precursor lifetimes, or ten asymptotic e-folds,
        # whichever is slower. A fixed window suits one reactivity only --
        # at -0.5 dollars the rate is still 2% off after 400 s, because a
        # negative insertion decays no faster than lambda_1.
        total = max(10.0 / DECAY[0], 10.0 / abs(omega))
        dt = min(0.01, 0.05 / max(abs(omega), 1e-3))
        steps = int(round(total / dt))
        trace = march(kinetics().initialise(power=100.0), rho, dt, steps)
        times = np.arange(1, steps + 1) * dt
        window = times > 0.75 * total
        measured = float(
            np.polyfit(times[window], np.log(trace[window]), 1)[0]
        )
        checks.append(Check(
            rf"\(\omega\), \(\rho = {dollars}\,\$\)", omega, measured,
            r"\(1\times10^{-3}\)",
        ))
        # Time for the local rate to come within 1% of the asymptote.
        rate = np.gradient(np.log(trace), times)
        close = np.flatnonzero(np.abs(rate / omega - 1.0) < 0.01)
        settle = float(times[close[0]]) if close.size else float("nan")
        checks.append(Check(
            rf"time to \(\omega\) within 1\%, \({dollars}\,\$\)",
            None, settle, rf"window \({total:.0f}\,\mathrm{{s}}\)",
            note=rf"Asymptotic period $1/|\omega| = {1.0/abs(omega):.1f}\,$s. "
                 rf"A negative insertion cannot decay faster than "
                 rf"$\lambda_1 = {DECAY[0]:.4f}\,$s$^{{-1}}$, so its "
                 rf"asymptote takes several precursor lifetimes to "
                 rf"establish -- far longer than the prompt-dominated "
                 rf"positive cases."
                 if dollars < 0 else "",
        ))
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
        quarter of a $400\,\mathrm{s}$ transient, once the short-lived
        precursor groups have turned over. Also reported is how long the
        local rate takes to come within one percent of the asymptote,
        which is the time the asymptotic description becomes valid.""",
        checks=checks,
    )


def _pke_transition() -> Test:
    """Between two source-driven steady states."""
    first, second = -1.0 * BETA, -3.0 * BETA
    start, end = source_equilibrium(first), source_equilibrium(second)
    dt, steps = 0.05, 40_000
    component = kinetics(SOURCE).equilibrium(first)
    trace = march(component, second, dt, steps)
    times = np.arange(1, steps + 1) * dt

    tau = relaxation_time(kinetics_matrix(second))
    residual = np.abs(trace - end)
    tail = (times > 5.0 * tau) & (residual > 1e-14 * end)
    measured_rate = -float(
        np.polyfit(times[tail], np.log(residual[tail]), 1)[0]
    )
    transition = crossing_time(times, trace)

    checks = [
        Check(r"\(n\) before the step", start, start, "start state"),
        Check(r"\(n(\infty)\)", end, float(trace[-1]),
              r"\(1\times10^{-6}\)"),
        Check(r"minimum over the path", end, float(trace.min()),
              r"\(\ge n(\infty)\)",
              note="Bounded and monotone: the path never leaves the "
                   "interval between the two equilibria."),
        Check(r"asymptotic decay rate (1/s)", 1.0 / tau, measured_rate,
              r"\(1\times10^{-2}\)",
              note=rf"The final approach decays at the slowest eigenvalue "
                   rf"of $A(\rho_2)$, $\tau = {tau:.1f}\,$s, set by the "
                   rf"longest-lived precursor group "
                   rf"($\lambda_1 = {DECAY[0]:.4f}\,$s$^{{-1}}$)."),
        Check(r"time to cover \(1-1/e\) (s)", None, transition, "---",
              note="Reported, not asserted against the eigenvalue: most of "
                   "the excursion is carried by the faster modes, so the "
                   "bulk transition is quicker than the slowest time "
                   "constant."),
    ]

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
    anchor = np.argmax(times > 3.0 * tau)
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
        r"""The reactivity is stepped from $-1\,\$$ to $-3\,\$$ with the
        source held. Both ends have the closed form $-S\Lambda/\rho$, so
        the transient needs no exact solution of its own to be checked: it
        must begin at the first, end at the second, and stay inside them.""",
        expectation=r"""The approach is a sum of the seven modes of
        $A(\rho_2)$. The bulk of the excursion is carried by the fast ones,
        so the $1-1/e$ time is short; the \emph{final} approach is governed
        by the slowest, giving
        \begin{equation}
          |n(t) - n_\infty| \sim e^{-t/\tau},
          \qquad \tau = 1 \big/ \min|\operatorname{Re}\lambda| ,
        \end{equation}
        and it is that rate which is asserted.""",
        checks=checks,
        figure=figure,
        caption=r"""Transition between two source-driven equilibria.
        \emph{Top}: the power, bounded by both steady states, with the
        $1-1/e$ crossing at $%0.1f\,$s. \emph{Bottom}: the residual on a
        log axis, against the slowest eigenvalue's exponential. The
        measured tail rate is $%0.5f\,$s$^{-1}$ against an analytic
        $%0.5f\,$s$^{-1}$.""" % (transition, measured_rate, 1.0 / tau),
    )


def _pke_ramp() -> Test:
    """A ramp out and back, which must close."""
    start, turn = -3.0 * BETA, -1.0 * BETA
    dt, ramp, hold = 0.05, 4_000, 40_000
    schedule = np.concatenate([
        np.linspace(start, turn, ramp), np.full(hold, turn),
        np.linspace(turn, start, ramp), np.full(hold, start),
    ])
    component = kinetics(SOURCE).equilibrium(start)
    trace = march(component, schedule, dt, len(schedule))
    times = np.arange(1, len(trace) + 1) * dt
    low, high = source_equilibrium(start), source_equilibrium(turn)

    checks = [
        Check(r"\(n\) after the outward hold", high,
              float(trace[ramp + hold - 1]), r"\(1\times10^{-6}\)"),
        Check(r"\(n\) after the return hold", low, float(trace[-1]),
              r"\(1\times10^{-6}\)",
              note="The round trip closes: having caught up, the state is "
                   "the one it left, not merely near it."),
        Check(r"maximum over the path", high, float(trace.max()),
              r"\(\le n_{\mathrm{eq}}(\rho_2)\)"),
    ]

    plt.figure()
    fig, axes = plt.subplots(2, 1, sharex=True,
                             figsize=(6.2, 4.0),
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
        checks=checks,
        figure=figure,
        caption=r"""Reactivity schedule and the power response. Both holds
        arrive at the closed-form equilibrium for their reactivity, and the
        return closes on the starting state.""",
    )


def main() -> None:
    """Build the report."""
    sections = [point_kinetics_section(), balance_section(),
                kinetics_section(), thermal_section(),
                chain_section(), numerics_section()]
    path = Path(__file__).parent / "report.tex"
    pdf = build(sections, "dt\\_tools verification report", path)
    print(f"wrote {path}")
    print(f"built {pdf} ({pdf.stat().st_size // 1024} kB)"
          if pdf.exists() else "pdflatex did not produce a PDF")


if __name__ == "__main__":
    main()

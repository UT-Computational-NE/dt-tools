"""Generate the verification report.

    python verification/report.py [--no-pdf] [--checks FILE]

Runs the five verification suites with every comparison recorded, writes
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

from sections_components import (  # noqa: E402
    kalman_section,
    surrogate_section,
    xsset_section,
)
from sections_mg import (  # noqa: E402
    balance_section,
    kinetics_section,
    two_group_section,
)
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
    precursor_balance,
    relaxation_time,
    source_equilibrium,
    source_kinetics,
    staged_march,
)
from tests.reference.system import (  # noqa: E402
    THERMAL_POWER_REF,
    THERMAL_REFERENCE_TEMP,
    thermal_loop_twin,
    thermal_steady_power,
)

#: The suites whose recorded checks the report is built from.
SUITES = (
    "tests/test_verification.py",
    "tests/test_transitions.py",
    "tests/test_component_verification.py",
    "tests/test_thermal_verification.py",
    "tests/test_system_verification.py",
)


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

    discretization = r"""
The exact flow at the step's reactivity, by eigendecomposition of $A$:
\begin{equation}
  x^{n+1} = e^{\Delta t A} x^{n} + \Delta t\, \varphi(\Delta t A)\, s ,
  \qquad \varphi(z) = \frac{e^{z} - 1}{z} .
\end{equation}
With $\rho$ held across the step this is the solution of the differential
equations, not an approximation to it, at any $\Delta t$ and on either side
of prompt critical. The prompt term $(\rho-\beta)/\Lambda$ is stiff ---
$\Delta t/\Lambda \approx 10^{3}$ at $\Delta t = 50\,\mathrm{ms}$ --- but
stiffness costs an exponential nothing.

Two consequences the tests below rely on. There is no step error, so the
answer at a time is the same in one step or a thousand; and a fixed point of
the differential equations is a fixed point of every step, since $A x + s =
0$ makes the update return $x$. What a step cannot do is follow feedback
inside itself, since $\rho$ is constant across it; that limit belongs to the
coupling, and \texttt{step\_limit} enforces it, not this chapter.
"""

    section = Section("Point kinetics", equations, discretization)
    section.tests.append(_pke_null_transient())
    section.tests.append(_pke_source_equilibrium())
    section.tests.append(_pke_exact_transient())
    section.tests.append(_pke_step())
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
               label=r"$10\,\varepsilon\,\kappa(V)(N + \|A\|N\Delta t)$")
    plt.xlabel(r"$\Delta t$ (s)")
    plt.ylabel("relative drift after 200 steps")
    plt.legend()
    figure = save("pke_null")

    return Test(
        "Null transient",
        r"""Committed at an equilibrium and marched 200 steps with the
        reactivity held, the power must not move. Two equilibria are used:
        the critical state with no source, and the source-driven
        subcritical state at $\rho = -2\beta$.

        The test is run across seven decades of step size, because the
        fixed point is exact for any $\Delta t$ --- a null transient that
        only holds for small steps indicates an error in the balance
        itself.""",
        expectation=r"""In exact arithmetic the drift is zero. In floating
        point it is bounded by roundoff in the linear solve, and the bound
        is set by the eigenvectors $V$ of $A$: each step adds roundoff of
        order $\varepsilon\,\kappa(V)$, and at critical the zero eigenvalue
        is zero only to $\varepsilon\,\|A\|\,\kappa(V)$ (Bauer--Fike), a
        drift that grows with elapsed time. So the tolerance over $N$ steps
        is $10\,\varepsilon\,\kappa(V)(N + \|A\|N\Delta t)$ at critical and
        $10\,\varepsilon\,\kappa(V)\,N$ below it, where every eigenvalue is
        negative. It is written against the conditioning rather than chosen
        --- which is why the critical bound in the table grows with
        $\Delta t$, while the source-driven one is the same in every row.""",
        checks=checks,
        figure=figure,
        caption=r"""Null-transient drift against step size, for both
        equilibria, with the roundoff bound. The critical drift grows with
        elapsed time, as the roundoff in its zero eigenvalue predicts; the
        source-driven state, with no zero eigenvalue, stays at roundoff.""",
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

        A step of $\rho = 0.25\beta$ is applied to a critical reactor at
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


def _pke_step() -> Test:
    """No step error, below and above prompt critical."""
    checks = recorded("pke/step/")
    dts = step_sizes("pke/step/error/dt=")
    errors = computed("pke/step/error/dt=")

    plt.figure()
    plt.loglog(dts, np.maximum(errors, 1e-17), "o-",
               label=r"measured, $\rho = 2\beta$")
    plt.loglog(dts, np.full(len(dts), 1e-9), "k--", label="tolerance")
    plt.xlabel(r"$\Delta t$ (s)")
    plt.ylabel(r"relative error at $t=50\,$ms")
    plt.legend()
    figure = save("pke_step")

    return Test(
        "No step error",
        r"""The power at a fixed time after a reactivity step, reached in
        1, 10, 100 and 1000 steps, against the exact solution. Four
        reactivities between $-0.5\beta$ and $0.5\beta$ are measured at
        $t = 10\,\mathrm{s}$, and $1.5\beta$ and $2\beta$, above prompt
        critical, at $t = 50\,\mathrm{ms}$, where the power e-folds every
        7 to 13 ms.""",
        expectation=r"""The exact flow composes, $e^{(t_1+t_2)A} =
        e^{t_1 A} e^{t_2 A}$, so the step count changes only the roundoff:
        the worst error over the study must sit at roundoff, here under
        $10^{-9}$, at every reactivity. The per-step errors are listed for
        the $\rho = 2\beta$ case, which is the one plotted.""",
        checks=checks,
        figure=figure,
        caption=r"Error against step size at $\rho = 2\beta$. Flat, at "
                r"roundoff: there is no order of accuracy to measure.",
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
        large positive one, tens of milliseconds above prompt critical at
        $1.5\beta$ and $2\beta$. The step only samples the trace; being exact,
        it adds no bias to the rate. Also reported is how long the local rate takes to come
        within one percent of the asymptote, which is the time the
        asymptotic description becomes valid at all.""",
        checks=recorded("pke/inhour/"),
    )


def _pke_transition() -> Test:
    """Between two source-driven equilibria, against the exact path."""
    first, second = -1.0 * BETA, -3.0 * BETA
    stages = ((1e-5, 1_000), (1e-3, 1_000), (0.05, 40_000))
    component = source_kinetics(first)
    times, trace = staged_march(
        lambda dt, count: march_kinetics(component, second, dt, count),
        stages,
    )
    start, end = source_equilibrium(first), source_equilibrium(second)
    initial = np.concatenate([[start], precursor_balance(start)])
    tau = relaxation_time(kinetics_matrix(second))
    residual = np.abs(trace - end)

    sampled = np.logspace(np.log10(times[0]), np.log10(times[-1]), 18)
    exact = np.array([
        kinetics_exact(second, initial, float(t), source=SOURCE)[0]
        for t in sampled
    ])

    case = "pke/transition/-1.0$:-3.0$/"
    measured_rate = recorded(case + "tail-rate")[0].computed
    transition = recorded(case + "crossing")[0].computed
    prompt = GENERATION / (BETA - second)

    _, axes = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True,
                           height_ratios=[1, 1], constrained_layout=True)
    axes[0].semilogx(times, trace, label="computed")
    axes[0].semilogx(sampled, exact, "o", ms=3.5, mfc="none",
                     color="tab:red", label=r"exact, $e^{At}$")
    axes[0].axhline(start, color="0.4", ls=":",
                    label=r"$n_{\mathrm{eq}}(\rho_1)$")
    axes[0].axhline(end, color="k", ls="--",
                    label=r"$n_{\mathrm{eq}}(\rho_2)$")
    axes[0].axvline(prompt, color="tab:green", lw=0.9, ls="-.")
    axes[0].annotate(
        rf"prompt jump, $\Lambda/(\beta-\rho_2) = {prompt * 1e3:.2f}\,$ms",
        xy=(prompt, 0.55), xycoords=("data", "axes fraction"),
        fontsize=7, xytext=(5, 0), textcoords="offset points",
        color="tab:green", va="center",
        bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.0},
    )
    level = trace[0] + (end - trace[0]) * (1.0 - 1.0 / np.e)
    axes[0].plot([transition], [level], "s", color="tab:blue", ms=5,
                 label=rf"$1-1/e$ at {transition * 1e3:.2f} ms")
    axes[0].set_ylabel("power (W)")
    axes[0].legend(fontsize=7, ncol=2, loc="lower left")

    axes[1].loglog(times, residual, label=r"$|n(t)-n_\infty|$")
    anchor = int(np.argmax(times > 3.0 * tau))
    # Only over the window it is fitted on: on a logarithmic time axis an
    # exponential drawn from t = 0 is a flat line across four decades and
    # says nothing.
    tail = times >= 0.25 * tau
    axes[1].loglog(
        times[tail],
        residual[anchor] * np.exp(-(times[tail] - times[anchor]) / tau),
        "k--", label=rf"$e^{{-t/\tau}}$, $\tau={tau:.1f}$ s",
    )
    axes[1].set_ylim(1e-9 * end, 2.0 * residual.max())
    axes[1].set_ylabel("residual (W)")
    axes[1].set_xlabel("time (s), logarithmic")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("pke_transition")

    return Test(
        "Transition between source-driven equilibria",
        r"""The reactivity is stepped between two source-driven states,
        three ways: $-\beta \to -3\beta$, back again, and
        $-0.5\beta \to -9\beta$. Both ends have the closed form
        $-S\Lambda/\rho$, so the path is bounded by them --- it must begin
        at the first, end at the second, and stay inside.

        After the step the reactivity is constant, so the system is linear
        and the \emph{whole} path is closed-form as well. The marched trace
        is compared to $e^{At}(x_0 + A^{-1}s) - A^{-1}s$ pointwise at five
        elapsed times per case, from inside the prompt jump to the delayed
        approach. The transient is marched in three stages ---
        $10\,\mu$s, $1\,$ms, $50\,$ms --- on one time axis, because the
        prompt jump is milliseconds and the approach is hundreds of
        seconds.""",
        expectation=r"""The approach is a sum of the seven modes of
        $A(\rho_2)$. Each step is the exact flow, so the pointwise bound
        is roundoff, $10^{-9}$, even inside the prompt jump; the stages
        only sample the path. The bulk of the excursion is carried by
        the fast modes, so the $1-1/e$ time is milliseconds, and it is
        asserted against the root of
        $[n(t)-n_1]/(n_2-n_1) = 1-1/e$ on the exact solution. The
        \emph{final} approach is governed by the slowest mode,
        \begin{equation}
          |n(t) - n_\infty| \sim e^{-t/\tau},
          \qquad \tau = 1 \big/ \min|\operatorname{Re}\lambda| ,
        \end{equation}
        and that rate is asserted too.""",
        checks=recorded("pke/transition/"),
        figure=figure,
        caption=r"""Transition between two source-driven equilibria,
        $-\beta \to -3\beta$, on a logarithmic time axis so that the
        $%.2f\,$ms prompt jump and the $%.0f\,$s delayed approach are both
        visible. \emph{Top}: the power with the exact solution overlaid as
        open circles, bounded by both equilibria, and the $1-1/e$
        crossing at $%.2f\,$ms. \emph{Bottom}: the residual, against the
        slowest eigenvalue's exponential. The measured tail rate is
        $%0.5f\,$s$^{-1}$ against an analytic $%0.5f\,$s$^{-1}$.""" % (
            prompt * 1e3, tau, transition * 1e3, measured_rate, 1.0 / tau),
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

    _, axes = plt.subplots(2, 1, sharex=True, figsize=(6.2, 4.0),
                           height_ratios=[1, 2])
    axes[0].plot(times, schedule / BETA, color="0.3")
    axes[0].set_ylabel(r"$\rho/\beta$")
    axes[1].plot(times, trace)
    axes[1].axhline(low, color="k", ls="--")
    axes[1].axhline(high, color="0.4", ls=":")
    axes[1].set_ylabel("power (W)")
    axes[1].set_xlabel("time (s)")
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("pke_ramp")

    return Test(
        "Ramp out and back",
        r"""A linear ramp from $-3\beta$ to $-\beta$ over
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


def _system_anderson_progress() -> Test:
    """Anderson and Progress as the twin actually runs them."""
    return Test(
        "Anderson acceleration and Progress, run through a twin",
        r"""Everywhere else Anderson and \texttt{Progress} are checked
        standalone --- called directly on an affine map, or fed a residual
        sequence built by hand. Here the same two-leg loop is instead built
        as a twin and iterated for real. The coupled group exchanges both
        $x$ and $y$, but a Gauss-Seidel sweep leaves $y$ an exact affine
        function of the $x$ it just produced, so the pair is a rank-one
        problem in a two-dimensional coat: depth 1 already spans it, and
        termination inside the twin's own sweep count --- seed, first
        comparable sweep, the exact fit, one confirming sweep --- is
        $\mathrm{depth} + 4$ rather than the $\mathrm{depth}+2$ of a bare
        \texttt{Anderson.next} loop, the two extra being bookkeeping the
        twin always spends. \texttt{Progress.rate} and
        \texttt{Progress.remaining()}, read from the twin's own plain
        Gauss-Seidel sweeps rather than a synthetic sequence, are checked
        against the loop's known contraction $ab$ and against how many more
        sweeps convergence actually takes.""",
        checks=(recorded("system/anderson_loop/")
                + recorded("system/multirate/")),
    )


def _system_thermal_loop() -> Test:
    """Kinetics closed through a real fuel pin's nonlinear conduction."""
    plt.figure()
    for dollars, style, label in ((0.005, "-", r"$+\delta$"),
                                  (-0.005, "--", r"$-\delta$")):
        rho_ext = dollars * BETA
        twin = thermal_loop_twin()
        twin.set_initial_data(
            {"rho_fb": 0.0, "fuel_temp": THERMAL_REFERENCE_TEMP}
        )
        times, powers = [], []
        clock = 0.0
        for _ in range(300):
            ctx = twin.step({"rho_ext": rho_ext, "dt": 5.0})
            clock += 5.0
            times.append(clock)
            powers.append(ctx["power"])
        target = thermal_steady_power(rho_ext)
        plt.plot(times, powers, style, label=label)
        plt.axhline(target, color="k", linewidth=0.6, linestyle=":")
    plt.axhline(THERMAL_POWER_REF, color="k", linewidth=0.8)
    plt.xlabel("time (s)")
    plt.ylabel("power (W)")
    plt.legend()
    figure = save("system_thermal")

    return Test(
        "Thermal feedback loop: steady state and small signal",
        r"""The feedback in \texttt{TestClosedLoopSteadyStateIsAnalytic}
        acts directly on power, so it is linear by construction. Here it
        acts on the fuel pin's own average temperature, computed by the
        same nonlinear steady conduction solve the pin chapter verifies ---
        temperature-dependent conductivity and a power-dependent film
        coefficient included --- so the steady power is the root of
        $\alpha\,(T_{\mathrm{fuel}}(P) - T_{\mathrm{ref}}) = -\rho_{
        \mathrm{ext}}$, found by bisection on \texttt{pin.solve} without
        running the twin at all. Small-signal behavior is checked the
        minimal way when a full linearization is not attempted: the
        response to $+\delta$ and $-\delta$ must be antisymmetric to second
        order and must settle at the same rate.""",
        checks=(recorded("system/thermal_loop/steady/")
                + recorded("system/thermal_loop/linear/")),
        figure=figure,
        caption=r"""Power after a small reactivity step, $\delta = 0.005\beta$,
        through the coupled kinetics/fuel-temperature loop. Dotted
        lines are the bisected steady powers; the two transients settle at
        the same rate on either side of the reference power (solid).""",
    )


def system_section() -> Section:
    """Kinetics closed by a feedback, with an analytic critical equilibrium."""
    equations = r"""
Closing the kinetics with a linear feedback,
\begin{equation}
  \rho_{\mathrm{total}} = \rho_{\mathrm{ext}}
    + \alpha\,(P - P_{\mathrm{ref}}) ,
\end{equation}
leaves the reactor in critical equilibrium only where
$\rho_{\mathrm{total}} = 0$, so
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

Three more benchmarks below run a twin rather than a direct component call:
Anderson acceleration and \texttt{Progress} on the two-leg affine loop
(including one leg on a slower schedule), and the kinetics closed through
an actual fuel pin instead of a linear stand-in.
"""
    discretization = r"""
The exact step on the kinetics and implicit Euler on the pin, with the
loop converged by Gauss--Seidel at every step. Taken at $\Delta t = 5\,$s,
far too coarse to resolve the approach and costing nothing here, because
the fixed point of either scheme is exactly the fixed point of the
equations. The march runs until the
power stops moving rather than for a fixed number of steps: the restoring
force near the fixed point is $\alpha P$, so a case that lands at a lower
power takes proportionally longer to get there.
"""
    section = Section("Closed loop (system level)", equations,
                      discretization)
    section.tests.append(Test(
        "Feedback-determined critical equilibrium",
        r"""The strongest benchmark in the set, because the answer does not
        depend on the kinetics parameters at all: a model tuned to
        reproduce a transient cannot be tuned to satisfy this. The
        equilibrium is critical as well, so $\rho_{\mathrm{total}}$ is
        checked at the same state --- the two together say the loop found
        the root rather than merely stopped moving.""",
        checks=recorded("system/feedback/"),
    ))
    section.tests.append(_system_anderson_progress())
    section.tests.append(_system_thermal_loop())
    return section


def build_sections() -> list[Section]:
    """Every chapter of the report, in order."""
    return [point_kinetics_section(), balance_section(), kinetics_section(),
            two_group_section(), thermal_section(), chain_section(),
            numerics_section(), system_section(), kalman_section(),
            xsset_section(), surrogate_section()]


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
    if pdf is None:
        print(f"pdflatex failed; see {path.with_suffix('.log')}")
        return 1
    print(f"built {pdf} ({pdf.stat().st_size // 1024} kB)")
    return status


if __name__ == "__main__":
    sys.exit(main())

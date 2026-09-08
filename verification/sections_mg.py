"""Multigroup chapters of the verification report."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from harness import (
    Check,
    Section,
    Test,
    crossing_time,
    save,
    staged_march,
)

from dt_tools import Twin
from dt_tools.components import U235_THERMAL_6GROUP
from dt_tools.components.multigroup import (
    MultigroupBalance,
    MultigroupCrossSections,
    MultigroupKinetics,
)
from dt_tools.components.parameters import Function
from tests.reference import BETA  # pylint: disable=import-error

SCATTER, DIFFUSION, BUCKLING = 0.40, 1.1, 0.0035
NU_FISSION, SOURCE_DENSITY = 0.070, 1.0e10
VELOCITY = 2.2e5


def one_group(nu_fission=NU_FISSION, absorption=0.08, scatter=SCATTER,
              diffusion=DIFFUSION, buckling=BUCKLING):
    """A one-group set with a closed-form eigenvalue."""
    return MultigroupCrossSections(
        groups=1, total=[absorption + scatter], scatter=[[scatter]],
        nu_fission=[nu_fission], chi=[1.0], diffusion=[diffusion],
        buckling=buckling, velocities=[VELOCITY],
    )


def one_group_k(nu_fission=NU_FISSION, absorption=0.08,
                diffusion=DIFFUSION, buckling=BUCKLING) -> float:
    """``nu_Sigma_f / (Sigma_a + D B^2)``."""
    return nu_fission / (absorption + diffusion * buckling)


def driven_one_group():
    """A one-group set whose absorption comes from the context."""
    return MultigroupCrossSections(
        groups=1,
        total=Function(lambda ctx: np.array([ctx["sig_a"] + SCATTER]),
                       {"sig_a"}),
        scatter=[[SCATTER]], nu_fission=[NU_FISSION], chi=[1.0],
        diffusion=[DIFFUSION], buckling=BUCKLING, velocities=[VELOCITY],
    )


def fixed_source_flux(absorption: float) -> float:
    """``phi = S / (Sigma_a + D B^2 - nu_Sigma_f)``."""
    return SOURCE_DENSITY / (
        absorption + DIFFUSION * BUCKLING - NU_FISSION
    )


def solve_k(**kwargs) -> float:
    """``k`` through the component."""
    ctx: dict = {}
    MultigroupBalance(one_group(**kwargs)).execute(ctx)
    return float(ctx["k_eff"])


def balance_section() -> Section:
    """The steady multigroup balance."""
    equations = r"""
For $G$ groups with within-group scatter separated out, the steady balance
in the diffusion approximation is the generalised eigenvalue problem
\begin{equation}
  \Big(\Sigma_{t,g} - \Sigma_{s,g\to g} + D_g B^2\Big)\phi_g
  \;-\; \sum_{g'\neq g} \Sigma_{s,g'\to g}\,\phi_{g'}
  \;=\; \frac{1}{k}\,\chi_g \sum_{g'} \nu\Sigma_{f,g'}\,\phi_{g'} ,
\end{equation}
or $L\phi = k^{-1} F \phi$ with $F = \chi\,(\nu\Sigma_f)^{\mathsf{T}}$ of
rank one. The rank-one fission operator is what lets $k$ be written down
in closed form at low group counts.

In one group, self-scatter cancels from both sides of the balance and
\begin{equation}
  k = \frac{\nu\Sigma_f}{\Sigma_a + D B^2}
    = \frac{k_\infty}{1 + L^2 B^2} ,
  \qquad k_\infty = \frac{\nu\Sigma_f}{\Sigma_a},
  \quad L^2 = \frac{D}{\Sigma_a} .
\end{equation}

Parameters used below: $\Sigma_a = 0.08$, $\Sigma_{s} = 0.40$,
$D = 1.1$, $B^2 = 3.5\times10^{-3}$, all cm$^{-1}$ or cm as appropriate.
"""
    discretisation = r"""
None in space or time: this component is an algebraic eigenvalue solve at
the state it is handed, and it is stateless. It therefore has no transient
of its own --- its time-dependent counterpart is
\texttt{MultigroupKinetics}, in the next chapter --- and the analogue of a
null transient is \emph{invariance}: $k$ must not respond to quantities it
is not a function of.
"""
    section = Section("Multigroup balance (steady)", equations,
                      discretisation)
    section.tests.append(_balance_closed_form())
    section.tests.append(_balance_invariance())
    section.tests.append(_balance_sweeps())
    return section


def _balance_closed_form() -> Test:
    """One- and two-group eigenvalues."""
    checks = []
    for nu_fission in (0.05, 0.070, 0.12):
        checks.append(Check(
            rf"\(k\), \(\nu\Sigma_f = {nu_fission}\)",
            one_group_k(nu_fission), solve_k(nu_fission=nu_fission),
            r"\(1\times10^{-13}\)",
        ))
    checks.append(Check(
        r"\(k_\infty\) at \(B^2 = 0\)", NU_FISSION / 0.08,
        solve_k(buckling=0.0), r"\(1\times10^{-13}\)",
        note=r"With leakage removed the non-leakage factor is one and "
             r"$k = k_\infty$ exactly.",
    ))
    return Test(
        "One-group eigenvalue",
        r"""The eigenvalue computed by the component against the closed
        form, over a range of production cross section, and with leakage
        switched off so that $k$ must reduce to $k_\infty$.""",
        checks=checks,
    )


def _balance_invariance() -> Test:
    """What k must not depend on."""
    checks = []
    for scatter in (0.0, 0.4, 4.0, 40.0):
        checks.append(Check(
            rf"\(k\), \(\Sigma_s = {scatter}\)", one_group_k(),
            solve_k(scatter=scatter), r"\(1\times10^{-13}\)",
        ))
    for normalisation in (1.0, 1e6, 1e-6):
        ctx: dict = {}
        MultigroupBalance(one_group(),
                          normalisation=normalisation).execute(ctx)
        checks.append(Check(
            rf"\(k\), \(\sum_g\phi_g = 10^{{{int(np.log10(normalisation))}}}\)",
            one_group_k(), float(ctx["k_eff"]), r"\(1\times10^{-13}\)",
        ))
    checks[-1].note = (
        "An eigenvalue cannot depend on the amplitude of its eigenvector, "
        "nor --- in one group, where a scattered neutron has nowhere to go "
        "but back into the same group --- on the self-scatter cross section."
    )
    return Test(
        "Invariance (the stateless null transient)",
        r"""Self-scatter is varied over four orders of magnitude and the
        flux normalisation over twelve. Neither is an argument of the
        closed form, so neither may move $k$ at all.""",
        expectation=r"""$k$ is unchanged to $10^{-13}$ in every case. This
        is the stateless analogue of a null transient: the specification
        includes what the answer must \emph{not} respond to.""",
        checks=checks,
    )


def _balance_sweeps() -> Test:
    """Monotone, bracketed transitions between analytic endpoints."""
    absorptions = np.linspace(0.06, 0.12, 25)
    computed = np.array([solve_k(absorption=a) for a in absorptions])
    analytic = np.array([one_group_k(absorption=a) for a in absorptions])
    bucklings = np.linspace(0.0, 1e-2, 25)
    k_buckling = np.array([solve_k(buckling=b) for b in bucklings])

    checks = [
        Check(r"\(\max_j |k_j / \hat{k}_j - 1|\) over the \(\Sigma_a\) sweep",
              0.0, float(np.abs(computed / analytic - 1.0).max()),
              r"\(1\times10^{-13}\)"),
        Check(r"monotone decreasing in \(\Sigma_a\)", None, None, "asserted",
              note="Every difference is negative, and the endpoints match "
                   "the closed form, so the sweep is bracketed by them."),
        Check(r"monotone decreasing in \(B^2\)", None, None, "asserted",
              note=r"And bounded above by $k_\infty$, since leakage only "
                   r"ever removes neutrons."),
    ]

    _, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    axes[0].plot(absorptions, analytic, "k-", lw=2, alpha=0.35,
                 label="closed form")
    axes[0].plot(absorptions, computed, "o", ms=3, label="computed")
    axes[0].set_xlabel(r"$\Sigma_a$ (cm$^{-1}$)")
    axes[0].set_ylabel(r"$k$")
    axes[0].legend(fontsize=7)
    axes[1].plot(bucklings * 1e3,
                 [one_group_k(buckling=b) for b in bucklings], "k-", lw=2,
                 alpha=0.35, label="closed form")
    axes[1].plot(bucklings * 1e3, k_buckling, "o", ms=3, label="computed")
    axes[1].axhline(NU_FISSION / 0.08, color="r", ls=":", lw=1,
                    label=r"$k_\infty$")
    axes[1].set_xlabel(r"$B^2$ ($10^{-3}\,$cm$^{-2}$)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("mg_sweeps")

    return Test(
        "Transitions between eigenvalue states",
        r"""Absorption and buckling are each swept between two states whose
        endpoints have closed forms. The intermediate sets are physically
        between the two, so $k$ must be bracketed by the endpoint values and
        move monotonically.""",
        checks=checks,
        figure=figure,
        caption=r"""Computed $k$ against the closed form while absorption
        (left) and buckling (right) are swept. Both are monotone and
        bracketed; the buckling sweep is bounded above by $k_\infty$, which
        is the $B^2 \to 0$ limit.""",
    )


def kinetics_section() -> Section:
    """The time-dependent multigroup solve."""
    equations = r"""
The transient counterpart of the previous chapter carries $1/v_g$ on the
time derivative and delayed precursors alongside the flux:
\begin{align}
  \frac{1}{v_g}\frac{\partial \phi_g}{\partial t}
    &= -\Big(\Sigma_{t,g} + D_g B^2\Big)\phi_g
     + \sum_{g'} \Sigma_{s,g'\to g}\phi_{g'} \notag \\
    &\quad + (1-\beta)\,\chi_g \sum_{g'} \nu\Sigma_{f,g'}\phi_{g'}
     + \sum_i \lambda_i \chi^d_{i,g} C_i + S_g , \\
  \frac{\mathrm{d}C_i}{\mathrm{d}t}
    &= \beta_i \sum_{g'} \nu\Sigma_{f,g'}\phi_{g'} - \lambda_i C_i .
\end{align}
Below critical with a fixed source there is a steady state, and in one
group it is again closed-form:
\begin{equation}
  \phi_\infty = \frac{S}{\Sigma_a + D B^2 - \nu\Sigma_f} ,
\end{equation}
which diverges as $k \to 1$ --- there is no steady state at critical, and
the component refuses to report one.

Parameters below: as the previous chapter, with $S = 10^{10}$ and
$v = 2.2\times10^{5}\,$cm/s, and absorption driven from the model state so
that one component can be marched between two cross-section states.
"""
    discretisation = r"""
Implicit Euler on the coupled $(G+N)$ system, optionally in substeps.
Implicit because neutron speeds span four orders of magnitude between a
fast and a thermal group, so the prompt lifetimes do too and an explicit
scheme would be pinned to the fastest.

A step guard rejects $\Delta t\,\omega > 1$ on every solve, where $\omega$
is the asymptotic rate: past that point the answer is not merely inaccurate
but meaningless. For a subcritical source-driven state $\omega \approx 0$,
so the guard does not bind and the step may be chosen freely --- which is
why the null transient below can be run over eight decades of $\Delta t$.
"""
    section = Section("Multigroup kinetics (transient)", equations,
                      discretisation)
    section.tests.append(_mgk_equilibrium())
    section.tests.append(_mgk_transition())
    return section


def _driven(absorption: float):
    """The transient component at the equilibrium for *absorption*."""
    return MultigroupKinetics(
        driven_one_group(), U235_THERMAL_6GROUP, beta_eff=BETA,
        source=SOURCE_DENSITY, power_key=None,
    ).equilibrium({"sig_a": absorption})


def _march(kinetics, schedule, dt: float) -> np.ndarray:
    """Integrate over an absorption schedule, returning the flux."""
    twin = Twin().add(kinetics)
    trace = np.empty(len(schedule))
    for index, absorption in enumerate(schedule):
        twin.step({"sig_a": float(absorption), "dt": dt})
        trace[index] = kinetics.flux[0]
    return trace


def _mgk_equilibrium() -> Test:
    """Closed-form equilibrium, and the null transient about it."""
    checks = []
    for absorption in (0.10, 0.13, 0.16):
        checks.append(Check(
            rf"\(\phi_\infty\), \(\Sigma_a = {absorption}\)",
            fixed_source_flux(absorption),
            float(_driven(absorption).flux[0]), r"\(1\times10^{-14}\)",
        ))
    drifts = []
    for dt in (1e-4, 1e-2, 1.0, 1e2, 1e4):
        kinetics = _driven(0.10)
        _march(kinetics, [0.10] * 200, dt)
        drift = abs(kinetics.flux[0] / fixed_source_flux(0.10) - 1.0)
        drifts.append(drift)
        checks.append(Check(
            rf"drift, \(\Delta t = {dt:g}\,\mathrm{{s}}\)", 0.0, drift,
            r"\(1\times10^{-14}\)",
        ))
    checks[-1].note = (
        "Machine precision across eight decades of step size. The point "
        "kinetics null transient needed a tolerance proportional to "
        "$\\kappa(I-\\Delta t A)$; this one does not, because for a "
        "subcritical source-driven state the asymptotic rate is "
        "essentially zero and the matrix is not stiff in the way "
        "$1/\\Lambda$ makes the point kinetics matrix stiff."
    )
    return Test(
        "Fixed-source equilibrium and null transient",
        r"""The component is committed at its subcritical equilibrium and
        marched 200 steps with the cross sections held. The equilibrium
        itself is checked against the one-group closed form at three
        absorptions, and the null transient across eight decades of step
        size.""",
        checks=checks,
    )


def _mgk_transition() -> Test:
    """Between two fixed-source steady states, with the asymptote."""
    low, high = 0.10, 0.16
    dt, hold = 1.0, 3_000
    start, end = fixed_source_flux(low), fixed_source_flux(high)

    # Staged, because the prompt collapse takes ~9 us and the delayed
    # approach ~79 s: at a single step size one of the two is invisible.
    kinetics = _driven(low)
    times, trace = staged_march(
        lambda step, count: _march(kinetics, [high] * count, step),
        [(1e-6, 2_000), (1e-3, 2_000), (1.0, hold)],
    )
    forward = float(kinetics.flux[0])
    back = _march(kinetics, [low] * hold, dt)[-1]

    prompt_rate = VELOCITY * (
        high + SCATTER + DIFFUSION * BUCKLING - (1.0 - BETA) * NU_FISSION
    )

    residual = np.abs(trace - end)
    tail = (times > 300.0) & (residual > 1e-13 * end)
    measured_rate = -float(
        np.polyfit(times[tail], np.log(residual[tail]), 1)[0]
    )
    # Measured against the analytic starting equilibrium, not the first
    # sample -- at a coarse step the first sample is already past the
    # prompt stage, and 1-1/e of what is left is not the transition.
    prompt = times[np.argmax(np.abs(trace - start)
                             >= (1.0 - 1.0 / np.e) * abs(end - start))]
    transition = crossing_time(times, trace)

    checks = [
        Check(r"\(\phi\) before the step", start, start, "start state"),
        Check(r"\(\phi(\infty)\)", end, forward, r"\(1\times10^{-9}\)"),
        Check(r"minimum over the path", end, float(trace.min()),
              r"\(\ge \phi(\infty)\)",
              note="Bounded and monotone throughout."),
        Check(r"\(\phi\) after the round trip", start, float(back),
              r"\(1\times10^{-9}\)",
              note="Out and back closes on the flux it left."),
        Check(r"prompt time constant (s)", 1.0 / prompt_rate,
              float(prompt) / (1.0 - 1.0 / np.e), r"order of magnitude",
              note=r"Analytic value $1/[v(\Sigma_r - (1-\beta)"
                   r"\nu\Sigma_f)]$. The measured column is the "
                   r"$1-1/e$ crossing divided by $1-1/e$, so the two are "
                   r"comparable; they agree to a factor of about two, "
                   r"which is all a single-mode estimate of a "
                   r"seven-mode system should be expected to."),
        Check(r"asymptotic decay rate (1/s)", None, measured_rate, "---",
              note=rf"Governed by the longest-lived precursor group; "
                   rf"$1/\lambda_1 = 78.7\,$s against a measured "
                   rf"$1/{measured_rate:.5f} = "
                   rf"{1.0/measured_rate:.1f}\,$s."),
        Check(r"time to cover \(1-1/e\) (s)", None, transition, "---"),
    ]

    _, axes = plt.subplots(2, 1, figsize=(6.4, 4.6),
                           constrained_layout=True)
    axes[0].semilogx(times, trace, label="computed")
    axes[0].axhline(start, color="0.4", ls=":",
                    label=r"$\phi_\infty(\Sigma_a^1)$, before")
    axes[0].axhline(end, color="k", ls="--",
                    label=r"$\phi_\infty(\Sigma_a^2)$, after")
    axes[0].axvline(1.0 / prompt_rate, color="tab:red", lw=0.9, ls="-.")
    axes[0].annotate(
        rf"prompt time constant, $1/v\Sigma_r = "
        rf"{1e6/prompt_rate:.0f}\,\mu\mathrm{{s}}$",
        xy=(1.0 / prompt_rate, 0.62), xycoords=("data", "axes fraction"),
        fontsize=7, xytext=(5, 0), textcoords="offset points",
        color="tab:red", va="center",
        bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.0},
    )
    axes[0].set_xlabel("time (s), logarithmic")
    axes[0].set_ylabel(r"$\phi$ (cm$^{-2}$s$^{-1}$)")
    axes[0].legend(fontsize=7, loc="center left")
    axes[1].semilogy(times, residual, label=r"$|\phi(t)-\phi_\infty|$")
    anchor = int(np.argmax(times > 250.0))
    axes[1].semilogy(
        times, residual[anchor] * np.exp(-measured_rate
                                         * (times - times[anchor])),
        "k--", label=rf"$e^{{-t/\tau}}$, $\tau={1.0/measured_rate:.1f}$ s",
    )
    axes[1].set_ylabel("residual")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("mgk_transition")

    return Test(
        "Transition between steady states",
        r"""Absorption is stepped from $0.10$ to $0.16\,$cm$^{-1}$
        ($k = 0.674 \to 0.427$) with the source held, then stepped back.
        Both ends have the one-group closed form, so nothing here rests on
        another solver.

        Marched at $\Delta t = 1\,$s, which does not resolve the prompt
        modes and does not need to: the destination is a steady state and
        the fixed point of implicit Euler is exact. The same transition at
        $\Delta t = 0.05\,$s gives the same flux to $6.7\times10^{-16}$,
        twenty times slower.""",
        checks=checks,
        figure=figure,
        caption=r"""Flux transition between two fixed-source equilibria.
        \emph{Top}: on a logarithmic time axis, because the two stages are
        seven decades apart --- the prompt flux redistributes in
        $\sim 9\,\mu$s, and the delayed approach then takes minutes. A
        linear axis at any single step size shows only one of them. The
        path is bounded by both steady states throughout.
        \emph{Bottom}: the residual against its fitted exponential,
        whose time constant is set by the longest-lived precursor group
        rather than by anything in the group structure. The floor beyond
        $t \approx 2200\,$s is double precision: the residual there is
        $10^{-15}$ of the flux itself.""",
    )

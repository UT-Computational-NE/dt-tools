"""Multigroup chapters of the verification report.

Tables come from the checks the suites recorded; the figures are redrawn
here from the same reference helpers the suites march with.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from harness import Section, Test, recorded, save

# pylint: disable=import-error
from tests.reference import (
    MG_ABSORPTION,
    MG_CRITICAL_NU_FISSION,
    driven_kinetics,
    fixed_source_flux,
    march_flux,
    one_group_k,
    prompt_rate,
    solve_k,
    staged_march,
)

#: The absorption states the transient chapter steps between, 1/cm.
LOW, HIGH = 0.10, 0.16
#: Stage sizes for the staged march, as in the suite.
STAGES = ((1e-6, 2_000), (1e-3, 2_000), (1.0, 3_000))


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
Where one value of the production cross section is needed,
$\nu\Sigma_f = %.4f$, which puts $k$ just below one.
""" % (MG_CRITICAL_NU_FISSION,)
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
    """The one-group eigenvalue."""
    return Test(
        "One-group eigenvalue",
        r"""The eigenvalue computed by the component against the closed
        form, over a range of production cross section, and with leakage
        switched off so that $k$ must reduce to $k_\infty$.""",
        checks=recorded("mgb/closed-form/"),
    )


def _balance_invariance() -> Test:
    """What k must not depend on."""
    return Test(
        "Invariance (the stateless null transient)",
        r"""Self-scatter is varied over four orders of magnitude and the
        flux normalisation over twelve. Neither is an argument of the
        closed form, so neither may move $k$ at all. The normalisation
        itself is checked at the same time, since a component that ignored
        it would also pass the first half of this.""",
        expectation=r"""$k$ is unchanged to $10^{-13}$ in every case. This
        is the stateless analogue of a null transient: the specification
        includes what the answer must \emph{not} respond to.""",
        checks=recorded("mgb/invariance/"),
    )


def _balance_sweeps() -> Test:
    """Monotone, bracketed transitions between analytic endpoints."""
    nu_fission = MG_CRITICAL_NU_FISSION
    absorptions = np.linspace(0.06, 0.12, 25)
    computed = np.array([solve_k(nu_fission=nu_fission, absorption=a)
                         for a in absorptions])
    analytic = np.array([one_group_k(nu_fission, absorption=a)
                         for a in absorptions])
    bucklings = np.linspace(0.0, 1e-2, 25)
    k_buckling = np.array([solve_k(nu_fission=nu_fission, buckling=b)
                           for b in bucklings])

    _, axes = plt.subplots(1, 2, figsize=(6.2, 2.6))
    axes[0].plot(absorptions, analytic, "k-", lw=2, alpha=0.35,
                 label="closed form")
    axes[0].plot(absorptions, computed, "o", ms=3, label="computed")
    axes[0].set_xlabel(r"$\Sigma_a$ (cm$^{-1}$)")
    axes[0].set_ylabel(r"$k$")
    axes[0].legend(fontsize=7)
    axes[1].plot(bucklings * 1e3,
                 [one_group_k(nu_fission, buckling=b) for b in bucklings],
                 "k-", lw=2, alpha=0.35, label="closed form")
    axes[1].plot(bucklings * 1e3, k_buckling, "o", ms=3, label="computed")
    axes[1].axhline(nu_fission / MG_ABSORPTION, color="r", ls=":", lw=1,
                    label=r"$k_\infty$")
    axes[1].set_xlabel(r"$B^2$ ($10^{-3}\,$cm$^{-2}$)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("mg_sweeps")

    return Test(
        "Transitions between eigenvalue states",
        r"""Absorption, production and buckling are each swept between two
        states whose endpoints have closed forms. The intermediate sets are
        physically between the two, so $k$ must be bracketed by the endpoint
        values and move monotonically.""",
        checks=recorded("mgb/sweep/"),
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

The transient has two timescales, and both are analytic. Immediately after
a step in absorption the delayed source is still the old one, so the flux
relaxes at the \emph{prompt} rate
\begin{equation}
  \frac{1}{\tau_p} = v\Big(\Sigma_a + D B^2
    - (1-\beta)\,\nu\Sigma_f\Big) ,
\end{equation}
in which self-scatter cancels exactly as it does from the steady balance.
The precursors then follow on their own time, and the final approach decays
at the longest-lived group, $\lambda_1$. At the parameters below the two
are $48\,\mu$s and $79\,$s: six decades apart.

Parameters: as the previous chapter, with $\nu\Sigma_f = 0.070$,
$S = 10^{10}$ and $v = 2.2\times10^{5}\,$cm/s, and absorption driven from
the model state so that one component can be marched between two
cross-section states.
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

One consequence used twice below: on a single mode of time constant $\tau$
the scheme reproduces a rate of $\ln(1 + \Delta t/\tau)/\Delta t$ rather
than $1/\tau$. That is first-order accurate, and it accounts for the whole
of the gap between the measured time constants and the analytic ones ---
which is why both the continuum value and the discrete one are tabulated.
"""
    section = Section("Multigroup kinetics (transient)", equations,
                      discretisation)
    section.tests.append(_mgk_equilibrium())
    section.tests.append(_mgk_transition())
    return section


def _mgk_equilibrium() -> Test:
    """Closed-form equilibrium, and the null transient about it."""
    return Test(
        "Fixed-source equilibrium and null transient",
        r"""The component is committed at its subcritical equilibrium and
        marched 200 steps with the cross sections held. The equilibrium
        itself is checked against the one-group closed form at three
        absorptions, and the null transient across eight decades of step
        size. The precursor inventory is checked too: it is state as much
        as the flux is.""",
        checks=recorded("mgk/equilibrium/"),
    )


def _mgk_transition() -> Test:
    """Between two fixed-source steady states, with both timescales."""
    start, end = fixed_source_flux(LOW), fixed_source_flux(HIGH)
    kinetics = driven_kinetics(LOW)
    times, trace = staged_march(
        lambda dt, count: march_flux(kinetics, [HIGH] * count, dt), STAGES,
    )
    tau = 1.0 / prompt_rate(HIGH)
    measured_rate = recorded("mgk/transition/tail-rate")[0].computed
    residual = np.abs(trace - end)

    _, axes = plt.subplots(2, 1, figsize=(6.2, 4.6),
                           constrained_layout=True)
    axes[0].semilogx(times, trace, label="computed")
    axes[0].axhline(start, color="0.4", ls=":",
                    label=r"$\phi_\infty(\Sigma_a^1)$, before")
    axes[0].axhline(end, color="k", ls="--",
                    label=r"$\phi_\infty(\Sigma_a^2)$, after")
    axes[0].axvline(tau, color="tab:red", lw=0.9, ls="-.")
    axes[0].annotate(
        rf"prompt time constant, $\tau_p = {tau * 1e6:.0f}\,\mu$s",
        xy=(tau, 0.62), xycoords=("data", "axes fraction"),
        fontsize=7, xytext=(5, 0), textcoords="offset points",
        color="tab:red", va="center",
        bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.0},
    )
    axes[0].axvline(1.0 / measured_rate, color="tab:green", lw=0.9, ls="-.")
    axes[0].annotate(
        rf"delayed, $1/\lambda_1 = {1.0 / measured_rate:.0f}\,$s",
        xy=(1.0 / measured_rate, 0.28), xycoords=("data", "axes fraction"),
        fontsize=7, xytext=(-5, 0), textcoords="offset points",
        color="tab:green", va="center", ha="right",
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
        ($k = 0.674 \to 0.427$) with the source held, then stepped back,
        then ramped out and back, and finally the same state is reached
        from an empty start. Both ends have the one-group closed form, so
        nothing here rests on another solver.

        The endpoint tests are marched at $\Delta t = 1\,$s, which does not
        resolve the prompt modes and does not need to: the destination is a
        steady state and the fixed point of implicit Euler is exact. The
        same transition at $\Delta t = 0.05\,$s gives the same flux to
        $6.7\times10^{-16}$, twenty times slower.

        The two time constants are measured on a staged march --- $1\,\mu$s
        for two milliseconds, then $1\,$ms, then $1\,$s --- because no
        single step size can show both. The prompt constant is fitted over
        the first stage against the quasi-equilibrium the flux reaches
        there; the delayed one over the tail, after $300\,$s, where the
        shorter-lived groups have gone.""",
        expectation=r"""The prompt rate is
        $v(\Sigma_a + DB^2 - (1-\beta)\nu\Sigma_f)$, giving
        $\tau_p = """ + f"{tau * 1e6:.2f}" + r"""\,\mu$s, and the tail
        decays at $\lambda_1$. Each is
        tabulated twice: against the continuum value, and against
        $\ln(1+\Delta t/\tau)/\Delta t$, the rate implicit Euler actually
        reproduces at the step used. The second is the tighter of the two,
        and it is what says the remaining gap is the scheme's rather than
        the model's.""",
        checks=recorded("mgk/transition/"),
        figure=figure,
        caption=r"""Flux transition between two fixed-source equilibria.
        \emph{Top}: on a logarithmic time axis, because the two stages are
        six decades apart --- the prompt flux redistributes in
        $\sim %.0f\,\mu$s, carrying %.1f\%% of the excursion, and the
        delayed approach then takes minutes. A linear axis at any single
        step size shows only one of them. The path is bounded by both
        steady states throughout. \emph{Bottom}: the residual against its
        fitted exponential, whose time constant is set by the
        longest-lived precursor group rather than by anything in the group
        structure of the flux. The floor beyond $t \approx %.0f\,$s is
        double precision: the residual there is $10^{-15}$ of the flux
        itself.""" % (tau * 1e6, 100.0 * float(
            (trace[STAGES[0][1] - 1] - start) / (end - start)),
            float(times[int(np.argmax(residual < 1e-14 * end))])),
    )

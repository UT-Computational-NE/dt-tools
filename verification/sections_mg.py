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
    MG_SOURCE,
    driven_kinetics,
    fixed_source_flux,
    march_flux,
    one_group_k,
    prompt_rate,
    solve_k,
    staged_march,
)
from tests.reference.multigroup import (
    MG2_SOURCE,
    driven_two_group_kinetics,
    march_spectrum,
    multigroup_exact,
    multigroup_generator,
    multigroup_source,
    one_group_constants,
    one_group_state,
    two_group_constants,
    two_group_flux,
    two_group_state,
)

#: The absorption states the transient chapter steps between, 1/cm.
LOW, HIGH = 0.10, 0.16
#: Stage sizes for the staged march, as in the suite.
STAGES = ((1e-6, 2_000), (1e-3, 2_000), (1.0, 3_000))


def balance_section() -> Section:
    """The steady multigroup balance."""
    equations = r"""
For $G$ groups with within-group scatter separated out, the steady balance
in the diffusion approximation is the generalized eigenvalue problem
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
    discretization = r"""
None in space or time: this component is an algebraic eigenvalue solve at
the state it is handed, and it is stateless. It therefore has no transient
of its own --- its time-dependent counterpart is
\texttt{MultigroupKinetics}, in the next chapter --- and the analogue of a
null transient is \emph{invariance}: $k$ must not respond to quantities it
is not a function of.
"""
    section = Section("Multigroup balance (steady)", equations,
                      discretization)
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
Below critical with a fixed source there is a source-driven equilibrium,
and in one group it is again closed-form:
\begin{equation}
  \phi_\infty = \frac{S}{\Sigma_a + D B^2 - \nu\Sigma_f} ,
\end{equation}
which diverges as $k \to 1$ --- there is no source-driven equilibrium at
critical, and the component refuses to report one.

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
are $48\,\mu$s and $81\,$s: six decades apart.

Parameters: as the previous chapter, with $\nu\Sigma_f = 0.070$,
$S = 10^{10}$ and $v = 2.2\times10^{5}\,$cm/s, and absorption driven from
the model state so that one component can be marched between two
cross-section states.
"""
    discretization = r"""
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
                      discretization)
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
        as the flux is.

        The last rows are the reference generator, assembled from the
        cross sections alone in \texttt{tests/\allowbreak reference/\allowbreak multigroup.py} and
        applied to the state the component committed to: $Ax + s$ must
        vanish. That is what licenses the exact transients in the next
        test --- without it they would be comparing the code against a
        different model.""",
        checks=recorded("mgk/equilibrium/"),
    )


def _mgk_transition() -> Test:
    """Between two source-driven equilibria, with both timescales."""
    start, end = fixed_source_flux(LOW), fixed_source_flux(HIGH)
    kinetics = driven_kinetics(LOW)
    times, trace = staged_march(
        lambda dt, count: march_flux(kinetics, [HIGH] * count, dt), STAGES,
    )
    tau = 1.0 / prompt_rate(HIGH)
    measured_rate = recorded("mgk/transition/tail-rate")[0].computed
    residual = np.abs(trace - end)

    constants = one_group_constants(HIGH)
    generator = multigroup_generator(constants)
    forcing = multigroup_source(constants, [MG_SOURCE])
    sampled = np.logspace(np.log10(times[0]), np.log10(times[-1]), 18)
    exact = np.array([
        multigroup_exact(generator, forcing, one_group_state(LOW),
                         float(moment))[0]
        for moment in sampled
    ])

    _, axes = plt.subplots(2, 1, figsize=(6.2, 4.6),
                           constrained_layout=True)
    axes[0].semilogx(times, trace, label="computed")
    axes[0].semilogx(sampled, exact, "o", ms=3.5, mfc="none",
                     color="tab:red", label=r"exact, $e^{At}$")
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
        "Transition between source-driven equilibria",
        r"""Absorption is stepped from $0.10$ to $0.16\,$cm$^{-1}$
        ($k = 0.674 \to 0.427$) with the source held, then stepped back,
        then ramped out and back, and finally the same state is reached
        from an empty start. Both ends have the one-group closed form, so
        nothing here rests on another solver.

        The endpoint tests are marched at $\Delta t = 1\,$s, which does not
        resolve the prompt modes and does not need to: the destination is a
        source-driven equilibrium and the fixed point of implicit Euler is
        exact. The
        same transition at $\Delta t = 0.05\,$s gives the same flux to
        $6.7\times10^{-16}$, twenty times slower.

        The two time constants are measured on a staged march --- $1\,\mu$s
        for two milliseconds, then $1\,$ms, then $1\,$s --- because no
        single step size can show both. The prompt constant is fitted over
        the first stage against the quasi-equilibrium the flux reaches
        there; the delayed one over the tail, after $300\,$s, where the
        shorter-lived groups have gone.

        At constant cross sections the $(1+6)$ system is linear, so the
        path between the two equilibria is closed-form as well, and the
        marched flux is compared to it pointwise at seven elapsed times
        spanning eight decades. The start state is the closed form too,
        $\phi = S/(\Sigma_a + DB^2 - \nu\Sigma_f)$ with
        $C_i = \beta_i \beta \nu\Sigma_f \phi/\lambda_i$.""",
        expectation=r"""The prompt rate is
        $v(\Sigma_a + DB^2 - (1-\beta)\nu\Sigma_f)$, giving
        $\tau_p = """ + f"{tau * 1e6:.2f}" + r"""\,\mu$s, and the tail
        decays at $\lambda_1$. Each is
        tabulated twice: against the continuum value, and against
        $\ln(1+\Delta t/\tau)/\Delta t$, the rate implicit Euler actually
        reproduces at the step used. The second is the tighter of the two,
        and it is what says the remaining gap is the scheme's rather than
        the model's.

        The pointwise bound is $\Delta t$ over the fastest time constant
        of the generator, which is the first-order error on the fastest
        mode present rather than a tolerance chosen to pass, and the
        $1-1/e$ time is asserted against the root of
        $[\phi(t)-\phi_1]/(\phi_2-\phi_1) = 1-1/e$ on the exact
        solution.""",
        checks=recorded("mgk/transition/"),
        figure=figure,
        caption=r"""Flux transition between two fixed-source equilibria.
        \emph{Top}: the computed flux with the exact solution overlaid as
        open circles, on a logarithmic time axis, because the two stages
        are six decades apart --- the prompt flux redistributes in
        $\sim %.0f\,\mu$s, carrying %.1f\%% of the excursion, and the
        delayed approach then takes minutes. A linear axis at any single
        step size shows only one of them. The path is bounded by both
        equilibria throughout. \emph{Bottom}: the residual against its
        fitted exponential, whose time constant is set by the
        longest-lived precursor group rather than by anything in the group
        structure of the flux. The floor beyond $t \approx %.0f\,$s is
        double precision: the residual there is $10^{-15}$ of the flux
        itself.""" % (tau * 1e6, 100.0 * float(
            (trace[STAGES[0][1] - 1] - start) / (end - start)),
            float(times[int(np.argmax(residual < 1e-14 * end))])),
    )


#: The thermal absorptions the two-group chapter steps between, 1/cm.
LOW2, HIGH2 = 0.14, 0.30
#: Stage sizes for the two-group staged march, as in the suite.
STAGES2 = ((1e-8, 1_000), (1e-7, 3_000), (1e-5, 1_000), (1e-3, 1_000),
           (1.0, 3_000))


def two_group_section() -> Section:
    """Two groups: the same algebra with a spectrum in it."""
    equations = r"""
Everything in the two previous chapters is one group, where the spectrum is
a single number and cannot be got wrong. Two groups --- fast and thermal,
with down-scatter and no up-scatter --- is the smallest set that has a
spectrum and still has closed forms for everything.

With $\chi$ entirely in the fast group the thermal balance fixes the shape
outright, and substituting it into the fast balance gives the eigenvalue:
\begin{equation}
  \frac{\phi_2}{\phi_1} = \frac{\Sigma_{1\to2}}{\Sigma_{r2}} ,
  \qquad
  k = \frac{\nu\Sigma_{f1}
            + \nu\Sigma_{f2}\,\Sigma_{1\to2}/\Sigma_{r2}}{\Sigma_{r1}} ,
\end{equation}
with $\Sigma_{r1} = \Sigma_{a1} + \Sigma_{1\to2} + D_1 B^2$ and
$\Sigma_{r2} = \Sigma_{a2} + D_2 B^2$. Within-group scatter cancels in both
groups, as it does in one.

Driven by a fixed source in the fast group alone, the source-driven
equilibrium is the $2\times2$ linear solve $(L - F)\phi = S$,
\begin{equation}
  \begin{pmatrix}
    \Sigma_{r1} - \nu\Sigma_{f1} & -\nu\Sigma_{f2} \\
    -\Sigma_{1\to2}              & \Sigma_{r2}
  \end{pmatrix}
  \begin{pmatrix}\phi_1 \\ \phi_2\end{pmatrix}
  = \begin{pmatrix}S \\ 0\end{pmatrix} ,
\end{equation}
whose determinant is $\Sigma_{r1}\Sigma_{r2}(1-k)$, so
\begin{equation}
  \phi_1 = \frac{S}{\Sigma_{r1}(1-k)} ,
  \qquad
  \phi_2 = \frac{S\,\Sigma_{1\to2}}
                {\Sigma_{r1}\Sigma_{r2}(1-k)} .
\end{equation}
No eigenvalue appears: below critical the source pins the amplitude, and
both components diverge as $k \to 1$.

The transient is the $(2+6)$ system $\dot x = Ax + s$ with
\begin{equation}
  A = \begin{pmatrix}
        v\,(-L + (1-\beta)F) & v\,\chi\lambda^{\mathsf{T}} \\
        \beta_i\beta\,(\nu\Sigma_f)^{\mathsf{T}} & -\mathrm{diag}(\lambda)
      \end{pmatrix} ,
  \qquad
  s = \begin{pmatrix} v S \\ 0 \end{pmatrix} ,
\end{equation}
which is linear at constant cross sections and therefore has the exact
solution $x(t) = e^{At}(x_0 + A^{-1}s) - A^{-1}s$ for all time.

Parameters: $\Sigma_{a1} = 0.01$, $\Sigma_{1\to2} = 0.02$,
within-group scatter $0.50$ and $1.10$, $\nu\Sigma_f = (0.005, 0.15)$,
$D = (1.4, 0.4)$, $B^2 = 2.5\times10^{-3}$,
$v = (10^{7}, 2.2\times10^{5})\,$cm/s, $S = (10^{10}, 0)$, and thermal
absorption driven from the model state.
"""
    discretization = r"""
Implicit Euler on the coupled system, unlike the exact step of the
point-kinetics chapter. The case for an implicit scheme is strong here, because the two neutron speeds are a factor of
45 apart and the two prompt eigenvalues of $A$ come out at
$3.2\,\mu$s and $25\,\mu$s while the tail is $81\,$s --- eight decades
in one matrix.

The generator is assembled by the same builder as the one-group one, at
$G = 2$. Three conventions in it are matched to the component rather than
assumed, and the first test below is what says so: the delayed spectrum
defaults to the prompt $\chi$; the precursors are per unit volume in the
flux's own units, so their rows carry neither a velocity nor a volume; and
the source is multiplied by $v$, because the $1/v$ sits on the time
derivative.
"""
    section = Section("Two-group kinetics", equations, discretization)
    section.tests.append(_two_group_balance())
    section.tests.append(_two_group_equilibrium())
    section.tests.append(_two_group_transient())
    return section


def _two_group_balance() -> Test:
    """The two-group eigenvalue and the spectrum that comes with it."""
    return Test(
        "Two-group eigenvalue and spectrum",
        r"""The component's rank-one eigenvalue solve against the two-group
        closed form, at four thermal absorptions between $0.14$ and
        $0.45\,$cm$^{-1}$, together with the spectrum $\phi_2/\phi_1$ that
        the same algebra fixes. The set carries within-group scatter of
        $0.50$ and $1.10\,$cm$^{-1}$, which must cancel out of both.""",
        expectation=r"""$k$ and the spectrum ratio to $10^{-13}$. Both
        halves are needed: the eigenvalue is one number contracted over
        the whole spectrum, and the ratio is what says the down-scatter
        went into the right entry of the scattering matrix.""",
        checks=recorded("mg2/k/"),
    )


def _two_group_equilibrium() -> Test:
    """The 2x2 fixed-source solve, and the null transient about it."""
    return Test(
        "Fixed-source equilibrium and null transient",
        r"""Both flux components against the $2\times2$ closed form at
        three thermal absorptions; then the reference generator applied to
        the state the component committed to, which must give
        $Ax + s = 0$; then the null transient, marched 200 steps with the
        cross sections held, across eight decades of step size.""",
        expectation=r"""The equilibrium to $10^{-13}$ in both groups, the
        generator residual to $10^{-12}$ of $\|s\|_\infty$, and the drift
        --- over flux and precursors together --- to $10^{-12}$ at every
        step size from $10^{-4}$ to $10^{4}\,$s. The fixed point of
        implicit Euler is the fixed point of the equations however large
        the step, so a null transient that only held for small steps would
        be an error in the balance.""",
        checks=recorded("mgk2/equilibrium/"),
    )


def _two_group_transient() -> Test:
    """The exact (2+6) transient after a step in thermal absorption."""
    kinetics = driven_two_group_kinetics(LOW2)
    blocks: list[np.ndarray] = []

    def step(dt, count):
        """One stage, keeping both groups."""
        block = march_spectrum(kinetics, [HIGH2] * count, dt, "sig_a2")
        blocks.append(block)
        return block[:, 0]

    times, _ = staged_march(step, STAGES2)
    states = np.concatenate(blocks)

    constants = two_group_constants(HIGH2)
    generator = multigroup_generator(constants)
    forcing = multigroup_source(constants, [MG2_SOURCE, 0.0])
    initial = two_group_state(LOW2)
    exact = np.array([
        multigroup_exact(generator, forcing, initial, float(moment))[:2]
        for moment in times
    ])
    error = np.abs(states / exact - 1.0).max(axis=1)
    tolerance = recorded("mgk2/transition/exact/")[0].tolerance

    start, end = two_group_flux(LOW2), two_group_flux(HIGH2)
    sampled = np.logspace(np.log10(times[0]), np.log10(times[-1]), 20)
    indices = [int(np.argmin(np.abs(times - moment))) for moment in sampled]

    _, axes = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True,
                           constrained_layout=True)
    for group, color in ((0, "tab:blue"), (1, "tab:orange")):
        axes[0].loglog(times, states[:, group], color=color,
                       label=rf"computed $\phi_{group + 1}$")
        axes[0].loglog(times[indices], exact[indices, group], "o", ms=3.5,
                       mfc="none", color="k",
                       label=r"exact, $e^{At}$" if group == 0 else None)
        axes[0].axhline(start[group], color=color, ls=":", lw=0.8)
        axes[0].axhline(end[group], color=color, ls="--", lw=0.8)
    axes[0].set_ylabel(r"$\phi$ (cm$^{-2}$s$^{-1}$)")
    axes[0].legend(fontsize=7, ncol=2, loc="lower left")

    axes[1].loglog(times, np.maximum(error, 1e-17), color="0.3",
                   label=r"$\max_g |\phi_g/\phi_g^{\mathrm{exact}} - 1|$")
    axes[1].axhline(tolerance, color="k", ls="--",
                    label=rf"asserted, $\Delta t/\tau = {tolerance:.2g}$")
    axes[1].set_ylabel("relative error")
    axes[1].set_xlabel("time (s), logarithmic")
    axes[1].legend(fontsize=7, loc="lower left")
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("mg2_transition")

    return Test(
        "Exact transient after a step in thermal absorption",
        r"""Thermal absorption is stepped from $0.14$ to $0.30\,$cm$^{-1}$
        ($k = 0.784 \to 0.447$) with the source held. Both ends are the
        $2\times2$ closed form and the start state is built from it, so
        nothing here comes from the component being tested.

        The march is in five stages --- $10\,$ns, $100\,$ns, $10\,\mu$s,
        $1\,$ms, $1\,$s --- on one time axis, because the generator spans
        eight decades. The marched flux is compared to the exact solution
        pointwise at seven elapsed times, both groups at each; and the two
        timescales, the $1-1/e$ time and the tail rate, are asserted
        against the eigenvalues of the same generator.""",
        expectation=r"""Both paths bounded by their own two equilibria and
        monotone --- raising thermal absorption removes neutrons from both
        groups --- and pointwise agreement inside
        $\Delta t/\tau$, the first-order error on the fastest mode
        present, with $\tau = 3.2\,\mu$s and $\Delta t$ the coarsest step
        taken while that mode is still alive. The tail rate is within
        $2\times10^{-4}$ of $\lambda_1$: the final approach is the
        longest-lived precursor group and nothing in the group structure
        of the flux.""",
        checks=recorded("mgk2/transition/"),
        figure=figure,
        caption=r"""Two-group flux transition, both groups, with the exact
        solution overlaid as open circles. \emph{Top}: the prompt collapse
        is over by $\sim100\,\mu$s and the delayed approach then takes
        minutes; the dotted and dashed lines are the two closed-form
        equilibria for each group. \emph{Bottom}: the pointwise relative
        error against the asserted bound. It peaks at
        $%.1g$ where the prompt modes are being resolved, falls to
        $10^{-10}$ once they have gone, and rises again on the delayed
        approach where the step is $1\,$s.""" % (error.max(),),
    )

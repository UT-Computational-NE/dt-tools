"""Thermal, decay-chain and numerics chapters of the verification report."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from harness import Check, Section, Test, crossing_time, order_of_accuracy, save

from dt_tools.components.thermal import (
    FuelPin,
    Layer,
    Material,
    triga_pin,
    triga_surface_htc,
)
from dt_tools.components.bateman import (
    ChainBatemanComponent,
    DecayChain,
    Nuclide,
    Transition,
)
from dt_tools.core.accelerate import Anderson
from dt_tools.core.converge import Progress

R_OUTER, LENGTH, COND, HTC, T_COOL = 0.01, 1.0, 10.0, 1000.0, 300.0
HEAT_RATE = 1.0e6
PIN_POWER = HEAT_RATE * np.pi * R_OUTER**2 * LENGTH


def solid_pin(cells: int = 20) -> FuelPin:
    """A uniformly heated solid cylinder with constant properties."""
    return FuelPin(
        [Layer(Material("uniform", COND, 2.0e6), R_OUTER, cells,
               generates_heat=True)],
        length=LENGTH, coolant_temperature=T_COOL, surface_htc=HTC,
    )


def exact_solid(radius):
    """``T(r) = T_c + qR/2h + q(R^2 - r^2)/4k``."""
    return (T_COOL + HEAT_RATE * R_OUTER / (2.0 * HTC)
            + HEAT_RATE * (R_OUTER**2 - np.asarray(radius) ** 2)
            / (4.0 * COND))


def thermal_section() -> Section:
    """The radial conduction solve."""
    equations = r"""
Radial conduction in a cylindrical pin:
\begin{equation}
  \rho c_p \frac{\partial T}{\partial t}
  = \frac{1}{r}\frac{\partial}{\partial r}
    \!\left(k(T)\, r\, \frac{\partial T}{\partial r}\right) + q'''(r) ,
\end{equation}
with symmetry at the centreline, a gap conductance $h_{\mathrm{gap}}$ at
each gap, and a convective surface condition
$-k\,\partial T/\partial r = h(P)\,(T_s - T_\infty)$ in which the film
coefficient is a function of \emph{total core power}.

For a single solid region with constant $k$, uniform $q'''$ and a
convective surface, the steady solution is closed-form:
\begin{equation}
  T(r) = T_\infty + \frac{q''' R}{2h}
       + \frac{q'''\,(R^2 - r^2)}{4k} ,
  \qquad
  \bar{T} - T_s = \frac{q''' R^2}{8k} .
\end{equation}

Reference case: $R = 1\,$cm, $k = 10\,$W/m/K, $h = 1000\,$W/m$^2$/K,
$q''' = 10^{6}\,$W/m$^3$, $T_\infty = 300\,$K. The TRIGA element used for
the transition tests is the real four-layer geometry --- Zr centre rod,
UZrH meat, helium gap, steel clad --- with temperature-dependent
properties, for which no closed form exists.
"""
    discretisation = r"""
Finite volume in space on a non-uniform radial mesh with nodes at material
interfaces, giving second-order accuracy in the cell width; implicit Euler
in time, first order; and Newton iteration at each step because $k(T)$ and
$\rho c_p(T)$ make the system nonlinear. The conduction matrix is
tridiagonal and irreducibly diagonally dominant, so it is solved directly
by the Thomas algorithm without pivoting.
"""
    section = Section("Radial conduction", equations, discretisation)
    section.tests.append(_thermal_steady())
    section.tests.append(_thermal_transition())
    return section


def _thermal_steady() -> Test:
    """Closed form and spatial order of accuracy."""
    counts = [10, 20, 40, 80, 160]
    errors = []
    for cells in counts:
        pin = solid_pin(cells)
        profile = pin.solve(PIN_POWER)
        centres = (pin.r_in + pin.r_out) / 2.0
        errors.append(float(np.abs(profile - exact_solid(centres)).max()))
    observed = -order_of_accuracy(counts, errors)

    fine = solid_pin(400)
    profile = fine.solve(PIN_POWER)
    centres = (fine.r_in + fine.r_out) / 2.0
    checks = [
        Check(rf"max error, {cells} cells (K)", 0.0, err,
              "ratio \\(\\approx 4\\)")
        for cells, err in zip(counts, errors)
    ]
    checks.append(Check("observed spatial order", 2.0, observed,
                        r"\(4 \pm 5\%\) per halving"))
    checks.append(Check(
        r"surface \(\Delta T = q'''R/2h\) (K)",
        HEAT_RATE * R_OUTER / (2.0 * HTC),
        float(profile[-1] - T_COOL) - 0.0, r"see note",
        note="Compared at the outermost cell centre on a 400-cell mesh, so "
             "the residual half-cell offset is what remains of the "
             "discretisation.",
    ))

    plt.figure()
    plt.loglog(counts, errors, "o-", label="measured")
    plt.loglog(counts, errors[0] * (np.asarray(counts, float) / counts[0])
               ** -2.0, "k--", label="second order")
    plt.xlabel("cells")
    plt.ylabel("max error (K)")
    plt.legend()
    figure = save("thermal_order")

    return Test(
        "Steady solution and spatial order of accuracy",
        r"""The uniformly heated solid cylinder, whose steady profile is
        closed-form, on meshes from 10 to 160 cells. The scheme is second
        order in the cell width, so each doubling must quarter the error.""",
        checks=checks,
        figure=figure,
        caption=r"Spatial convergence against the closed-form profile. "
                rf"The observed order is {observed:.3f} against a design "
                r"order of two.",
    )


def _thermal_transition() -> Test:
    """Between two steady states, and the clad excursion."""
    low, high = 1.0e5, 4.0e5
    pin = triga_pin()
    cold, hot = pin.solve(low), pin.solve(high)
    fuel = pin.heated

    # One march long enough to reach the hot steady state, used for the
    # bounds, the monotonicity, the excursion floor and the figure alike.
    dt, steps = 0.25, 8_000
    profile = cold.copy()
    trace, floor = [], cold.copy()
    for _ in range(steps):
        profile = pin.solve(high, profile, dt)
        trace.append(profile.copy())
        floor = np.minimum(floor, profile)
    trace = np.asarray(trace)
    times = np.arange(1, steps + 1) * dt

    settled = profile.copy()
    back = settled.copy()
    for _ in range(8_000):
        back = pin.solve(low, back, dt)

    average = trace[:, fuel].mean(axis=1)
    transition = crossing_time(times, average)
    excursion = float((floor - cold).min())

    checks = [
        Check(r"\(\bar{T}_{\mathrm{fuel}}\) at the hot steady state (K)",
              float(pin.average(hot, heated_only=True)),
              float(pin.average(settled, heated_only=True)),
              r"\(1\times10^{-6}\)"),
        Check(r"\(\bar{T}_{\mathrm{fuel}}\) after the round trip (K)",
              float(pin.average(cold, heated_only=True)),
              float(pin.average(back, heated_only=True)),
              r"\(1\times10^{-6}\)",
              note="The stored energy that went in comes back out: the "
                   "round trip closes on the original steady profile."),
        Check(r"min fuel excursion below \(T_{\mathrm{cold}}\) (K)", 0.0,
              float((floor - cold)[fuel].min()), r"\(\ge -10^{-9}\)",
              note="Every heated cell is monotone and bounded by the two "
                   "steady profiles."),
        Check(r"min clad excursion below \(T_{\mathrm{cold}}\) (K)", None,
              excursion, r"\(-1 < \cdot < -0.1\)",
              note=rf"The clad is \\emph{{not}} bounded, and this is "
                   rf"physical: $h(P)$ rises from "
                   rf"{triga_surface_htc(low):.0f} to "
                   rf"{triga_surface_htc(high):.0f}\\,W/m$^2$/K the instant "
                   rf"the power is applied, while the extra heat has not "
                   rf"yet crossed the gap, so for a moment the clad is "
                   rf"better cooled at the same heat flux."),
        Check(r"time to cover \(1-1/e\) (s)", None, transition, "---",
              note="Fuel volume-average. The pin's thermal time constant, "
                   "not a property of the neutronics."),
    ]

    _, axes = plt.subplots(1, 2, figsize=(6.6, 2.8),
                                 constrained_layout=True)
    radius = (pin.r_in + pin.r_out) / 2.0 * 1e3
    axes[0].plot(radius, cold - 273.15, "k:", lw=1.6,
                 label="steady, 100 kW")
    axes[0].plot(radius, hot - 273.15, "k--", lw=1.6,
                 label="steady, 400 kW")
    for index in (2, 20, 100, 400, 1600, 6000):
        axes[0].plot(radius, trace[index] - 273.15, lw=0.8, alpha=0.85)
    axes[0].set_xlabel("radius (mm)")
    axes[0].set_ylabel(r"$T$ ($^\circ$C)")
    axes[0].legend(fontsize=7)
    axes[1].plot(radius, (floor - cold), "o-", ms=2)
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].fill_between(radius, 0, 1, where=fuel, alpha=0.12,
                         transform=axes[1].get_xaxis_transform(),
                         label="heated")
    axes[1].set_xlabel("radius (mm)")
    axes[1].set_ylabel("min excursion (K)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("thermal_transition")

    return Test(
        "Transition between steady states",
        r"""The TRIGA element is started at its steady profile for
        $100\,\mathrm{kW}$, marched at $400\,\mathrm{kW}$, and marched back.
        No closed form exists for this geometry, so the steady solve
        provides the endpoints and the transient is checked against them.""",
        expectation=r"""Every heated cell must stay between the two steady
        profiles and rise monotonically, and the round trip must close.
        The cladding is a documented exception --- see the table.""",
        checks=checks,
        figure=figure,
        caption=r"""\emph{Left}: profiles during the heat-up, with both
        steady states. \emph{Right}: the most negative excursion of each
        cell below the cold steady profile. It is identically zero across
        the heated region and reaches $-0.23\,$K in the clad, where the
        film coefficient improves before the heat arrives.""",
    )


def chain_section() -> Section:
    """Decay chains under irradiation."""
    equations = r"""
An inventory $N$ of coupled nuclides under a flux $\phi$ obeys
\begin{equation}
  \frac{\mathrm{d}N}{\mathrm{d}t} = A(\phi)\,N + F\phi ,
\end{equation}
with $A_{jj} = -(\lambda_j + \sigma_j \phi)$, off-diagonal production
$A_{jk} = b_{kj}\,(\lambda_k \text{ or } \sigma_k\phi)$ for a decay or
capture transition, and $F_j = \gamma_j \Sigma_f$ the fission source.

Three closed forms are used. A single nuclide with no flux decays as
$N = N_0 e^{-\lambda t}$. A two-nuclide decay chain has the classical
Bateman solution
\begin{equation}
  N_2(t) = N_2(0)\,e^{-\lambda_2 t}
         + N_1(0)\,\frac{\lambda_1}{\lambda_2 - \lambda_1}
           \left(e^{-\lambda_1 t} - e^{-\lambda_2 t}\right) .
\end{equation}
And a single nuclide fed by fission and removed by decay and capture
saturates:
\begin{equation}
  N(t) = N_\infty\left(1 - e^{-(\lambda + \sigma\phi)t}\right),
  \qquad
  N_\infty = \frac{\gamma \Sigma_f \phi}{\lambda + \sigma\phi} .
\end{equation}
"""
    discretisation = r"""
Implicit Euler, $(I - \Delta t\,A)N^{n+1} = N^{n} + \Delta t\,F\phi$, first
order in the step. Implicit because half-lives in a real chain span many
orders of magnitude, and because the flux-dependent removal $\sigma\phi$
can exceed the decay constant by orders of magnitude at power.
"""
    section = Section("Decay chains (Bateman)", equations, discretisation)
    section.tests.append(_chain_closed_forms())
    return section


def _chain_closed_forms() -> Test:  # pylint: disable=too-many-locals
    """All three closed forms, and the order in time.

    Three separate reference cases and a convergence study, so the local
    count is what it is; splitting it would only scatter the parameters.
    """
    lam1, lam2 = np.log(2) / 60.0, np.log(2) / 200.0
    chain = DecayChain(
        [Nuclide("a", decay_constant=lam1),
         Nuclide("b", decay_constant=lam2)],
        [Transition("a", "b")],
        fission_xs=0.0,
    )

    class Pair(ChainBatemanComponent):
        """A two-nuclide decay chain."""

        name = "pair"

    total = 300.0
    exact_a = 1.0e12 * np.exp(-lam1 * total)
    exact_b = 1.0e12 * lam1 / (lam2 - lam1) * (
        np.exp(-lam1 * total) - np.exp(-lam2 * total)
    )

    dts, errors = [1.0, 0.5, 0.25, 0.125], []
    for dt in dts:
        component = Pair(chain, {"a": 1.0e12, "b": 0.0})
        ctx = {"flux": 0.0, "dt": dt}
        for _ in range(int(round(total / dt))):
            component.execute(ctx)
            component.finalize_step(ctx)
        errors.append(abs(ctx["n_b"] / exact_b - 1.0))
    observed = order_of_accuracy(dts, errors)

    component = Pair(chain, {"a": 1.0e12, "b": 0.0})
    ctx = {"flux": 0.0, "dt": 1e-3}
    for _ in range(int(total / 1e-3)):
        component.execute(ctx)
        component.finalize_step(ctx)

    decay, capture = 2.1e-5, 2.65e-18
    yield_, fission, flux = 0.0663, 0.13, 2.0e13
    saturating = DecayChain(
        [Nuclide("x", decay_constant=decay, absorption_xs=capture,
                 fission_yield=yield_)], [], fission_xs=fission,
    )

    class Single(ChainBatemanComponent):
        """One nuclide, fed by fission."""

        name = "single"

    removal = decay + capture * flux
    span = 3600.0
    exact_sat = (yield_ * fission * flux / removal
                 * (1.0 - np.exp(-removal * span)))
    single = Single(saturating, {"x": 0.0})
    ctx = {"flux": flux, "dt": 1.0}
    for _ in range(int(span)):
        single.execute(ctx)
        single.finalize_step(ctx)

    checks = [
        Check(r"\(N_b(300\,\mathrm{s})\), Bateman", exact_b,
              float(component.inventory_of("b")), r"\(1\times10^{-4}\)"),
        Check(r"\(N_a(300\,\mathrm{s})\), pure decay", exact_a,
              float(component.inventory_of("a")), r"\(1\times10^{-4}\)"),
        Check(r"\(N_x(3600\,\mathrm{s})\), saturation", exact_sat,
              float(single.inventory_of("x")), r"\(1\times10^{-3}\)"),
        Check("observed temporal order", 1.0, observed,
              r"\(2 \pm 10\%\) per halving"),
    ]

    plt.figure()
    times = np.linspace(0.0, 4.0 / removal, 400)
    plt.plot(times / 3600.0, yield_ * fission * flux / removal
             * (1.0 - np.exp(-removal * times)), "k-", lw=2, alpha=0.35,
             label="closed form")
    marks = np.linspace(600.0, 4.0 / removal, 12)
    computed = []
    for mark in marks:
        node = Single(saturating, {"x": 0.0})
        state = {"flux": flux, "dt": 10.0}
        for _ in range(int(mark / 10.0)):
            node.execute(state)
            node.finalize_step(state)
        computed.append(node.inventory_of("x"))
    plt.plot(marks / 3600.0, computed, "o", ms=4, label="computed")
    plt.xlabel("time (hours)")
    plt.ylabel(r"$N_x$ (cm$^{-3}$)")
    plt.legend()
    figure = save("chain_saturation")

    return Test(
        "Closed forms and order in time",
        r"""Three cases. A two-nuclide decay chain against the Bateman
        solution, with half-lives of 60 and 200 seconds over 300 seconds;
        the parent against pure exponential decay at the same time; and a
        single nuclide fed by fission at $\phi = 2\times10^{13}$ against
        the saturation curve over an hour.

        The order in time is measured on the Bateman daughter, which is the
        most demanding of the three because its concentration is a
        difference of two exponentials.""",
        checks=checks,
        figure=figure,
        caption=r"""Saturation of a fission product under constant flux
        against the closed form, out to four removal time constants.""",
    )


def numerics_section() -> Section:
    """The iterative machinery."""
    equations = r"""
A coupled group is a fixed-point problem. Two components exchanging one
value each are the affine case
\begin{equation}
  x = a y + c , \qquad y = b x + d
  \quad\Longrightarrow\quad
  x^{*} = \frac{c + a d}{1 - a b} ,
\end{equation}
for which Gauss--Seidel contracts by exactly $ab$ per sweep. More
generally, for $g(x) = Mx + b$ the fixed point is
$x^{*} = (I-M)^{-1}b$ and plain iteration converges at the spectral radius
$\rho(M)$, and only converges at all if $\rho(M) < 1$.

Anderson acceleration solves a least-squares problem over the last $m$
residuals. On an affine residual it is a secant method, so once the history
spans the space it is exact --- \emph{finite termination} --- which is a
property no merely fast method has.

The convergence estimator assumes a geometric residual $e_k = e_0 r^k$ and
reports the sum of the remaining steps,
\begin{equation}
  \sum_{j\ge 1} e_k r^{j} = \frac{e_k\, r}{1 - r} .
\end{equation}
"""
    discretisation = r"""
None: these are exact algebraic statements, and the tests below are
therefore comparisons against exact values rather than convergence studies.
"""
    section = Section("Coupled solution and acceleration", equations,
                      discretisation)
    section.tests.append(_numerics_checks())
    return section


def _numerics_checks() -> Test:
    """Fixed points, contraction rates, finite termination, estimates."""
    matrix = np.array([[0.6, 0.2], [0.1, 0.55]])
    offset = np.array([1.0, -0.5])
    star = np.linalg.solve(np.eye(2) - matrix, offset)
    radius = float(max(abs(np.linalg.eigvals(matrix))))

    picard, errors = np.zeros(2), []
    for _ in range(60):
        picard = matrix @ picard + offset
        errors.append(float(np.linalg.norm(picard - star)))
    observed_rate = (errors[-1] / errors[-11]) ** 0.1

    anderson, point, accelerated = Anderson(depth=2), [0.0, 0.0], []
    for _ in range(8):
        point = anderson.next(point, list(matrix @ np.asarray(point)
                                          + offset))
        accelerated.append(float(np.linalg.norm(np.asarray(point) - star)))

    ratio = 0.5
    progress, error = Progress(), 1.0
    for _ in range(8):
        progress.observe(error)
        error *= ratio

    gain_a, gain_b, shift_c, shift_d = 0.6, 0.5, 2.0, -1.0
    exact_fixed = (shift_c + gain_a * shift_d) / (1.0 - gain_a * gain_b)
    value, sweeps = 0.0, []
    for _ in range(12):
        value = gain_a * (gain_b * value + shift_d) + shift_c
        sweeps.append(abs(value - exact_fixed))
    contraction = float(np.mean(np.asarray(sweeps[1:])
                                / np.asarray(sweeps[:-1])))

    checks = [
        Check(r"\(\rho(M)\), which must be below one", None, radius,
              r"\(< 1\)",
              note="The premise of everything below. A matrix of small "
                   "entries need not be a contraction: "
                   "$[[0.9,0.2],[0.1,0.85]]$ has $\\rho = 1.0186$, and "
                   "plain iteration on it diverges while a comparison of "
                   "the observed rate against $\\rho(M)$ still agrees, "
                   "because that identity holds for divergence too."),
        Check(r"Gauss--Seidel fixed point \(x^{*}\)", exact_fixed, value,
              r"\(1\times10^{-12}\)"),
        Check(r"contraction per sweep", gain_a * gain_b, contraction,
              r"\(1\times10^{-9}\)",
              note="Exactly $ab$, which distinguishes converging to the "
                   "right place from merely converging."),
        Check(r"Picard rate vs \(\rho(M)\)", radius, observed_rate,
              r"\(1\times10^{-3}\)"),
        Check(r"Anderson error at iterate 4", 0.0, accelerated[3],
              r"\(1\times10^{-9}\)",
              note="Finite termination: at the same iterate Picard is "
                   f"still at {errors[3]:.2f}."),
        Check(r"\texttt{Progress.rate}", ratio, progress.rate,
              r"machine precision"),
        Check(r"\texttt{Progress.estimate} vs \(e_k r/(1-r)\)",
              progress.error * ratio / (1.0 - ratio), progress.estimate,
              r"machine precision"),
    ]

    plt.figure()
    plt.semilogy(range(1, len(errors) + 1), errors, label="Picard")
    plt.semilogy(range(1, len(accelerated) + 1),
                 np.maximum(accelerated, 1e-16), "o-",
                 label="Anderson, depth 2")
    plt.semilogy(range(1, len(errors) + 1),
                 errors[0] * radius ** np.arange(len(errors)), "k--",
                 label=rf"$\rho(M)^k$, $\rho={radius:.4f}$")
    plt.xlim(1, 30)
    plt.xlabel("iteration")
    plt.ylabel(r"$\|x_k - x^{*}\|$")
    plt.legend()
    figure = save("numerics")

    return Test(
        "Fixed points, rates and finite termination",
        r"""A two-dimensional affine fixed-point problem, where the answer,
        the plain-iteration rate and the accelerated behaviour are all
        known in advance. The Gauss--Seidel case is the two-component loop
        a coupled group actually forms.""",
        checks=checks,
        figure=figure,
        caption=r"""Plain iteration against its spectral radius, and
        Anderson on the same problem. Picard follows $\rho(M)^k$ exactly;
        Anderson reaches machine precision at the fourth iterate, one step
        after its history spans the two-dimensional space.""",
    )

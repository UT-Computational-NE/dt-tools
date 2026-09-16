"""Thermal, decay-chain and numerics chapters of the verification report."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from harness import Section, Test, recorded, save

from dt_tools.components.thermal import triga_pin

# pylint: disable=import-error
from tests.reference import (
    LAMBDA_A,
    LAMBDA_B,
    PIN_COND,
    PIN_COOLANT,
    PIN_HTC,
    PIN_POWER,
    PIN_RADIUS,
    X_FISSION,
    X_YIELD,
    anderson_errors,
    cell_centres,
    exact_solid,
    march_chain,
    march_pin,
    picard_errors,
    removal_rate,
    saturating_component,
    saturation_equilibrium,
    solid_pin,
    spectral_radius,
)
from tests.reference.thermal import (
    composite_pin,
    composite_power,
    composite_profile,
    lumped_cooling,
    lumped_heating,
    lumped_pin,
    lumped_steady,
    lumped_tau,
)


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

Reference case: $R = %g\,$cm, $k = %g\,$W/m/K, $h = %g\,$W/m$^2$/K,
$q''' = 10^{6}\,$W/m$^3$, $T_\infty = %g\,$K. The TRIGA element used for
the transition tests is the real four-layer geometry --- Zr centre rod,
UZrH meat, helium gap, steel clad --- with temperature-dependent
properties, for which no closed form exists.
""" % (PIN_RADIUS * 100, PIN_COND, PIN_HTC, PIN_COOLANT)
    discretisation = r"""
Finite volume in space on a non-uniform radial mesh with nodes at material
interfaces, giving second-order accuracy in the cell width; implicit Euler
in time, first order; and Newton iteration at each step because $k(T)$ and
$\rho c_p(T)$ make the system nonlinear. The conduction matrix is
tridiagonal and irreducibly diagonally dominant, so it is solved directly
by the Thomas algorithm without pivoting.

Cell values sit at cell centres, so a comparison at the surface has to say
where it is taken. The wall temperature is recovered from the surface heat
flow rather than by extrapolating the profile, which removes the half-cell
offset entirely --- and makes the surface drop below exact on a ten-cell
mesh as well as on a fine one.
"""
    section = Section("Radial conduction", equations, discretisation)
    section.tests.append(_thermal_steady())
    section.tests.append(_thermal_transition())
    section.tests.append(_thermal_lumped())
    section.tests.append(_thermal_richardson())
    section.tests.append(_thermal_composite())
    return section


def _thermal_lumped() -> Test:
    """The lumped-capacitance limit, and its order in time."""
    dts = [float(check.key.rsplit("=", 1)[1])
           for check in recorded("thermal/order_time/error/dt=")]
    errors = [check.computed for check in recorded("thermal/order_time/error/dt=")]
    slope = recorded("thermal/order_time/slope")[0].computed

    pin = lumped_pin()
    tau = lumped_tau()
    times = np.linspace(0.0, 80.0, 400)
    cooling_closed = lumped_cooling(times, 600.0)
    power = 5.0e4
    t_ss = lumped_steady(power)
    heating_closed = lumped_heating(times, 300.0, t_ss)

    marks = np.array([5.0, 10.0, 20.0, 40.0, 80.0])
    dt = 0.02

    def march(power_value, start):
        profile = np.full(pin.cells, start)
        out = []
        wanted = {int(round(m / dt)) for m in marks}
        for index in range(1, int(round(marks[-1] / dt)) + 1):
            profile = pin.solve(power_value, profile, dt)
            if index in wanted:
                out.append(pin.average(profile))
        return np.array(out)

    cooling_marks = march(0.0, 600.0)
    heating_marks = march(power, pin.coolant_temperature)

    _, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), constrained_layout=True)
    axes[0].plot(times, cooling_closed, "k-", lw=2, alpha=0.35,
                 label="closed form")
    axes[0].plot(marks, cooling_marks, "o", ms=4, label="computed")
    axes[0].plot(times, heating_closed, "k-", lw=2, alpha=0.35)
    axes[0].plot(marks, heating_marks, "s", ms=4, label="computed, heating")
    axes[0].axhline(pin.coolant_temperature, color="0.6", ls=":", lw=1)
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel(r"$\bar{T}$ (K)")
    axes[0].legend(fontsize=7)
    axes[1].loglog(dts, errors, "o-", label="measured")
    axes[1].loglog(dts, errors[0] * np.asarray(dts) / dts[0], "k--",
                   label="first order")
    axes[1].set_xlabel(r"$\Delta t$ (s)")
    axes[1].set_ylabel("relative error")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("thermal_lumped")

    return Test(
        "Lumped-capacitance limit",
        rf"""A solid cylinder with $hR/k \sim 10^{{-4}}$ -- so dilute in
        conductivity relative to its surface conductance that it has no
        internal gradient worth resolving -- run through \texttt{{FuelPin}}
        exactly as any other pin, with $\tau = \rho c_p R / 2h = {tau:.1f}
        \,$s here. Two cases: a step to no heat from a uniform
        $T_0 = 600\,$K, and a heat step from the coolant temperature to a
        new steady state.""",
        expectation=r"""$T(t) = T_\infty + (T_0-T_\infty)e^{-t/\tau}$ and
        $T(t) = T_{ss} - (T_{ss}-T_0)e^{-t/\tau}$, compared pointwise at
        five times spanning a quarter of $\tau$ to four $\tau$; and
        implicit Euler's own first-order bias, measured directly against
        the closed form with no reference march needed.""",
        checks=(recorded("thermal/lumped/") + recorded("thermal/order_time/")),
        figure=figure,
        caption=rf"""\emph{{Left}}: volume-average temperature against the
        lumped closed form, cooling and heating. \emph{{Right}}: temporal
        convergence against the closed form directly. The observed order is
        {slope:.3f} against a design order of one.""",
    )


def _thermal_richardson() -> Test:
    """Richardson extrapolation, where the TRIGA transient has no closed form."""
    low, high = 1.0e5, 4.0e5
    dt, window = 0.5, 40.0
    pin = triga_pin()
    cold = pin.solve(low)

    def march(step):
        profile = cold.copy()
        steps = int(round(window / step))
        trace = np.empty(steps)
        for index in range(steps):
            profile = pin.solve(high, profile, step)
            trace[index] = pin.average(profile, heated_only=True)
        return trace

    coarse, mid, fine = march(dt), march(dt / 2.0), march(dt / 4.0)
    mid_at_coarse = mid[1::2]
    fine_at_mid = fine[1::2]
    richardson_1 = 2.0 * mid_at_coarse - coarse
    richardson_2 = 2.0 * fine_at_mid - mid
    times_coarse = np.arange(1, len(coarse) + 1) * dt
    times_mid = np.arange(1, len(mid) + 1) * (dt / 2.0)

    ratio = recorded("thermal/richardson/raw-diff")[0].computed / (
        recorded("thermal/richardson/extrapolated-diff")[0].computed
    )
    order_slope = recorded("thermal/richardson/order/slope")[0].computed

    _, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), constrained_layout=True)
    axes[0].plot(times_coarse, coarse, label=r"$T(\Delta t)$", lw=1.2)
    axes[0].plot(times_mid, mid, label=r"$T(\Delta t/2)$", lw=1.2)
    axes[0].plot(times_coarse, richardson_1, "k--",
                 label=r"$T_R(\Delta t,\Delta t/2)$")
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel(r"$\bar{T}_{\mathrm{fuel}}$ (K)")
    axes[0].legend(fontsize=6)
    axes[1].semilogy(times_coarse,
                      np.abs(coarse - mid_at_coarse), label="raw, dt vs dt/2")
    axes[1].semilogy(times_coarse,
                      np.abs(richardson_1 - richardson_2[1::2]),
                      label="Richardson vs Richardson")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("|difference| (K)")
    axes[1].legend(fontsize=6)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("thermal_richardson")

    return Test(
        "Richardson-extrapolated reference for the TRIGA transient",
        r"""The real four-layer element has no closed-form transient, so
        the same $100\,\mathrm{kW}\to400\,\mathrm{kW}$ step used in the
        transition test is marched at three step sizes and combined,
        $T_R = 2T(\Delta t/2) - T(\Delta t)$, which cancels implicit
        Euler's leading error term and estimates the exact transient to
        $O(\Delta t^2)$. $h(P)$ makes the problem nonlinear in the state,
        but the extrapolation only assumes a smooth first-order local
        truncation error, which a Newton-converged step of a smooth
        nonlinear scheme still has.""",
        expectation=r"""The two extrapolations, from $(\Delta t,\Delta
        t/2)$ and $(\Delta t/2,\Delta t/4)$, must agree far better than the
        raw traces one refinement apart do -- observed factor """
        + f"{ratio:.0f}" + r""" here. Comparing the raw $\Delta t/4$ trace
        to the finer extrapolation isolates its own first-order error,
        predictable from the coarser pair's constant. And the order from
        all three raw traces, against the finest extrapolation standing in
        for the exact solution, must be one.""",
        checks=(recorded("thermal/richardson/raw-diff")
                + recorded("thermal/richardson/extrapolated-diff")
                + recorded("thermal/richardson/agreement")
                + recorded("thermal/richardson/deviation")
                + recorded("thermal/richardson/order/")),
        figure=figure,
        caption=rf"""\emph{{Left}}: the fuel volume-average trace at
        $\Delta t$ and $\Delta t/2$, with their Richardson extrapolation.
        \emph{{Right}}: the raw difference between traces one refinement
        apart against the difference between the two extrapolations, on a
        log axis -- the gap between the curves is the order gained by
        extrapolating. The observed order from the three raw traces is
        {order_slope:.3f} against a design order of one.""",
    )


def _thermal_composite() -> Test:
    """The fuel/gap/clad closed form, and its order in the mesh."""
    counts = [int(check.key.rsplit("=", 1)[1])
              for check in recorded("thermal/composite/error/cells=")]
    errors = [check.computed
              for check in recorded("thermal/composite/error/cells=")]
    slope = recorded("thermal/composite/slope")[0].computed

    pin = composite_pin(40, 40)
    profile = pin.solve(composite_power())
    radius = (pin.r_in + pin.r_out) / 2.0

    _, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), constrained_layout=True)
    axes[0].plot(radius * 1e3, composite_profile(radius), "k-", lw=2,
                 alpha=0.35, label="closed form")
    axes[0].plot(radius * 1e3, profile, "o", ms=3, label="computed, 40+40 cells")
    axes[0].set_xlabel("radius (mm)")
    axes[0].set_ylabel(r"$T$ (K)")
    axes[0].legend(fontsize=7)
    axes[1].loglog(counts, errors, "o-", label="measured")
    axes[1].loglog(counts, errors[0] * (np.asarray(counts, float)
                                        / counts[0]) ** -2.0,
                   "k--", label="second order")
    axes[1].set_xlabel("cells per region")
    axes[1].set_ylabel("max error (K)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("thermal_composite")

    return Test(
        "Composite fuel/gap/clad steady state",
        r"""A heated fuel cylinder, a gap conductance, and an unheated clad
        annulus behind a convective surface -- the whole series of
        resistances at once, rather than the gap and the clad checked
        separately as they are in \texttt{test\_thermal.py}. The mesh is
        refined from 10 to 160 cells per region.""",
        expectation=r"""$T(r)$ matches the composite closed form cell by
        cell, second order in the cell width: an error ratio of four per
        doubling and a slope of two. Also checked: the steady solve
        conserves energy, since this is also what the clad-excursion story
        in the transition test relies on being a correctly solved steady
        state.""",
        checks=(recorded("thermal/composite/error/")
                + recorded("thermal/composite/ratio")
                + recorded("thermal/composite/slope")
                + recorded("thermal/composite/energy-balance")),
        figure=figure,
        caption=rf"""\emph{{Left}}: the computed profile against the
        composite closed form, 40 cells per region. \emph{{Right}}: spatial
        convergence. The observed order is {slope:.3f} against a design
        order of two.""",
    )


def _thermal_steady() -> Test:
    """Closed form and spatial order of accuracy."""
    checks = recorded("pin/steady/")
    counts = [int(check.key.rsplit("=", 1)[1])
              for check in recorded("pin/steady/error/cells=")]
    errors = [check.computed for check in recorded("pin/steady/error/cells=")]
    slope = recorded("pin/steady/slope")[0].computed

    pin = solid_pin(40)
    profile = pin.solve(PIN_POWER)
    radius = cell_centres(pin)

    _, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), constrained_layout=True)
    axes[0].plot(radius * 1e3, exact_solid(radius), "k-", lw=2, alpha=0.35,
                 label="closed form")
    axes[0].plot(radius * 1e3, profile, "o", ms=3, label="computed, 40 cells")
    axes[0].set_xlabel("radius (mm)")
    axes[0].set_ylabel(r"$T$ (K)")
    axes[0].legend(fontsize=7)
    axes[1].loglog(counts, errors, "o-", label="measured")
    axes[1].loglog(counts, errors[0] * (np.asarray(counts, float)
                                        / counts[0]) ** -2.0,
                   "k--", label="second order")
    axes[1].set_xlabel("cells")
    axes[1].set_ylabel("max error (K)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure = save("thermal_order")

    return Test(
        "Steady solution and spatial order of accuracy",
        r"""The uniformly heated solid cylinder, whose steady profile is
        closed-form, on meshes from 10 to 160 cells. The scheme is second
        order in the cell width, so each doubling must quarter the error.
        The surface drop and the centreline are compared separately,
        because they are where a boundary condition goes wrong without
        moving the interior much.""",
        expectation=r"""$\max_j |T_j - T(r_j)| = O(h^2)$ at the cell
        centres, an error ratio of four per doubling, and a slope of two in
        the cell width. The surface drop is $q'''R/2h$ exactly, at any
        mesh, because the wall temperature comes from the heat flow.""",
        checks=checks,
        figure=figure,
        caption=r"""\emph{Left}: the computed profile against the closed
        form on a 40-cell mesh. \emph{Right}: spatial convergence. The
        observed order is """ + f"{slope:.3f}" + r""" against a design
        order of two.""",
    )


def _thermal_transition() -> Test:
    """Between two steady states, and the clad excursion."""
    low, high = 1.0e5, 4.0e5
    pin = triga_pin()
    cold, hot = pin.solve(low), pin.solve(high)
    fuel = pin.heated
    dt, steps = 0.25, 8_000
    trace = march_pin(pin, cold, high, dt, steps)
    floor = np.minimum(trace.min(axis=0), cold)

    _, axes = plt.subplots(1, 2, figsize=(6.2, 2.8), constrained_layout=True)
    radius = cell_centres(pin) * 1e3
    axes[0].plot(radius, cold - 273.15, "k:", lw=1.6, label="steady, 100 kW")
    axes[0].plot(radius, hot - 273.15, "k--", lw=1.6, label="steady, 400 kW")
    for index in (2, 20, 100, 400, 1600, 6000):
        axes[0].plot(radius, trace[index] - 273.15, lw=0.8, alpha=0.85)
    axes[0].set_xlabel("radius (mm)")
    axes[0].set_ylabel(r"$T$ ($^\circ$C)")
    axes[0].legend(fontsize=7)
    axes[1].plot(radius, floor - cold, "o-", ms=2)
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
        profiles and rise monotonically, and the round trip must close ---
        the stored energy that went in has to come back out. The cladding
        is a documented exception; see the table.""",
        checks=recorded("pin/transition/"),
        figure=figure,
        caption=r"""\emph{Left}: profiles during the heat-up, with both
        steady states. \emph{Right}: the most negative excursion of each
        cell below the cold steady profile. It is identically zero across
        the heated region and reaches """
        + f"${float((floor - cold).min()):.2f}" + r"""\,$K in the clad,
        where the film coefficient improves before the heat arrives.""",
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

Parameters: half-lives of 60 and 200 seconds for the pair
($\lambda_1 = %.5f$, $\lambda_2 = %.5f\,$s$^{-1}$), and for the saturating
nuclide $\gamma = %g$, $\Sigma_f = %g\,$cm$^{-1}$,
$\lambda = 2.1\times10^{-5}\,$s$^{-1}$ and
$\sigma = 2.65\times10^{-18}\,$cm$^2$.
""" % (LAMBDA_A, LAMBDA_B, X_YIELD, X_FISSION)
    discretisation = r"""
Implicit Euler, $(I - \Delta t\,A)N^{n+1} = N^{n} + \Delta t\,F\phi$, first
order in the step. Implicit because half-lives in a real chain span many
orders of magnitude, and because the flux-dependent removal $\sigma\phi$
can exceed the decay constant by orders of magnitude at power.
"""
    section = Section("Decay chains (Bateman)", equations, discretisation)
    section.tests.append(_chain_closed_forms())
    section.tests.append(_chain_order())
    section.tests.append(_chain_ensemble())
    return section


def _chain_closed_forms() -> Test:
    """Bateman, pure decay and saturation."""
    flux = 2.0e13
    removal = removal_rate(flux)
    times = np.linspace(0.0, 4.0 / removal, 400)
    marks = np.linspace(600.0, 4.0 / removal, 12)
    computed = []
    for mark in marks:
        component = saturating_component()
        march_chain(component, flux, 10.0, int(mark / 10.0))
        computed.append(component.inventory_of("x"))

    plt.figure()
    plt.plot(times / 3600.0, saturation_equilibrium(flux)
             * (1.0 - np.exp(-removal * times)), "k-", lw=2, alpha=0.35,
             label="closed form")
    plt.plot(marks / 3600.0, computed, "o", ms=4, label="computed")
    plt.xlabel("time (hours)")
    plt.ylabel(r"$N_x$ (cm$^{-3}$)")
    plt.legend()
    figure = save("chain_saturation")

    return Test(
        "Closed forms",
        r"""Three cases. A two-nuclide decay chain against the Bateman
        solution, with half-lives of 60 and 200 seconds over 300 seconds;
        the parent against pure exponential decay at the same time; and a
        single nuclide fed by fission at $\phi = 2\times10^{13}$ against
        the saturation curve over an hour.

        The parent carries the loosest tolerance of the three, which is the
        opposite of what one would guess. A pure exponential accumulates
        the scheme's first-order bias over the whole span,
        $\lambda^2 t \Delta t/2$, while the daughter's error is a
        difference of two such biases and partly cancels.""",
        checks=recorded("chain/bateman/") + recorded("chain/saturation/"),
        figure=figure,
        caption=r"""Saturation of a fission product under constant flux
        against the closed form, out to four removal time constants. Each
        marker is a separate march from an empty start.""",
    )


def _chain_order() -> Test:
    """Order in time, on the Bateman daughter."""
    dts = [float(check.key.rsplit("=", 1)[1])
           for check in recorded("chain/order/error/dt=")]
    errors = [check.computed for check in recorded("chain/order/error/dt=")]
    slope = recorded("chain/order/slope")[0].computed

    plt.figure()
    plt.loglog(dts, errors, "o-", label="measured")
    plt.loglog(dts, errors[0] * np.asarray(dts) / dts[0], "k--",
               label="first order")
    plt.xlabel(r"$\Delta t$ (s)")
    plt.ylabel(r"relative error in $N_b$ at $t=300\,$s")
    plt.legend()
    figure = save("chain_order")

    return Test(
        "Order in time",
        r"""Measured on the Bateman daughter, which is the most demanding
        of the three closed forms because its inventory is a difference of
        two exponentials: the leading error terms partly cancel, so the
        asymptotic rate is approached from below and a coarse study
        understates the order.""",
        expectation=r"""First order in the step: an error ratio of two per
        halving and a slope of one, both asserted.""",
        checks=recorded("chain/order/"),
        figure=figure,
        caption=r"Temporal convergence of the Bateman daughter. The "
                rf"observed order is {slope:.3f} against a design order of "
                r"one.",
    )


def _chain_ensemble() -> Test:
    """A scattered ensemble, member by member."""
    return Test(
        "Scattered ensemble",
        r"""Four chains in one ensemble, each under its own flux, each
        against its own closed form. The equilibrium
        $N_\infty = \gamma\Sigma_f\phi/(\lambda + \sigma\phi)$ saturates in
        the flux while the fission source does not, so the ensemble is
        nonlinear: driving it with the mean flux gives a different total,
        and the last row asserts that it does. That is what makes this a
        test of the scatter rather than of the chain --- getting the
        distribution wrong cannot be hidden by the total.""",
        checks=recorded("chain/ensemble/"),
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

Two more exact statements are checked here. A control search inverts a
gauge, so a gauge with a known inverse gives the answer without trusting
another solver. And a cadence is integer arithmetic: deadlines advance
from the previous deadline rather than from the step that satisfied it, so
with a first run at step 1 the $n$-th run is
$k_n = 1 + \lceil n T/\Delta t\rceil$ exactly, and an interval that does
not divide the step still keeps its mean.
"""
    discretisation = r"""
None: these are exact algebraic statements, and the tests below are
therefore comparisons against exact values rather than convergence studies.
The one tolerance that appears by choice is the coupled group's own
stopping criterion, tightened to $10^{-13}$ relative so that what the
comparison measures is the answer rather than the solver's patience.
"""
    section = Section("Coupled solution and acceleration", equations,
                      discretisation)
    section.tests.append(_numerics_fixed_point())
    section.tests.append(_numerics_anderson())
    section.tests.append(_numerics_progress())
    section.tests.append(_numerics_control())
    section.tests.append(_numerics_cadence())
    return section


def _numerics_fixed_point() -> Test:
    """Fixed points and contraction rates."""
    return Test(
        "Fixed points and contraction rates",
        r"""Two problems whose answers are known in advance: the
        two-dimensional affine map $g(x) = Mx + b$, and the two-leg loop a
        coupled group actually forms. For the map, plain iteration must
        contract at $\rho(M)$; for the loop, the group must find
        $x^{*} = (c+ad)/(1-ab)$ and each Gauss--Seidel sweep must multiply
        the distance to it by exactly $ab$.""",
        expectation=r"""The contraction is the premise of the rest, so it
        is asserted first: $\rho(M) = """ + f"{spectral_radius():.4f}"
        + r""" < 1$. Knowing the rate as well as the answer is what
        separates converging to the right place from merely
        converging.""",
        checks=(recorded("numerics/contraction")
                + recorded("numerics/spectral-radius")
                + recorded("numerics/picard/")
                + recorded("numerics/loop/")
                + recorded("numerics/gauss-seidel/")),
    )


def _numerics_anderson() -> Test:
    """Finite termination, and what the ridge costs."""
    plain = picard_errors(60)
    accelerated = anderson_errors(8)

    plt.figure()
    plt.semilogy(range(1, len(plain) + 1), plain, label="Picard")
    plt.semilogy(range(1, len(accelerated) + 1),
                 np.maximum(accelerated, 1e-16), "o-",
                 label="Anderson, depth 2")
    radius = spectral_radius()
    plt.semilogy(range(1, len(plain) + 1),
                 plain[0] * radius ** np.arange(len(plain)), "k--",
                 label=rf"$\rho(M)^k$, $\rho={radius:.4f}$")
    plt.xlim(1, 30)
    plt.xlabel("iteration")
    plt.ylabel(r"$\|x_k - x^{*}\|$")
    plt.legend()
    figure = save("numerics")

    return Test(
        "Anderson acceleration and finite termination",
        r"""On an affine residual Anderson is a secant method, so once its
        history spans the space the extrapolation is exact. That is the
        property being verified, and it cannot be passed by merely
        converging fast: the assertion is machine precision at a named
        iterate, with plain iteration six orders of magnitude behind at the
        same one.

        The regularisation is what stops termination being exact. A decade
        of ridge buys a decade of bias, with a constant of about 82 for
        this problem; set it to zero and the terminating step is at machine
        precision. It is the one place the default trades accuracy for
        conditioning, so it is pinned rather than left to drift.""",
        checks=recorded("numerics/anderson/"),
        figure=figure,
        caption=r"""Plain iteration against its spectral radius, and
        Anderson on the same problem. Picard follows $\rho(M)^k$ exactly;
        Anderson reaches machine precision at the fourth iterate, one step
        after its history spans the two-dimensional space.""",
    )


def _numerics_progress() -> Test:
    """The convergence estimator on the sequence it is derived for."""
    return Test(
        "Convergence estimator",
        r"""Fed an exactly geometric residual $e_k = e_0 r^k$, the
        estimator must recover $r$ and report the sum of the tail,
        $e_k r/(1-r)$. Three ratios are used, spanning a fast contraction
        and a slow one; and a divergent sequence must be reported as having
        no finite estimate at all rather than as a number.""",
        checks=recorded("numerics/progress/"),
    )


def _numerics_control() -> Test:
    """Root finding against known roots."""
    return Test(
        "Control search against known roots",
        r"""A search is only as good as the root it lands on. Three gauges
        with known inverses: $k^2 = 2$, $e^{-k} = 1/2$, and a cubic whose
        single real root is irrational, for which the residual is compared
        instead. The decreasing gauge is the case a bracketing that assumed
        a direction would fail.""",
        checks=recorded("numerics/control/"),
    )


def _numerics_cadence() -> Test:
    """Integer arithmetic, so no tolerance at all."""
    return Test(
        "Cadence and sampled archives",
        r"""A cadence has no tolerance: the firing steps are
        $k_n = 1 + \lceil nT/\Delta t\rceil$ exactly, for every $n$,
        including an interval that does not divide the step. Its mean is
        then the interval itself --- $0.3\,$s on a $0.2\,$s step alternates
        gaps of one and two steps and still averages $0.3$, where measuring
        from the run rather than from the deadline would give $0.4$ and
        drift for good. The archived row count follows from the same
        sequence, plus the final row, which is kept because the last step
        of a run is the one a reader looks at first.""",
        checks=recorded("numerics/cadence/"),
    )

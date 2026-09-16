"""Estimation and surrogate chapters: components with no differential equation.

``ScalarKalman``, ``XsSetCrossSections`` and ``PredictionComponent`` do not
solve an ODE or a diffusion equation, so they get no order-of-convergence
study.  What they do have is exact arithmetic -- a fixed-point recursion, a
one-group balance read through a name conversion, and a known function run
through a plumbing layer -- and that is what these three chapters check.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from harness import Section, Test, recorded, save

from dt_tools.components.multigroup import MultigroupBalance
from dt_tools.components.multigroup.xs_set import XsSetCrossSections

# pylint: disable=import-error
from tests.reference import (
    MG_ABSORPTION,
    MG_BUCKLING,
    MG_DIFFUSION,
    MG_NU_FISSION,
    one_group_k,
)
from tests.reference.filters import (
    kalman_fixed_point,
    kalman_step_response,
    kalman_variance_sequence,
)

#: Parameters the Kalman suite uses, repeated here only for the figure.
KALMAN_PROCESS, KALMAN_MEASUREMENT, KALMAN_INITIAL = 1e-2, 0.25, 1.0
STEP_PROCESS, STEP_MEASUREMENT, STEP_STEPS = 0.05, 0.5, 12


def kalman_section() -> Section:
    """The scalar Kalman recursion."""
    equations = r"""
For the constant model \texttt{ScalarKalman} implements -- transition and
observation both one, i.e.\ a directly observed random walk -- the
predict/update recursion is
\begin{equation}
  P^-_k = P_{k-1} + Q, \qquad
  K_k = \frac{P^-_k}{P^-_k + R}, \qquad
  P_k = (1-K_k)\,P^-_k ,
\end{equation}
with the estimate updated by $x_k = x_{k-1} + K_k(z_k - x_{k-1})$. The
variance recursion does not involve $z_k$ at all, so it has a fixed point
independent of any data:
\begin{equation}
  P^* = \frac{-Q + \sqrt{Q^2 + 4QR}}{2} ,
  \qquad
  K^* = \frac{P^*+Q}{P^*+Q+R} ,
\end{equation}
solving $P = (P+Q)R/(P+Q+R)$. Once the filter sits at $(x, P) = (0, P^*)$ a
unit step in the measurement is followed exactly:
$x_k = 1 - (1-K^*)^k$.

Parameters below: $Q = %.4g$, $R = %.4g$ for the sequence and steady-state
checks, and $Q = %.4g$, $R = %.4g$ for the step response.
""" % (KALMAN_PROCESS, KALMAN_MEASUREMENT, STEP_PROCESS, STEP_MEASUREMENT)
    discretisation = r"""
None: the recursion above is exact arithmetic on a discrete-time model, not
a discretisation of a continuous one, so there is no step or mesh to
refine and no order to measure. What plays the role of a null transient
here is a fixed point that does not depend on the data --- the variance
sequence is identical whatever the measurements are --- and what plays the
role of a discretisation check is running the same recursion twice, once
in the code and once by hand in \texttt{tests/reference/filters.py}, and
comparing the two traces rather than a single tolerance.

\texttt{Estimator} wraps the same filter as a component: it publishes the
\emph{committed} estimate at \texttt{execute} and folds the measurement in
at \texttt{finalize\_step}, which lags the published value by one step.
That lag is checked directly, against the same filter run standalone.
"""
    section = Section("Scalar Kalman filter (estimation)", equations,
                      discretisation)
    section.tests.append(_kalman_steady_state())
    section.tests.append(_kalman_sequences())
    section.tests.append(_kalman_constant_signal())
    section.tests.append(_kalman_step_response())
    section.tests.append(_kalman_estimator())
    return section


def _kalman_steady_state() -> Test:
    return Test(
        "Steady-state gain and variance",
        r"""Fed 500 identical measurements, $P$ settles at its fixed point.
        The gain is read off directly from \texttt{estimate}, which is pure,
        as the slope of the update with respect to the measurement -- no
        need to advance the filter to see it.""",
        checks=recorded("kalman/steady-state/"),
    )


def _kalman_sequences() -> Test:
    """Both sequences: variance from P0, and the five-sample hand march."""
    k = np.arange(20)
    variances = kalman_variance_sequence(
        KALMAN_INITIAL, KALMAN_PROCESS, KALMAN_MEASUREMENT, 19
    )
    fixed = kalman_fixed_point(KALMAN_PROCESS, KALMAN_MEASUREMENT)

    plt.figure()
    plt.plot(k, variances, "o-", ms=4, label=r"$P_k$, iterated by hand")
    plt.axhline(fixed, color="k", ls="--", lw=1, label=r"$P^*$")
    plt.xlabel(r"$k$")
    plt.ylabel(r"$P_k$")
    plt.legend()
    figure = save("kalman_variance_sequence")

    method = rf"""Every $P_k$ from $P_0 = {KALMAN_INITIAL:.1f}$ against
    iterating the recursion by hand, and a five-sample estimate march
    against the same recursion written out longhand -- both the same
    arithmetic run twice, so the disagreement is floating-point ordering
    only."""
    caption = rf"""The posterior variance sequence against the recursion
    iterated by hand from $P_0={KALMAN_INITIAL:.1f}$, approaching the fixed
    point $P^*={fixed:.4g}$. The variance recursion never reads the
    measurement, so this sequence is the same whatever data the filter
    sees."""
    return Test(
        "Variance sequence and a hand-worked estimate march",
        method,
        checks=recorded("kalman/sequence/variance/max-error")
        + recorded("kalman/sequence/estimate/"),
        figure=figure,
        caption=caption,
    )


def _kalman_constant_signal() -> Test:
    return Test(
        "A noiseless constant signal",
        r"""Fed the same value fifty times running, the innovation
        $z-\hat x$ is exactly zero at every step, so the update adds
        exactly zero regardless of the gain: an identity, not a tolerance.""",
        checks=recorded("kalman/constant-signal/"),
    )


def _kalman_step_response() -> Test:
    steps = np.arange(1, STEP_STEPS + 1)
    expected = kalman_step_response(STEP_PROCESS, STEP_MEASUREMENT, STEP_STEPS)
    computed = [c.computed for c in recorded("kalman/step-response/k=")]

    plt.figure()
    plt.plot(steps, expected, "k-", lw=2, alpha=0.35, label="closed form")
    plt.plot(steps, computed, "o", ms=4, label="computed")
    plt.xlabel(r"$k$, steps after the measurement steps to 1")
    plt.ylabel(r"$x_k$")
    plt.legend()
    figure = save("kalman_step_response")

    return Test(
        "Step response at steady state",
        r"""The filter is built with \texttt{initial\_variance} already at
        $P^*$ and fed a single zero, which the code takes verbatim as the
        estimate without touching the variance -- so it now sits exactly
        at $(x,P)=(0,P^*)$. A subsequent unit measurement then gets the
        constant gain $K^*$ every step, and the response is the
        deterministic sequence $x_k = 1-(1-K^*)^k$.""",
        checks=recorded("kalman/step-response/max-error"),
        figure=figure,
        caption=r"""Response to a unit step in the measurement, once the
        filter sits at its steady-state variance: computed against
        $1-(1-K^*)^k$.""",
    )


def _kalman_estimator() -> Test:
    return Test(
        "Estimator inside a Twin",
        r"""The same filter, wrapped as a component and driven through a
        real \texttt{Twin} for $k+1$ steps, against the standalone filter
        fed the same $k$ measurements directly.""",
        expectation=r"""After $k+1$ steps the twin has published the
        standalone filter's $k$-th estimate exactly -- the two run the
        identical recursion, and the only difference is where the two
        phases (\texttt{estimate}, \texttt{commit}) sit relative to the
        twin's step boundary.""",
        checks=recorded("kalman/estimator/"),
    )


def xsset_section() -> Section:
    """Cross sections read from a predicted set."""
    equations = r"""
\texttt{XsSetCrossSections} converts a predicted set's names and shapes into
\texttt{MultigroupCrossSections}'s: removal to total
($\Sigma_t = \Sigma_{\mathrm{rm}} + \operatorname{diag}\Sigma_s$) and
transport to diffusion ($D = 1/3\Sigma_{\mathrm{tr}}$). Nothing about the
physics changes, so a set built to reproduce a one-group balance's data
gives exactly the same eigenvalue,
\begin{equation}
  k = \frac{\nu\Sigma_f}{\Sigma_a + DB^2} ,
\end{equation}
with $\Sigma_a = %.2f$, $\Sigma_s = %.2f$, $D = %.2f$, $B^2 = %.4f$,
$\nu\Sigma_f = %.3f$ -- the same one-group set as the balance chapter,
written in the predicted set's own names.
""" % (MG_ABSORPTION, 0.40, MG_DIFFUSION, MG_BUCKLING, MG_NU_FISSION)
    discretisation = r"""
None: this is a name and shape conversion in front of the same stateless
eigenvalue solve as \texttt{MultigroupBalance} itself, so its null-transient
analogue is the same one -- invariance to quantities the closed form does
not depend on. Removal already excludes in-group scatter, so the set's own
self-scatter entry cannot move $k$, and the flux normalisation cannot move
an eigenvalue.
"""
    section = Section("Cross sections from a predicted set", equations,
                      discretisation)
    section.tests.append(Test(
        "Closed-form eigenvalue",
        r"""A set built to carry \texttt{one\_group\_set}'s data, read
        through \texttt{XsSetCrossSections} into \texttt{MultigroupBalance},
        against the one-group closed form.""",
        checks=recorded("xsset/balance/"),
    ))
    section.tests.append(_xsset_invariance())
    return section


def _xsset_invariance() -> Test:
    scatters = np.linspace(0.0, 40.0, 25)
    computed = np.empty_like(scatters)
    for index, scatter in enumerate(scatters):
        balance = MultigroupBalance(XsSetCrossSections(1, volume=1.0))
        ctx: dict = {"xsset": {
            "XSTR": np.array([1.0 / (3.0 * MG_DIFFUSION)]),
            "XSS": np.array([[scatter]]),
            "XSRM": np.array([MG_ABSORPTION]),
            "NXSF": np.array([MG_NU_FISSION]),
            "CHI": np.array([1.0]),
            "KXSF": np.array([0.0]),
            "BB": MG_BUCKLING,
        }}
        balance.execute(ctx)
        computed[index] = ctx["k_eff"]
    reference = one_group_k()

    plt.figure()
    plt.axhline(reference, color="k", lw=2, alpha=0.35, label="closed form")
    plt.plot(scatters, computed, "o", ms=3, label="computed")
    plt.xlabel(r"self-scatter entry in the predicted set, $\Sigma_s$")
    plt.ylabel(r"$k$")
    plt.legend()
    figure = save("xsset_scatter_invariance")

    return Test(
        "Invariance to self-scatter and normalisation",
        r"""The set's self-scatter entry is swept four orders of magnitude
        with \texttt{XSRM} held fixed, and the flux normalisation over
        twelve, exactly as the balance chapter does for the hand-built set.
        Neither is an argument of the closed form.""",
        checks=recorded("xsset/invariance/"),
        figure=figure,
        caption=r"""$k$ against the predicted set's self-scatter entry,
        flat at the closed form across four orders of magnitude.""",
    )


def surrogate_section() -> Section:
    """``PredictionComponent``, verified against known stub maps."""
    equations = r"""
A trained model has no closed form of its own, so this chapter verifies the
wrapper rather than a model: with a stub predictor standing in for the
trained strategy, \texttt{PredictionComponent} is checked against the
identity map $y=x$ and a fixed affine map $y = Wx+b$ -- the same $W, b$ used
for the coupled-group fixed point elsewhere in this report -- both exact
functions a stub can compute without training. \texttt{XsSetComponent}, a
subclass that publishes a whole predicted set rather than a scalar, is
driven by the same kind of stub and checked all the way through
\texttt{MultigroupBalance} to the one-group closed-form $k$.
"""
    discretisation = r"""
None: a \texttt{PredictionComponent} is a stateless point predictor with no
\texttt{finalize\_step}, so there is nothing to discretise and nothing to
lag -- which is itself the property checked below, by changing the inputs
from step to step and confirming the output is always the map of the
\emph{current} step's inputs.
"""
    section = Section("Prediction component (surrogate)", equations,
                      discretisation)
    section.tests.append(Test(
        "Identity and fixed affine maps",
        r"""A stub predictor computing $y=x$, and one computing the fixed
        affine map $y=Wx+b$, each checked against direct evaluation of the
        same function.""",
        checks=recorded("surrogate/identity/") + recorded("surrogate/affine/"),
    ))
    section.tests.append(_surrogate_no_lag())
    section.tests.append(Test(
        "A predicted cross-section set through the balance",
        r"""\texttt{XsSetComponent} wrapping the same kind of stub,
        predicting a one-group set unconditionally, wired to
        \texttt{MultigroupBalance} through a real \texttt{Twin}.""",
        checks=recorded("surrogate/xsset/"),
    ))
    return section


def _surrogate_no_lag() -> Test:
    per_step = recorded("surrogate/no-lag/step=")
    steps = list(range(len(per_step)))
    errors = np.maximum([c.computed for c in per_step], 1e-18)

    plt.figure()
    plt.semilogy(steps, errors, "o-", label="error at each step")
    plt.xlabel("step (inputs change every step)")
    plt.ylabel(r"$\max_i |y_i - (Wx+b)_i|$")
    plt.xticks(steps)
    plt.legend()
    figure = save("surrogate_no_lag")

    return Test(
        "No lag inside a Twin",
        r"""The inputs walk through five distinct points, one per step, and
        the component's output is compared to the affine map of \emph{that
        step's} inputs. A stale (lagged) output would show an error on the
        order of the change between points, not floating-point noise.""",
        checks=recorded("surrogate/no-lag/"),
        figure=figure,
        caption=r"""The affine map evaluated at each of the five points the
        inputs walk through inside the twin; the component's output tracks
        it with no lag.""",
    )

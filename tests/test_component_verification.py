"""Verification benchmarks for the components with no physics chapter.

``ScalarKalman``/``Estimator``, ``XsSetCrossSections`` and
``PredictionComponent`` sit outside the physics chapters -- a filter has a
closed-form recursion but no differential equation, a predicted set of
cross sections is closed-form only once it is read through the one-group
balance, and a trained model has no closed form at all.  This is their
benchmark, in the same style as ``test_verification.py``: every comparison
recorded through the ``verify`` fixture, so the report is built only from
what a test actually asserted.

Every comparison here uses either an exact arithmetic identity (the Kalman
recursion is the same arithmetic run twice) or a genuine closed form (the
one-group balance) -- there is nothing in this file that measures order of
convergence, because none of these three components discretizes anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from dt_tools import Component, Estimator, ScalarKalman, Twin
from dt_tools.components.ml import PredictionComponent
from dt_tools.components.multigroup import MultigroupBalance
from dt_tools.components.multigroup.xs_set import (
    XsSetComponent,
    XsSetCrossSections,
)
from tests.reference import (
    Check,
    MG_ABSORPTION,
    MG_BUCKLING,
    MG_DIFFUSION,
    MG_NU_FISSION,
    MG_SCATTER,
    apply,
    one_group_k,
)
from tests.reference.filters import (
    KALMAN_INITIAL,
    KALMAN_MEASUREMENT,
    KALMAN_PROCESS,
    STEP_MEASUREMENT,
    STEP_PROCESS,
    STEP_STEPS,
    kalman_estimate_sequence,
    kalman_fixed_point,
    kalman_step_response,
    kalman_variance_sequence,
)

# ---------------------------------------------------------------------------
# ScalarKalman / Estimator
# ---------------------------------------------------------------------------


def _feed(conditioner, samples):
    """Drive a filter through a step at a time, exactly as the framework does.

    Condition the key, then commit once -- the only way to advance a filter
    now that conditioning is pure.  Shared with ``tests/test_filters.py``
    only in shape, not in code: this file must not import from another test
    module.
    """
    out = []
    for sample in samples:
        ctx = {conditioner.key: sample}
        conditioner.apply_to(ctx)
        out.append(ctx[conditioner.key])
        conditioner.commit_step()
    return out


class TestScalarKalmanClosedForm:
    """The scalar recursion against its own closed forms.

    ``ScalarKalman`` implements, for ``F = H = 1``::

        predict   P' = P + Q
        update    K  = P' / (P' + R)      P = (1 - K) P'

    The posterior variance recursion does not depend on the measurements at
    all, so it has a fixed point,

        P* = (-Q + sqrt(Q^2 + 4 Q R)) / 2 ,

    solving ``P = (P+Q)R/(P+Q+R)``.  Everything below is exact arithmetic:
    either the same recursion run twice (the code and
    ``tests/reference/filters.py``), or the fixed point substituted back in.
    """

    PROCESS, MEASUREMENT = KALMAN_PROCESS, KALMAN_MEASUREMENT

    def test_steady_state_variance_and_gain(self, verify) -> None:
        """Fed a constant signal for long enough, P settles at P*."""
        kalman = ScalarKalman(
            "x", process_variance=self.PROCESS,
            measurement_variance=self.MEASUREMENT,
        )
        _feed(kalman, [1.0] * 500)
        expected_variance = kalman_fixed_point(self.PROCESS, self.MEASUREMENT)
        verify(Check(
            key="kalman/steady-state/variance",
            quantity=r"\(P^*\)",
            reference=expected_variance, computed=kalman.variance,
            tolerance=1e-9,
            note=r"\(P^* = (-Q+\sqrt{Q^2+4QR})/2\), the fixed point of "
                 r"\(P=(P+Q)R/(P+Q+R)\).",
        ))
        # estimate() is pure, so the gain is exactly the slope of the
        # update with respect to the measurement -- no need to advance the
        # filter to read it off.
        observed_gain = kalman.estimate(2.0, {}) - kalman.estimate(1.0, {})
        expected_gain = (expected_variance + self.PROCESS) / (
            expected_variance + self.PROCESS + self.MEASUREMENT
        )
        verify(Check(
            key="kalman/steady-state/gain",
            quantity=r"\(K^*\)",
            reference=expected_gain, computed=observed_gain, tolerance=1e-9,
        ))

    def test_variance_sequence_matches_the_recursion_by_hand(
        self, verify
    ) -> None:
        """Every P_k against iterating the recursion from P_0, not just P*."""
        initial = KALMAN_INITIAL
        kalman = ScalarKalman(
            "x", process_variance=self.PROCESS,
            measurement_variance=self.MEASUREMENT, initial_variance=initial,
        )
        n = 20
        computed = []
        for _ in range(n):
            _feed(kalman, [1.0])
            computed.append(kalman.variance)
        expected = kalman_variance_sequence(
            initial, self.PROCESS, self.MEASUREMENT, n - 1
        )
        worst = float(np.max(np.abs(np.array(computed) - expected)))
        for k, (want, got) in enumerate(zip(expected, computed)):
            verify(Check.reported(
                key=f"kalman/sequence/variance/k={k}",
                quantity=rf"\(P_{{{k}}}\)", computed=got, reference=want,
            ))
        verify(Check(
            key="kalman/sequence/variance/max-error",
            quantity=r"\(\max_k |P_k^{\mathrm{code}} - P_k^{\mathrm{hand}}|\)",
            reference=0.0, computed=worst, tolerance=1e-12, absolute=True,
            note="Both sides run the same arithmetic -- the variance "
                 "recursion does not read the measurement at all -- so the "
                 "only disagreement possible is floating-point ordering.",
        ))

    def test_estimate_sequence_matches_a_hand_worked_march(
        self, verify
    ) -> None:
        """Five samples, longhand, against the reference module."""
        samples = [10.0, 10.6, 9.4, 10.2, 9.9]
        kalman = ScalarKalman(
            "x", process_variance=self.PROCESS,
            measurement_variance=self.MEASUREMENT, initial_variance=1.0,
        )
        computed = _feed(kalman, samples)
        expected = kalman_estimate_sequence(
            samples, self.PROCESS, self.MEASUREMENT, 1.0
        )
        verify(Check(
            key="kalman/sequence/estimate/max-error",
            quantity=r"\(\max_k |x_k^{\mathrm{code}}/x_k^{\mathrm{hand}}-1|\)",
            reference=0.0,
            computed=float(np.max(np.abs(
                np.array(computed) / expected - 1.0
            ))),
            tolerance=1e-12, absolute=True,
        ))

    def test_a_noiseless_constant_signal_is_reproduced_exactly(
        self, verify
    ) -> None:
        """No noise to reject, so the estimate must equal the truth exactly.

        Every innovation is z - predicted = truth - truth = 0, so the
        update adds exactly zero every step regardless of the gain: this is
        an identity, not a tolerance.
        """
        truth = 42.0
        kalman = ScalarKalman(
            "x", process_variance=self.PROCESS,
            measurement_variance=self.MEASUREMENT,
        )
        estimates = _feed(kalman, [truth] * 50)
        verify(Check(
            key="kalman/constant-signal/max-error",
            quantity=r"\(\max_k |x_k - x_{\mathrm{true}}|\)",
            reference=0.0,
            computed=float(np.max(np.abs(np.array(estimates) - truth))),
            tolerance=0.0, absolute=True,
            note="The innovation is exactly zero at every step, so this is "
                 "a floating-point identity rather than a convergence "
                 "result.",
        ))

    def test_the_step_response_is_the_deterministic_geometric_sequence(
        self, verify
    ) -> None:
        """Once at steady state, the response to a step is exact.

        Constructing the filter with ``initial_variance`` already at the
        fixed point means the very first sample -- which the code takes
        verbatim as the estimate without touching the variance -- leaves
        the filter sitting exactly at (estimate=0, variance=P*). Every
        later gain is then the constant K*, so a subsequent unit step gives
        the closed-form sequence x_k = 1 - (1-K*)^k.
        """
        process, measurement, steps = STEP_PROCESS, STEP_MEASUREMENT, STEP_STEPS
        fixed = kalman_fixed_point(process, measurement)
        kalman = ScalarKalman(
            "x", process_variance=process, measurement_variance=measurement,
            initial_variance=fixed,
        )
        _feed(kalman, [0.0])
        computed = np.array(_feed(kalman, [1.0] * steps))
        expected = kalman_step_response(process, measurement, steps)
        for k, (want, got) in enumerate(zip(expected, computed), start=1):
            verify(Check.reported(
                key=f"kalman/step-response/k={k}",
                quantity=rf"\(x_{{{k}}}\), unit step",
                computed=got, reference=want,
            ))
        verify(Check(
            key="kalman/step-response/max-error",
            quantity=r"\(\max_k |x_k - (1-(1-K^*)^k)|\)",
            reference=0.0,
            computed=float(np.max(np.abs(computed - expected))),
            tolerance=1e-12, absolute=True,
        ))


class TestEstimatorInATwin:
    """The component-shaped filter, wired into a real ``Twin``.

    ``Estimator`` takes the filter out of the loop by publishing at
    ``execute`` and folding the measurement in at ``finalize_step``, which
    lags the published estimate by one step: after *k* calls to
    ``finalize_step`` the committed estimate is the standalone filter's
    *k*-th estimate, and the *next* ``execute`` is what publishes it.
    """

    PROCESS, MEASUREMENT = 1e-2, 2.0
    MEASUREMENTS = [300.0, 305.0, 298.0, 310.0, 302.0]

    def test_the_published_estimate_matches_the_standalone_filter(
        self, verify
    ) -> None:
        """After k+1 steps, the twin has published the standalone k-th estimate."""

        class Measurement(Component):
            """Emits one entry of a fixed sequence per step, then holds."""

            name = "measurement"
            requires = set()
            provides = {"raw"}

            def __init__(self, sequence):
                self.sequence = sequence
                self.n = 0

            def execute(self, ctx):
                ctx["raw"] = self.sequence[min(self.n, len(self.sequence) - 1)]

            def finalize_step(self, ctx):
                self.n += 1

        standalone = ScalarKalman(
            "raw", process_variance=self.PROCESS,
            measurement_variance=self.MEASUREMENT,
        )
        standalone_estimates = _feed(standalone, self.MEASUREMENTS)

        twin = Twin().add(Measurement(list(self.MEASUREMENTS))).add(
            Estimator(
                "estimator",
                ScalarKalman(
                    "raw", process_variance=self.PROCESS,
                    measurement_variance=self.MEASUREMENT,
                ),
                estimate_key="filtered", initial=0.0,
            )
        )
        published = None
        for _ in range(len(self.MEASUREMENTS) + 1):
            published = twin.step({})["filtered"]

        verify(Check(
            key="kalman/estimator/twin-matches-standalone",
            quantity=r"published estimate after \(k+1\) steps vs. "
                     r"standalone \(x_k\)",
            reference=standalone_estimates[-1], computed=published,
            tolerance=1e-12,
            note="The estimator and the standalone filter run the same "
                 "recursion on the same measurements; the only difference "
                 "is where the two phases sit relative to the twin's step "
                 "boundary.",
        ))


# ---------------------------------------------------------------------------
# XsSetCrossSections against the one-group balance
# ---------------------------------------------------------------------------


def _one_group_xs_set(*, absorption=MG_ABSORPTION, scatter=MG_SCATTER,
                      nu_fission=MG_NU_FISSION, diffusion=MG_DIFFUSION,
                      buckling=MG_BUCKLING):
    """A predicted set, in ``xs_tools`` naming, that is ``one_group_set``.

    ``XSRM`` is the removal cross section -- absorption plus out-scatter,
    excluding in-group scattering -- which in one group has no out-scatter
    channel to carry, so it equals the absorption cross section directly.
    """
    return {
        "XSTR": np.array([1.0 / (3.0 * diffusion)]),
        "XSS": np.array([[scatter]]),
        "XSRM": np.array([absorption]),
        "NXSF": np.array([nu_fission]),
        "CHI": np.array([1.0]),
        "KXSF": np.array([0.0]),
        "BB": buckling,
    }


class TestXsSetCrossSectionsAgainstTheOneGroupBalance:
    """A predicted set, read through the balance, against the same closed form.

    ``XsSetCrossSections`` only converts names and shapes -- ``XSRM`` to
    absorption, ``XSTR`` to a diffusion coefficient -- so once that
    conversion is undone the eigenvalue is exactly ``MultigroupBalance``'s
    one-group closed form, ``k = nu_Sigma_f / (Sigma_a + D B^2)``.
    """

    def test_k_matches_the_one_group_closed_form(self, verify) -> None:
        """The set reproduces ``one_group_set`` exactly, through the balance."""
        balance = MultigroupBalance(XsSetCrossSections(1, volume=1.0))
        ctx: dict = {"xsset": _one_group_xs_set()}
        balance.execute(ctx)
        verify(Check(
            key="xsset/balance/k",
            quantity=r"\(k\), predicted set vs. \(\nu\Sigma_f/(\Sigma_a+DB^2)\)",
            reference=one_group_k(), computed=float(ctx["k_eff"]),
            tolerance=1e-12,
        ))

    @pytest.mark.parametrize("scatter", [0.0, 0.4, 4.0, 40.0])
    def test_self_scatter_cannot_move_k(self, scatter, verify) -> None:
        """XSRM already excludes in-group scatter, so k must not move.

        The balance builds ``total = XSRM + diag(scatter)`` and then
        subtracts the same diagonal back out through the column-sum
        absorption, so a set's self-scatter entry is pure bookkeeping in one
        group -- identical to why ``one_group_set``'s own ``scatter``
        cannot move ``k`` in the physics chapter.
        """
        balance = MultigroupBalance(XsSetCrossSections(1, volume=1.0))
        ctx: dict = {"xsset": _one_group_xs_set(scatter=scatter)}
        balance.execute(ctx)
        verify(Check(
            key=f"xsset/invariance/scatter={scatter}",
            quantity=rf"\(k\), \(\Sigma_s = {scatter}\)",
            reference=one_group_k(), computed=float(ctx["k_eff"]),
            tolerance=1e-12,
        ))

    @pytest.mark.parametrize("normalisation", [1.0, 1e6, 1e-6])
    def test_k_is_independent_of_flux_normalisation(
        self, normalisation, verify
    ) -> None:
        """An eigenvalue cannot depend on the amplitude of its eigenvector."""
        balance = MultigroupBalance(
            XsSetCrossSections(1, volume=1.0), normalisation=normalisation
        )
        ctx: dict = {"xsset": _one_group_xs_set()}
        balance.execute(ctx)
        verify(Check(
            key=f"xsset/invariance/normalisation={normalisation:g}",
            quantity=rf"\(k\), \(\sum_g \phi_g = {normalisation:g}\)",
            reference=one_group_k(), computed=float(ctx["k_eff"]),
            tolerance=1e-12,
        ))


# ---------------------------------------------------------------------------
# PredictionComponent, verified with a stub predictor
# ---------------------------------------------------------------------------


class _Stub:
    """A trained-strategy stand-in, shaped like ``tests/test_ml.py``'s.

    Its own ``__call__`` is the ``predict`` seam, so ``PredictionComponent``
    never has to know it is not a real model.
    """

    def __init__(self, inputs, outputs, fn):
        self.input_features = {name: None for name in inputs}
        self.predicted_feature_names = list(outputs)
        self.isTrained = True  # pylint: disable=invalid-name
        self._fn = fn

    def __call__(self, _strategy, values):
        return self._fn(values)


class TestPredictionComponentPlumbing:
    """No closed form for a trained model, so the plumbing is checked instead.

    Three properties, each exact because a stub predictor is a known
    function rather than a fitted one: the identity map, a fixed affine map,
    and no lag when the inputs change from step to step.
    """

    def test_identity_map_is_reproduced_to_machine_precision(
        self, verify
    ) -> None:
        """y = x, feature for feature."""
        stub = _Stub(
            ("x0", "x1"), ("y0", "y1"),
            lambda values: {"y0": values["x0"], "y1": values["x1"]},
        )
        component = PredictionComponent(stub, predict=stub)
        ctx = {"x0": 3.25, "x1": -7.5}
        component.execute(ctx)
        verify(Check(
            key="surrogate/identity/max-error",
            quantity=r"\(\max(|y_0-x_0|, |y_1-x_1|)\)",
            reference=0.0,
            computed=max(abs(ctx["y0"] - ctx["x0"]), abs(ctx["y1"] - ctx["x1"])),
            tolerance=1e-14, absolute=True,
        ))

    def test_a_fixed_affine_map_is_reproduced_exactly(self, verify) -> None:
        """y = W x + b for a known W, b -- the same map used elsewhere.

        Reuses ``tests/reference/affine.py``'s ``MATRIX``/``OFFSET``, so
        this is not a new closed form: it is the identical affine map the
        coupled-group chapter already verifies, run through the surrogate
        wrapper instead of a Gauss-Seidel sweep.
        """
        stub = _Stub(
            ("x0", "x1"), ("y0", "y1"),
            lambda values: dict(zip(
                ("y0", "y1"), apply([values["x0"], values["x1"]])
            )),
        )
        component = PredictionComponent(stub, predict=stub)
        point = [1.7, -2.3]
        ctx = {"x0": point[0], "x1": point[1]}
        component.execute(ctx)
        expected = apply(point)
        verify(Check(
            key="surrogate/affine/max-error",
            quantity=r"\(\max_i |y_i - (Wx+b)_i|\)",
            reference=0.0,
            computed=float(np.max(np.abs(
                np.array([ctx["y0"], ctx["y1"]]) - expected
            ))),
            tolerance=1e-13, absolute=True,
        ))

    def test_no_lag_inside_a_twin(self, verify) -> None:
        """Stateless, so a changing input is reflected the same step.

        A component with a ``finalize_step`` would publish last step's
        answer; this one has none, so the output at step *k* must be the
        map of step *k*'s inputs, not step *k-1*'s.
        """

        class ChangingInputs(Component):
            """Walks through a fixed list of points, one per step."""

            name = "inputs"
            requires = set()
            provides = {"x0", "x1"}

            def __init__(self, points):
                self.points = points
                self.n = 0

            def execute(self, ctx):
                point = self.points[min(self.n, len(self.points) - 1)]
                ctx["x0"], ctx["x1"] = point

            def finalize_step(self, ctx):
                self.n += 1

        stub = _Stub(
            ("x0", "x1"), ("y0", "y1"),
            lambda values: dict(zip(
                ("y0", "y1"), apply([values["x0"], values["x1"]])
            )),
        )
        points = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-2.0, 3.0], [0.5, -0.5]]
        twin = Twin().add(ChangingInputs(points)).add(
            PredictionComponent(stub, predict=stub)
        )
        worst = 0.0
        for step, point in enumerate(points):
            ctx = twin.step({})
            expected = apply(point)
            error = float(np.max(np.abs(
                np.array([ctx["y0"], ctx["y1"]]) - expected
            )))
            worst = max(worst, error)
            verify(Check.reported(
                key=f"surrogate/no-lag/step={step}",
                quantity=rf"error at step {step}", computed=error,
                reference=0.0,
            ))
        verify(Check(
            key="surrogate/no-lag/max-error",
            quantity=r"\(\max_k \max_i |y_{i,k} - (Wx_k+b)_i|\)",
            reference=0.0, computed=worst, tolerance=1e-13, absolute=True,
            note="Computed fresh from each step's own inputs; a stale "
                 "(lagged) output would show up as an error on the order "
                 "of the change between successive points, not as noise.",
        ))

    def test_a_predicted_xs_set_reaches_the_closed_form_k(
        self, verify
    ) -> None:
        """XsSetComponent, driven by the same kind of stub, through the balance.

        ``XsSetComponent`` is a ``PredictionComponent`` subclass that
        publishes its prediction unconverted rather than as a float, so the
        same stub machinery can predict a whole cross-section set and feed
        it to ``MultigroupBalance`` -- closing the loop from "trained model"
        to "textbook eigenvalue".
        """
        xs_set = _one_group_xs_set()
        stub = _Stub(("bank",), ("xsset",), lambda values: {"xsset": xs_set})
        twin = (
            Twin()
            .add(XsSetComponent(stub, predict=stub))
            .add(MultigroupBalance(XsSetCrossSections(1, volume=1.0)))
        )
        ctx = twin.run({"bank": 0.0})
        verify(Check(
            key="surrogate/xsset/k",
            quantity=r"\(k\), predicted set through \texttt{MultigroupBalance}",
            reference=one_group_k(), computed=float(ctx["k_eff"]),
            tolerance=1e-12,
        ))

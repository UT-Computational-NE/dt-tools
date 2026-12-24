"""Tests for point kinetics.

Verified against closed forms rather than against itself: the inhour
equation for the asymptotic rate, the prompt jump for the immediate
response, and the source-driven equilibrium for the subcritical steady
state. All three are group-count agnostic, so the same tests validate one,
six and eight groups.

The state contract it shares with InversePointKinetics is tested for both
classes in ``test_inverse_kinetics.TestSharedState``.
"""

import copy
import math
import pickle
import re

import numpy as np
import pytest

from dt_tools import Component, Twin, components
from dt_tools.components import (
    U235_FAST_6GROUP,
    U235_THERMAL_6GROUP,
    kinetics,
)
from dt_tools.components.kinetics import (
    DelayedNeutronData,
    KineticsParameters,
    PointKinetics,
    UnresolvedStepError,
)
from dt_tools.components.parameters import Constant, Function, Interpolated
from tests.fixed import refused

BETA = 0.0070
GEN_TIME = 4.6e-5

#: The dt an :class:`UnresolvedStepError` advises, and the e-folds it reports.
ADVICE = re.compile(r"Take dt <= (\S+) s")
EFOLDS = re.compile(r"e-folds it (\S+) times")

#: Synthetic eight-group data. **Not** nuclear data -- it is roughly the fast
#: six-group set with its two largest groups split, which is enough to prove
#: the solver does not care how many groups there are. Real work needs a real
#: evaluation.
SYNTHETIC_8GROUP = DelayedNeutronData(
    fractions=[0.038, 0.107, 0.106, 0.188, 0.204, 0.203, 0.128, 0.026],
    decay_constants=[1.27e-2, 3.0e-2, 3.4e-2, 1.16e-1, 2.9e-1, 3.3e-1,
                     1.40e0, 3.87e0],
    name="synthetic 8 group (test only)",
)

ONE_GROUP = U235_THERMAL_6GROUP.collapse()

ALL_SETS = [
    pytest.param(ONE_GROUP, id="1group"),
    pytest.param(U235_THERMAL_6GROUP, id="6group"),
    pytest.param(SYNTHETIC_8GROUP, id="8group"),
]


def parameters(data=U235_THERMAL_6GROUP, **kwargs):
    """A parameter set with the usual TRIGA values."""
    kwargs.setdefault("beta_eff", BETA)
    kwargs.setdefault("generation_time", GEN_TIME)
    return KineticsParameters(data, **kwargs)


def inhour_rate(data, reactivity, beta_eff=BETA, generation_time=GEN_TIME):
    """Smallest positive root of the inhour equation, by bisection.

    ``rho = w*Lambda + sum(beta_i * w / (w + lambda_i))``, which is the
    asymptotic exponential rate for a constant reactivity. Bisected rather
    than solved with scipy, which point kinetics does not need.
    """
    fractions, decay = data.fractions, data.decay_constants

    def residual(rate):
        delayed = float((fractions * rate / (rate + decay)).sum())
        return rate * generation_time + beta_eff * delayed - reactivity

    low, high = 1e-12, 1.0
    while residual(high) < 0.0:
        high *= 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if residual(middle) < 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def march(component, reactivity, dt, steps):
    """Step a lone kinetics component and return its power."""
    twin = Twin().add(component)
    for _ in range(steps):
        twin.step({"rho_total": reactivity, "dt": dt})
    return component.power


class TestInhourEquation:
    """The asymptotic rate must match the inhour equation.

    The strongest available check: it ties the whole coupled system to a
    closed form, at any group count.
    """

    @pytest.mark.parametrize("data", ALL_SETS)
    @pytest.mark.parametrize("dollars,settle", [(0.05, 2000.0), (0.5, 200.0)])
    def test_matches_at_any_group_count(self, data, dollars, settle) -> None:
        """Settling must outlast the slowest precursor, or the transient
        modes have not died and the measured rate is not yet asymptotic."""
        reactivity = dollars * BETA
        expected = inhour_rate(data, reactivity)

        component = PointKinetics(parameters(data)).initialise(power=1.0)
        dt = 0.5
        march(component, reactivity, dt, int(settle / dt))
        start = component.power
        span = int((5.0 / expected) / dt)
        march(component, reactivity, dt, span)
        measured = np.log(component.power / start) / (span * dt)

        assert measured == pytest.approx(expected, rel=0.01)

    def test_a_larger_reactivity_gives_a_faster_rate(self) -> None:
        """Monotone, as the inhour equation requires."""
        rates = [inhour_rate(U235_THERMAL_6GROUP, d * BETA)
                 for d in (0.1, 0.3, 0.6)]
        assert rates[0] < rates[1] < rates[2]

    def test_the_one_group_collapse_tracks_the_six_group_rate(self) -> None:
        """What the collapse is for: the long-term behaviour should survive it.

        Agreement is good at small reactivity, where the slow groups
        dominate, and degrades as the prompt term takes over -- which is the
        known limitation of a one-group model, not a defect here.
        """
        for dollars, tolerance in ((0.02, 0.05), (0.1, 0.30)):
            reactivity = dollars * BETA
            six = inhour_rate(U235_THERMAL_6GROUP, reactivity)
            one = inhour_rate(ONE_GROUP, reactivity)
            assert one == pytest.approx(six, rel=tolerance)


class TestPromptJump:
    """The immediate response, n/n0 -> beta/(beta - rho).

    Valid for ``Lambda/beta << t << 1/lambda_min`` -- after the prompt
    transient completes but before delayed neutrons respond. For these
    parameters that is 6.6 ms << t << 81 s.
    """

    @pytest.mark.parametrize("dollars", [0.05, 0.1, 0.2])
    def test_matches_in_the_valid_window(self, dollars: float) -> None:
        """At t = 50 ms, between the prompt and delayed timescales."""
        reactivity = dollars * BETA
        expected = BETA / (BETA - reactivity)
        component = PointKinetics(parameters()).initialise(
            power=1.0
        )
        assert march(component, reactivity, 0.05, 1) == pytest.approx(
            expected, rel=0.01
        )

    def test_too_early_undershoots(self) -> None:
        """Below Lambda/beta the prompt transient is still running."""
        reactivity = 0.1 * BETA
        expected = BETA / (BETA - reactivity)
        early = PointKinetics(parameters()).initialise(power=1.0)
        assert march(early, reactivity, 0.001, 1) < expected

    def test_too_late_overshoots(self) -> None:
        """Past a second, delayed growth has been added on top."""
        reactivity = 0.1 * BETA
        expected = BETA / (BETA - reactivity)
        late = PointKinetics(parameters()).initialise(power=1.0)
        assert march(late, reactivity, 2.0, 1) > expected

    def test_negative_reactivity_drops_the_power(self) -> None:
        """The prompt jump works downward too."""
        component = PointKinetics(parameters()).initialise(
            power=1.0
        )
        expected = BETA / (BETA + 0.1 * BETA)
        assert march(component, -0.1 * BETA, 0.05, 1) == pytest.approx(
            expected, rel=0.02
        )


class TestSteadyState:
    """Nothing should move when nothing drives it."""

    @pytest.mark.parametrize("data", ALL_SETS)
    def test_zero_reactivity_is_a_fixed_point(self, data) -> None:
        """Critical and in balance, so nothing moves, at any group count."""
        component = PointKinetics(parameters(data)).initialise(power=1.0e5)
        assert march(component, 0.0, 0.05, 2000) == pytest.approx(
            1.0e5, rel=1e-8
        )

    @pytest.mark.parametrize("data", ALL_SETS)
    def test_precursors_start_in_balance(self, data) -> None:
        """C_i = beta_i n / (lambda_i Lambda), so dC/dt vanishes."""
        component = PointKinetics(parameters(data)).initialise(power=1.0e5)
        evaluated = parameters(data).evaluate({})
        rate = evaluated.matrix(0.0) @ component.state
        assert rate[1:] == pytest.approx(np.zeros(data.groups), abs=1e-6)

    def test_zero_power_stays_zero(self) -> None:
        """No power, no source, nothing to grow."""
        component = PointKinetics(parameters()).initialise(power=0.0)
        assert march(component, 0.0, 0.1, 50) == pytest.approx(0.0)

    def test_source_driven_equilibrium_matches_the_closed_form(self) -> None:
        """n = -S*Lambda/rho, from setting both derivatives to zero."""
        source, reactivity = 0.15, -0.5 * BETA
        component = PointKinetics(
            parameters(source=source)
        ).equilibrium(reactivity)
        assert component.power == pytest.approx(
            -source * GEN_TIME / reactivity, rel=1e-9
        )

    def test_the_source_equilibrium_is_a_fixed_point(self) -> None:
        """Marching from the source equilibrium must stay there."""
        source, reactivity = 0.15, -0.5 * BETA
        component = PointKinetics(parameters(source=source)).equilibrium(
            reactivity
        )
        settled = march(component, reactivity, 1.0, 500)
        assert settled == pytest.approx(
            -source * GEN_TIME / reactivity, rel=1e-6
        )

    def test_a_source_holds_power_up_against_negative_reactivity(self) -> None:
        """Without one, a subcritical reactor decays to nothing."""
        with_source = PointKinetics(parameters(source=0.15)).initialise(
            power=1.0
        )
        without = PointKinetics(parameters()).initialise(power=1.0)
        held = march(with_source, -BETA, 1.0, 2000)
        decayed = march(without, -BETA, 1.0, 2000)
        assert held > 0.0
        assert decayed < held / 1000


class TestDelayedNeutronData:
    """Group data and the one-group collapse."""

    def test_fractions_are_normalised(self) -> None:
        """Magnitude lives in beta_eff, distribution in the fractions."""
        data = DelayedNeutronData([2.0, 2.0], [1.0, 2.0])
        assert data.fractions == pytest.approx([0.5, 0.5])

    def test_the_shipped_set_is_six_groups(self) -> None:
        """The shipped U-235 thermal set."""
        assert U235_THERMAL_6GROUP.groups == 6
        assert len(U235_THERMAL_6GROUP) == 6
        assert U235_THERMAL_6GROUP.fractions.sum() == pytest.approx(1.0)

    def test_collapse_preserves_the_mean_precursor_lifetime(self) -> None:
        """The property the collapse is chosen to keep."""
        data = U235_THERMAL_6GROUP
        collapsed = data.collapse()
        before = float((data.fractions / data.decay_constants).sum())
        after = float((collapsed.fractions / collapsed.decay_constants).sum())
        assert collapsed.groups == 1
        assert after == pytest.approx(before, rel=1e-12)

    @pytest.mark.parametrize(
        "attr,name,fractions,decay_constants",
        [
            pytest.param(
                "U235_THERMAL_6GROUP",
                "U-235 thermal, 6 group",
                [0.033, 0.219, 0.196, 0.395, 0.115, 0.042],
                [0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01],
                id="thermal",
            ),
            pytest.param(
                "U235_FAST_6GROUP",
                "U-235 fast, 6 group",
                [0.038, 0.213, 0.188, 0.407, 0.128, 0.026],
                [0.0127, 0.0317, 0.115, 0.311, 1.40, 3.87],
                id="fast",
            ),
        ],
    )
    def test_the_shipped_sets_are_keepins(
        self, attr, name, fractions, decay_constants
    ) -> None:
        """Keepin (1965), digit for digit, as the doc comments cite them.

        Exact equality, so a one-digit edit to either constant fails here.
        Each set is looked up by name on ``dt_tools.components``, because
        being public there, and in both ``__all__`` lists, is part of what
        ships.
        """
        assert attr in components.__all__
        assert attr in kinetics.__all__
        data = getattr(components, attr)
        assert data.name == name
        assert data.fractions.tolist() == fractions
        assert data.decay_constants.tolist() == decay_constants

    @pytest.mark.parametrize(
        "data,expected",
        [
            pytest.param(U235_THERMAL_6GROUP, 0.07672, id="thermal"),
            pytest.param(U235_FAST_6GROUP, 0.07841, id="fast"),
        ],
    )
    def test_the_collapsed_constant(self, data, expected) -> None:
        """The one-group λ is 1 / Σ aᵢ/λᵢ, worked by hand from Keepin.

        Thermal: 2.66129 + 7.18033 + 1.76577 + 1.31229 + 0.10088 + 0.01395
        = 13.03451 s, so λ = 0.07672 1/s.

        Fast: 2.99213 + 6.71924 + 1.63478 + 1.30868 + 0.09143 + 0.00672
        = 12.75298 s, so λ = 0.07841 1/s.

        The tolerance is tight enough to reject 0.0786, the collapse of the
        fast set with 0.0318 and 0.116 in groups 2 and 3.
        """
        assert data.collapse().decay_constants[0] == (
            pytest.approx(expected, rel=5e-4)
        )

    def test_collapsing_twice_changes_nothing(self) -> None:
        """One group is already collapsed."""
        once = U235_THERMAL_6GROUP.collapse()
        twice = once.collapse()
        assert twice.decay_constants == pytest.approx(once.decay_constants)

    @pytest.mark.parametrize(
        "fractions,decay,match",
        [
            ([], [], "at least one group"),
            ([1.0, 2.0], [1.0], "2 fractions but 1 decay constants"),
            ([0.0, 1.0], [1.0, 2.0], "every fraction must be > 0"),
            ([1.0, 1.0], [1.0, 0.0], "every decay constant must be > 0"),
            ([-1.0], [1.0], "every fraction must be > 0"),
        ],
    )
    def test_bad_data_rejected(self, fractions, decay, match) -> None:
        """Each way the group data can be wrong reports itself."""
        with pytest.raises(ValueError, match=match):
            DelayedNeutronData(fractions, decay, name="test")

    def test_repr_names_the_set(self) -> None:
        """The repr should identify which data it is."""
        assert "U-235 thermal" in repr(U235_THERMAL_6GROUP)


class TestStateDependentParameters:
    """The point of the parameter layer."""

    def test_constant_parameters_declare_nothing(self) -> None:
        """A constant model adds no requirements."""
        assert parameters().depends_on == frozenset()
        assert PointKinetics(parameters()).requires == {"rho_total", "dt"}

    def test_declared_keys_reach_requires(self) -> None:
        """Not finalizes_from: kinetics solves inside execute, so it needs
        them before it can produce power at all."""
        params = parameters(
            generation_time=Function(
                lambda ctx: GEN_TIME * (1 - 2e-5 * ctx["fuel_temp"]),
                {"fuel_temp"},
            ),
            beta_eff=Interpolated("burnup", [0.0, 30.0], [0.0070, 0.0064]),
        )
        assert params.depends_on == frozenset({"fuel_temp", "burnup"})
        assert PointKinetics(params).requires == {
            "rho_total",
            "dt",
            "fuel_temp",
            "burnup",
        }

    def test_a_missing_key_names_the_kinetics(self) -> None:
        """Not a bare KeyError from inside a parameter."""
        params = parameters(
            beta_eff=Function(lambda ctx: ctx["burnup"], {"burnup"})
        )
        with pytest.raises(KeyError, match="kinetics parameters need"):
            params.evaluate({})

    def test_beta_eff_actually_changes_the_answer(self) -> None:
        """A smaller delayed fraction makes the same reactivity go further."""
        reactivity = 0.1 * BETA
        high = inhour_rate(U235_THERMAL_6GROUP, reactivity, beta_eff=BETA)
        low = inhour_rate(
            U235_THERMAL_6GROUP, reactivity, beta_eff=0.5 * BETA
        )
        assert low > high

    def test_per_group_fractions_can_be_tabulated(self) -> None:
        """Realistic: the relative distribution shifts as plutonium builds in."""
        fresh = [0.038, 0.213, 0.188, 0.407, 0.128, 0.026]
        spent = [0.030, 0.200, 0.190, 0.420, 0.135, 0.025]
        params = parameters(
            fractions=Interpolated("burnup", [0.0, 30.0], [fresh, spent])
        )
        assert params.depends_on == frozenset({"burnup"})
        at_zero = params.evaluate({"burnup": 0.0})
        at_end = params.evaluate({"burnup": 30.0})
        assert at_zero.fractions[0] > at_end.fractions[0]
        assert at_zero.fractions.sum() == pytest.approx(1.0)
        assert at_end.fractions.sum() == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"beta_eff": 0.0}, "beta_eff must be > 0"),
            ({"generation_time": -1.0}, "generation_time must be > 0"),
            ({"source": -1.0}, "source must be >= 0"),
            ({"fractions": [1.0, 2.0]}, "2 entries but this model has 6"),
            ({"decay_constants": [1.0] * 6 + [1.0]}, "7 entries"),
            ({"fractions": [1.0] * 5 + [-1.0]}, "every entry of fractions"),
        ],
    )
    def test_unphysical_parameters_rejected(self, kwargs, match) -> None:
        """Each unphysical value reports itself by name."""
        with pytest.raises(ValueError, match=match):
            parameters(**kwargs).evaluate({})


#: Step sizes for the reuse tests: even, with one change in the middle, so a
#: run both reuses a step's work and has to redo it.
STEPS = [1.0] * 6 + [0.5] * 4 + [1.0] * 6

#: A reactivity per step, Δk/k, that varies so no two steps solve alike.
REACTIVITIES = [
    1.0e-4, 2.0e-4, 1.5e-4, -0.5e-4, 3.0e-4, 2.5e-4, 0.0, 1.2e-4,
    -1.0e-4, 0.8e-4, 2.2e-4, 1.1e-4, -0.3e-4, 0.6e-4, 1.9e-4, 0.4e-4,
]


class TestConstantParametersAreReused:
    """All-Constant parameters are evaluated once, and nothing else changes
    (#134)."""

    def test_evaluated_once_over_many_steps(self, monkeypatch) -> None:
        """Five Constants, each called once, however many steps follow."""
        calls = []
        call = Constant.__call__

        def counting(parameter, ctx):
            calls.append(parameter)
            return call(parameter, ctx)

        monkeypatch.setattr(Constant, "__call__", counting)
        component = PointKinetics(parameters(), efold_limit=None)
        component.initialise(50.0)
        for dt, reactivity in zip(STEPS, REACTIVITIES):
            ctx = {"dt": dt, "rho_total": reactivity}
            component.execute(ctx)
            component.finalize_step(ctx)
        assert len(calls) == 5

    @pytest.mark.parametrize(
        "field,value,expected",
        [
            ("beta_eff", 0.0072, 0.0072),
            ("generation_time", 5.0e-5, 5.0e-5),
            ("source", 1.0e3, 1.0e3),
            ("fractions", [1.0] * 6, np.full(6, 1.0 / 6.0)),
            ("decay_constants", [1.0] * 6, np.ones(6)),
        ],
    )
    def test_a_reassigned_parameter_is_seen(
        self, field, value, expected
    ) -> None:
        """Reassigning any of the five takes effect on the next evaluate,
        given in any form the constructor takes."""
        params = parameters()
        params.evaluate({})
        setattr(params, field, value)
        assert np.array_equal(getattr(params.evaluate({}), field), expected)

    @pytest.mark.parametrize("field", ["fractions", "decay_constants"])
    def test_none_restores_the_datas_values(self, field) -> None:
        """None means the data's values, on assignment as in the
        constructor."""
        params = parameters(**{field: [1.0] * 6})
        params.evaluate({})
        setattr(params, field, None)
        assert np.array_equal(
            getattr(params.evaluate({}), field),
            getattr(parameters().evaluate({}), field),
        )

    @pytest.mark.parametrize(
        "value,match", [("0.0072", "got str"), (None, "got NoneType")]
    )
    def test_a_reassigned_parameter_is_checked(self, value, match) -> None:
        """As the constructor checks it: None stands for nothing in a
        parameter the data has no value for."""
        params = parameters()
        with pytest.raises(TypeError, match=match):
            params.beta_eff = value

    def test_a_value_that_does_not_convert_raises_the_evaluation_error(
        self,
    ) -> None:
        """Evaluating beta_eff raises it, not numpy's conversion for the
        key."""
        params = parameters()
        params.evaluate({})
        params.beta_eff.value = [1.0, [2.0]]
        with pytest.raises(TypeError, match="not 'list'"):
            params.evaluate({})

    def test_a_reassigned_value_is_seen(self) -> None:
        """So is a new value on the Constant itself."""
        params = parameters()
        params.evaluate({})
        params.beta_eff.value = 0.0072
        assert params.evaluate({}).beta_eff == 0.0072

    def test_an_array_edited_in_place_is_seen(self) -> None:
        """And an edit to a Constant's array, which keeps its identity."""
        params = parameters(decay_constants=list(U235_THERMAL_6GROUP.decay_constants))
        params.evaluate({})
        params.decay_constants.value[0] = 1.0
        assert params.evaluate({}).decay_constants[0] == 1.0

    def test_a_list_edited_in_place_is_seen(self) -> None:
        """A list set as the value is compared by content too, not held
        and compared with itself."""
        params = parameters()
        params.decay_constants.value = list(U235_THERMAL_6GROUP.decay_constants)
        params.evaluate({})
        params.decay_constants.value[0] = 1.0
        assert params.evaluate({}).decay_constants[0] == 1.0

    def test_a_negative_zero_is_seen(self) -> None:
        """Bit for bit: -0.0 equals 0.0 but is not the same value."""
        params = parameters()
        params.evaluate({})
        params.source.value = -0.0
        assert math.copysign(1.0, params.evaluate({}).source) == -1.0

    def test_a_new_shape_is_seen(self) -> None:
        """The same bytes in a new shape evaluate to the new shape."""
        params = parameters()
        params.evaluate({})
        params.fractions.value = params.fractions.value.reshape(2, 3)
        assert params.evaluate({}).fractions.shape == (2, 3)

    def test_a_new_group_count_is_checked(self) -> None:
        """The width check runs again against new data."""
        params = parameters()
        params.evaluate({})
        params.data = ONE_GROUP
        with pytest.raises(ValueError, match="6 entries but this model has 1"):
            params.evaluate({})

    def test_a_reassigned_bad_value_is_refused(self) -> None:
        """With the same message as at the first evaluate."""
        params = parameters()
        params.evaluate({})
        params.beta_eff = Constant(0.0)
        with pytest.raises(ValueError, match="beta_eff must be > 0"):
            params.evaluate({})

    @pytest.mark.parametrize("field", ["fractions", "decay_constants"])
    def test_the_reused_arrays_are_read_only(self, field) -> None:
        """No caller can corrupt the set the next one is handed."""
        values = getattr(parameters().evaluate({}), field)
        with pytest.raises(ValueError, match="read-only"):
            values[0] = 1.0

    @pytest.mark.parametrize(
        "field",
        ["beta_eff", "generation_time", "source", "fractions", "decay_constants"],
    )
    @pytest.mark.parametrize(
        "change",
        [lambda evaluated, field: setattr(evaluated, field, 0.5), delattr],
        ids=["rebound", "deleted"],
    )
    def test_the_reused_set_cannot_be_changed(self, field, change) -> None:
        """Nor can its fields be rebound or deleted, which would skip the
        checks for the next caller."""
        params = parameters()
        evaluated = params.evaluate({})
        before = getattr(evaluated, field)
        with pytest.raises(AttributeError):
            change(evaluated, field)
        assert getattr(params.evaluate({}), field) is before

    def test_the_callers_arrays_stay_writable(self) -> None:
        """Only the evaluated copies are frozen, not the data they came
        from: the shipped set's decay constants reach the Constant as is."""
        parameters().evaluate({})
        assert U235_THERMAL_6GROUP.decay_constants.flags.writeable

    @pytest.mark.parametrize(
        "clone",
        [copy.deepcopy, lambda params: pickle.loads(pickle.dumps(params))],
        ids=["deepcopy", "pickle"],
    )
    def test_a_copy_freezes_its_own_set(self, clone) -> None:
        """A copy leaves the stored set behind, whose arrays a copy would
        bring back writable, and builds its own read-only one."""
        params = parameters()
        params.evaluate({})
        copied = clone(params).evaluate({})
        with pytest.raises(ValueError, match="read-only"):
            copied.decay_constants[0] = 99.0

    def test_nothing_reused_is_checkpointed(self) -> None:
        """Checkpoints rebuild the parameters themselves, not what they
        last evaluated to."""
        params = parameters()
        params.evaluate({})
        assert params.state_dict() == {}

    def test_every_step_matches_a_fresh_component(self) -> None:
        """Bit for bit, the power, committed state and precursors of every
        step equal those of fresh parameters and a fresh component started
        from the same state, which reuse nothing.

        Not values recorded from the code before #134: those differ in the
        last bits between numpy 2.2 and 2.4 on the same machine, so CI's
        numpy would fail them. Run on its inputs (``STEPS``,
        ``REACTIVITIES``, 50 W critical), the change gave the same bits as
        the code before it under numpy 2.2, 2.4 and 2.5.
        """

        def fresh(state):
            return PointKinetics(
                parameters(), efold_limit=None, precursor_key="precursors"
            ).set_state(state)

        component = PointKinetics(
            parameters(), efold_limit=None, precursor_key="precursors"
        ).initialise(50.0)
        for dt, reactivity in zip(STEPS, REACTIVITIES):
            start = component.state
            ctx = {"dt": dt, "rho_total": reactivity}
            expected = dict(ctx)
            fresh(start).execute(expected)
            committed = fresh(start)
            committed.finalize_step(ctx)
            component.execute(ctx)
            component.finalize_step(ctx)
            assert ctx["power"] == expected["power"]
            assert np.array_equal(ctx["precursors"], expected["precursors"])
            assert np.array_equal(component.state, committed.state)


class TestAbovePromptCritical:
    """Point kinetics holds past rho = beta; only the step has to shrink."""

    @pytest.mark.parametrize("data", ALL_SETS)
    @pytest.mark.parametrize("dollars", [1.5, 2.0])
    def test_matches_the_inhour_rate(self, data, dollars) -> None:
        """The prompt mode takes over within tens of milliseconds."""
        reactivity = dollars * BETA
        expected = inhour_rate(data, reactivity)
        component = PointKinetics(parameters(data)).initialise(power=1.0)
        march(component, reactivity, 1e-3, 50)
        start = component.power
        march(component, reactivity, 1e-3, 20)
        measured = np.log(component.power / start) / 0.02
        assert measured == pytest.approx(expected, rel=0.01)

    def test_a_resolved_step_commits(self) -> None:
        """$2 at 1 ms e-folds the power 0.15 times per step."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        assert march(component, 2.0 * BETA, 1e-3, 5) > 1.0

    def test_below_beta_is_fine(self) -> None:
        """Delayed critical is normal operation."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        assert march(component, 0.99 * BETA, 0.1, 5) > 1.0


class TestEfoldLimit:
    """A step whose power outruns any feedback is refused."""

    def test_an_unresolved_step_raises_on_commit(self) -> None:
        """$2 at 10 ms e-folds 1.5 times, past the default limit of one."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        with pytest.raises(UnresolvedStepError, match="efold_limit=1") as info:
            Twin().add(component).step({"rho_total": 2.0 * BETA, "dt": 0.01})
        error = info.value
        assert "or efold_limit=None if" in str(error)
        assert error.growth_rate == pytest.approx(
            inhour_rate(U235_THERMAL_6GROUP, 2.0 * BETA), rel=1e-6
        )
        assert error.dt == pytest.approx(0.01)
        assert component.power == pytest.approx(1.0)

    def test_a_tighter_limit_is_enforced(self) -> None:
        """$2 at 5 ms e-folds 0.75 times: inside the default, past 0.5."""
        default = PointKinetics(parameters()).initialise(power=1.0)
        assert march(default, 2.0 * BETA, 0.005, 1) > 1.0
        component = PointKinetics(
            parameters(), efold_limit=0.5
        ).initialise(power=1.0)
        with pytest.raises(
            UnresolvedStepError, match="efold_limit=0.5"
        ) as info:
            component.finalize_step({"rho_total": 2.0 * BETA, "dt": 0.005})
        assert info.value.efold_limit == pytest.approx(0.5)

    def test_the_message_names_the_units_trap(self) -> None:
        """Reactivity in dollars is the usual cause of tripping this."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        with pytest.raises(UnresolvedStepError) as info:
            Twin().add(component).step({"rho_total": 1.0, "dt": 0.01})
        assert "not dollars" in str(info.value)
        assert info.value.reactivity == pytest.approx(1.0)

    def test_the_limit_can_be_removed(self) -> None:
        """For a reactivity that really is constant across the step."""
        component = PointKinetics(
            parameters(), efold_limit=None
        ).initialise(power=1.0)
        assert march(component, 2.0 * BETA, 0.01, 2) > 1.0

    def test_overflow_raises_without_a_limit(self) -> None:
        """Even on a sweep: an infinite power is no use to an iteration."""
        component = PointKinetics(
            parameters(), efold_limit=None
        ).initialise(power=1.0)
        with pytest.raises(UnresolvedStepError, match="overflowed"):
            component.execute({"rho_total": 1.0, "dt": 1.0})

    def test_a_sweep_may_overshoot_without_aborting(self) -> None:
        """Checked once per step, not per sweep, so a transient iterate past
        the limit does not kill a model that converges within it."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        ctx = {"rho_total": 2.0 * BETA, "dt": 0.01}
        component.execute(ctx)  # a sweep at an overshooting value: no raise
        ctx["rho_total"] = 0.5 * BETA
        component.finalize_step(ctx)  # converged within the limit: commits
        assert component.power > 1.0

    def test_following_the_advice_commits(self) -> None:
        """The dt the message advises is one the limit accepts.

        $0.6121 at 10 s was advised 2.96 s, which was refused again.
        """
        for dollars in [0.6121, *np.linspace(0.6, 3.0, 200)]:
            reactivity = dollars * BETA
            component = PointKinetics(parameters()).initialise(power=1.0)
            with pytest.raises(UnresolvedStepError) as info:
                component.finalize_step({"rho_total": reactivity, "dt": 10.0})
            advised = float(ADVICE.search(str(info.value)).group(1))
            component.finalize_step({"rho_total": reactivity, "dt": advised})

    def test_advice_a_hair_under_a_round_dt_commits(self) -> None:
        """A limit an ulp below ``growth * dt`` for a three-figure dt: the
        quotient can round back up onto that dt, which the limit refuses."""
        reactivity = 2.0 * BETA
        _, rate = parameters().evaluate({}).propagate(
            reactivity, np.ones(7), 1.0
        )
        for figures in range(100, 1000):
            limit = math.nextafter(rate * figures * 1e-4, 0.0)
            component = PointKinetics(
                parameters(), efold_limit=limit
            ).initialise(power=1.0)
            with pytest.raises(UnresolvedStepError) as info:
                component.finalize_step({"rho_total": reactivity, "dt": 1.0})
            advised = float(ADVICE.search(str(info.value)).group(1))
            component.finalize_step({"rho_total": reactivity, "dt": advised})

    def test_the_printed_efolds_exceed_the_limit(self) -> None:
        """A step just past the limit does not read as "1 times ... past 1"."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        reactivity = 2.0 * BETA
        rate = inhour_rate(U235_THERMAL_6GROUP, reactivity)
        dt = (1.0 + 1e-7) / rate
        with pytest.raises(UnresolvedStepError) as info:
            component.finalize_step({"rho_total": reactivity, "dt": dt})
        assert float(EFOLDS.search(str(info.value)).group(1)) > 1.0

    def test_an_overflow_past_the_limit_advises_a_dt(self) -> None:
        """$3 at 100 s is about 30,500 e-folds: the limit is what to point at."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        with pytest.raises(UnresolvedStepError, match="Take dt <=") as info:
            component.execute({"rho_total": 3.0 * BETA, "dt": 100.0})
        assert info.value.efold_limit == pytest.approx(1.0)

    def test_an_overflow_within_the_limit_says_overflowed(self) -> None:
        """$3 at 3 s is about 910 e-folds: inside a limit of 1000, but
        past what a float holds, so a smaller dt is the only advice."""
        component = PointKinetics(
            parameters(), efold_limit=1000.0
        ).initialise(power=1.0)
        with pytest.raises(UnresolvedStepError, match="overflowed") as info:
            component.execute({"rho_total": 3.0 * BETA, "dt": 3.0})
        assert info.value.efold_limit is None

    def test_a_zero_state_does_not_overflow(self) -> None:
        """No power and no source stays at zero, however fast the mode."""
        component = PointKinetics(
            parameters(source=0.0), efold_limit=None
        ).initialise(power=0.0)
        march(component, 3.0 * BETA, 100.0, 1)
        assert component.power == 0.0
        assert np.all(component.state == 0.0)

    @pytest.mark.parametrize("limit", [0.0, -1.0])
    def test_the_limit_must_be_positive(self, limit: float) -> None:
        """A limit of zero would refuse every growing step."""
        with pytest.raises(ValueError, match="efold_limit must be > 0"):
            PointKinetics(parameters(), efold_limit=limit)

    def test_the_old_name_is_refused(self) -> None:
        """No alias: ``step_limit`` is MultigroupKinetics's, which differs."""
        with pytest.raises(TypeError, match="step_limit"):
            PointKinetics(parameters(), step_limit=1.0)  # type: ignore[call-arg]

    def test_the_error_keeps_only_the_new_name(self) -> None:
        """The error names the limit as the constructor does."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        with pytest.raises(UnresolvedStepError) as info:
            component.finalize_step({"rho_total": 2.0 * BETA, "dt": 0.01})
        assert not hasattr(info.value, "step_limit")


class TestComponent:
    """Contract and state handling."""

    def test_declares_power(self) -> None:
        """Power is the output; precursors are state."""
        assert PointKinetics(parameters()).provides == {"power"}

    def test_precursors_are_private_unless_asked_for(self) -> None:
        """State, not an output, by default."""
        assert "precursors" not in PointKinetics(parameters()).provides
        published = PointKinetics(parameters(), precursor_key="precursors")
        assert published.provides == {"power", "precursors"}

    def test_publishing_precursors_gives_one_per_group(self) -> None:
        """Eight groups, eight precursors."""
        component = PointKinetics(
            parameters(SYNTHETIC_8GROUP), precursor_key="precursors"
        ).initialise(power=1.0)
        ctx = {"rho_total": 0.0, "dt": 0.01}
        component.execute(ctx)
        assert ctx["precursors"].size == 8

    def test_commit_reuses_the_converged_sweep(self, monkeypatch) -> None:
        """finalize_step at the last sweep's inputs does not solve again,
        and any change to those inputs does."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        evaluated = type(parameters().evaluate({}))
        solves = []
        solve = evaluated.propagate
        monkeypatch.setattr(
            evaluated,
            "propagate",
            lambda *args: solves.append(args) or solve(*args),
        )
        ctx = {"rho_total": 0.5 * BETA, "dt": 0.01}
        component.execute(ctx)
        component.finalize_step(ctx)
        assert len(solves) == 1
        component.execute(ctx)  # same inputs, but a new committed state
        ctx["dt"] = 0.02
        component.execute(ctx)
        assert len(solves) == 3

    @pytest.mark.parametrize(
        "field, value",
        [
            ("beta_eff", lambda t: 0.0073 - 1e-6 * t),
            ("generation_time", lambda t: GEN_TIME * (1.0 + 0.01 * (t - 300.0))),
            ("source", lambda t: 1.0 + 0.1 * (t - 300.0)),
            (
                "fractions",
                lambda t: U235_THERMAL_6GROUP.fractions
                * np.r_[1.0 + 0.1 * (t - 300.0), np.ones(5)],
            ),
            (
                "decay_constants",
                lambda t: U235_THERMAL_6GROUP.decay_constants
                * (1.0 + 0.01 * (t - 300.0)),
            ),
        ],
    )
    def test_a_parameter_that_moves_is_solved_again(self, field, value) -> None:
        """A commit whose parameters moved since the last sweep, with the
        same reactivity, dt and state, gives what a fresh commit gives."""
        function = Function(lambda ctx: value(ctx["T"]), {"T"})

        def component():
            return PointKinetics(
                parameters(**{field: function})
            ).initialise(power=1.0, ctx={"T": 300.0})

        swept = component()
        swept.execute({"rho_total": 0.002, "dt": 0.1, "T": 300.0})
        swept.finalize_step({"rho_total": 0.002, "dt": 0.1, "T": 310.0})
        fresh = component()
        fresh.finalize_step({"rho_total": 0.002, "dt": 0.1, "T": 310.0})
        np.testing.assert_array_equal(swept.state, fresh.state)

    @pytest.mark.parametrize("field", ["fractions", "decay_constants"])
    def test_a_parameter_in_a_new_shape_is_solved_again(self, field) -> None:
        """The same bytes in a new shape are not handed the stored step.
        A fresh step cannot broadcast a (2, 3) set, so it raises."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        ctx = {"rho_total": 0.002, "dt": 0.1}
        component.execute(ctx)
        constant = getattr(component.parameters, field)
        constant.value = constant.value.reshape(2, 3)
        with pytest.raises(ValueError, match="broadcast"):
            component.execute(ctx)

    def test_keys_are_configurable(self) -> None:
        """So two kinetics models can coexist."""
        component = PointKinetics(
            parameters(),
            reactivity_key="rho",
            dt_key="step",
            power_key="p",
        )
        assert component.requires == {"rho", "step"}
        assert component.provides == {"p"}

    def test_execute_is_repeatable(self) -> None:
        """What Gauss-Seidel requires."""
        component = PointKinetics(parameters()).initialise(power=1.0e5)
        ctx = {"rho_total": 0.1 * BETA, "dt": 0.05}
        first = None
        for _ in range(10):
            component.execute(ctx)
            first = ctx["power"] if first is None else first
            assert ctx["power"] == pytest.approx(first)
        assert component.power == pytest.approx(1.0e5)

    def test_finalize_commits(self) -> None:
        """Only finalize may advance the state."""
        component = PointKinetics(parameters()).initialise(power=1.0e5)
        ctx = {"rho_total": 0.1 * BETA, "dt": 0.05}
        component.execute(ctx)
        component.finalize_step(ctx)
        assert component.power > 1.0e5

    def test_state_is_power_then_precursors(self) -> None:
        """The ordering the matrix assumes."""
        component = PointKinetics(parameters()).initialise(power=1.0e5)
        assert component.state.size == 7
        assert component.state[0] == pytest.approx(1.0e5)

    def test_state_is_a_copy(self) -> None:
        """Mutating it must not reach into the component."""
        component = PointKinetics(parameters()).initialise(power=1.0e5)
        component.state[0] = 0.0
        assert component.power == pytest.approx(1.0e5)

    def test_set_state_replaces_and_chains(self) -> None:
        """set_state replaces and returns self."""
        component = PointKinetics(parameters())
        values = np.arange(7, dtype=float)
        assert component.set_state(values) is component
        assert component.state == pytest.approx(values)

    def test_set_state_length_is_checked(self) -> None:
        """A restart must match the group count."""
        with pytest.raises(ValueError, match="needs 7"):
            PointKinetics(parameters()).set_state([1.0, 2.0])

    @pytest.mark.parametrize("dt", [0.0, -1.0])
    def test_non_positive_dt_rejected(self, dt: float) -> None:
        """A step must advance time."""
        component = PointKinetics(parameters()).initialise(power=1.0)
        with pytest.raises(ValueError, match="must be > 0"):
            component.execute({"rho_total": 0.0, "dt": dt})

    def test_negative_initial_power_rejected(self) -> None:
        """Negative power is unphysical."""
        with pytest.raises(ValueError, match="power must be >= 0"):
            PointKinetics(parameters()).initialise(power=-1.0)

    def test_equilibrium_needs_a_source(self) -> None:
        """Without one there is no subcritical steady state."""
        with pytest.raises(ValueError, match="needs a source"):
            PointKinetics(parameters()).equilibrium(-BETA)

    def test_equilibrium_needs_negative_reactivity(self) -> None:
        """At or above critical there is no equilibrium."""
        with pytest.raises(ValueError, match="only below critical"):
            PointKinetics(parameters(source=0.15)).equilibrium(0.0)

    def test_repr_names_the_group_count(self) -> None:
        """The repr should say how many groups."""
        assert "groups=6" in repr(PointKinetics(parameters()))


def reference(component, reactivity, duration, step=1e-5):
    """Classical RK4 at a step far below every timescale, from the
    component's committed state."""
    evaluated = component.parameters.evaluate({})
    matrix = evaluated.matrix(reactivity)
    source = evaluated.source_vector()
    state = component.state

    def rate(y):
        return matrix @ y + source

    for _ in range(int(round(duration / step))):
        k1 = rate(state)
        k2 = rate(state + 0.5 * step * k1)
        k3 = rate(state + 0.5 * step * k2)
        k4 = rate(state + step * k3)
        state = state + step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return state


class TestExactStep:
    """The step is the exact solution at the step's reactivity."""

    @pytest.mark.parametrize("data", ALL_SETS)
    @pytest.mark.parametrize("dollars", [-3.0, 0.0, 0.5, 1.0, 2.0])
    def test_one_step_matches_a_fine_reference(self, data, dollars) -> None:
        """Power and every precursor, with a source so its term is tested."""
        component = PointKinetics(
            parameters(data, source=0.15), efold_limit=None
        ).initialise(power=1.0)
        expected = reference(component, dollars * BETA, 0.02)
        ctx = {"rho_total": dollars * BETA, "dt": 0.02}
        component.finalize_step(ctx)
        assert component.state == pytest.approx(expected, rel=1e-8)

    @pytest.mark.parametrize("dollars,dt", [(0.5, 1.0), (0.9, 1.0),
                                            (1.5, 0.05)])
    def test_one_step_equals_many(self, dollars, dt) -> None:
        """No step-size error at constant reactivity. At $0.9 and 1 s,
        implicit Euler returned a negative power."""
        reactivity = dollars * BETA
        one = PointKinetics(parameters(), efold_limit=None).initialise(1.0)
        many = PointKinetics(parameters(), efold_limit=None).initialise(1.0)
        march(one, reactivity, dt, 1)
        march(many, reactivity, dt / 1000, 1000)
        assert one.power > 0.0
        assert one.state == pytest.approx(many.state, rel=1e-9)

    @pytest.mark.parametrize("dt", [0.5, 50.0])
    def test_a_fixed_point_holds_at_any_step(self, dt: float) -> None:
        """A fixed point is a fixed point at any resolution."""
        component = PointKinetics(parameters()).initialise(power=1.0e5)
        assert march(component, 0.0, dt, 20) == pytest.approx(
            1.0e5, rel=1e-9
        )


class TestTwinIntegration:
    """Behaviour inside a real twin."""

    def test_resolves_as_a_plain_step(self) -> None:
        """Alone it forms no cycle."""
        twin = Twin().add(PointKinetics(parameters()))
        plan = twin.validate({"rho_total": 0.0, "dt": 0.1})
        assert len(plan) == 1

    def test_temperature_feedback_closes_a_loop(self) -> None:
        """The cycle kinetics exists inside: power heats the fuel, which
        reduces reactivity, which reduces power."""

        class Feedback(Component):
            name = "feedback"
            requires = {"power"}
            provides = {"rho_total"}

            def execute(self, ctx):
                # -1e-5 dk/k per unit power above 1.0
                ctx["rho_total"] = 0.3 * BETA - 1.0e-5 * (ctx["power"] - 1.0)

        component = PointKinetics(parameters()).initialise(power=1.0)
        twin = Twin().add_all([component, Feedback()])
        # rho_total is the cut edge here, so it is what needs seeding.
        seed = {"rho_total": 0.3 * BETA, "dt": 0.5}
        plan = twin.validate(seed)
        assert len(plan) == 1  # one coupled group

        # Approach takes about 1000 s: the slowest precursor has an 81 s time
        # constant and the loop gain stretches that further. The fixed point
        # itself does not depend on the step size.
        for _ in range(3000):
            ctx = twin.step(seed)

        # Settles exactly where the feedback cancels the insertion.
        assert ctx["power"] == pytest.approx(1.0 + 0.3 * BETA / 1.0e-5, rel=1e-6)
        assert ctx["rho_total"] == pytest.approx(0.0, abs=1e-9)

    def test_a_state_dependent_generation_time_works_in_a_twin(self) -> None:
        """A parameter reading the context works end to end in a twin."""
        params = parameters(
            generation_time=Function(
                lambda ctx: GEN_TIME * (1.0 - 1.0e-4 * ctx["fuel_temp"]),
                {"fuel_temp"},
            )
        )
        component = PointKinetics(params).initialise(
            power=1.0, ctx={"fuel_temp": 300.0}
        )
        twin = Twin().add(component)
        ctx = twin.step({"rho_total": 0.0, "dt": 0.05, "fuel_temp": 300.0})
        assert ctx["power"] == pytest.approx(1.0, rel=1e-9)

    def test_run_does_not_advance_the_state(self) -> None:
        """run evaluates without advancing."""
        component = PointKinetics(parameters()).initialise(power=1.0e5)
        twin = Twin().add(component)
        for _ in range(5):
            twin.run({"rho_total": 0.5 * BETA, "dt": 0.05})
        assert component.power == pytest.approx(1.0e5)


class TestFixedSettings:
    """The precursor state is sized from the parameters once (#147)."""

    def test_a_new_parameter_set_is_refused(self) -> None:
        """A one-group set would meet a six-group state."""
        component = PointKinetics(parameters()).initialise(1.0)
        refused(component, "parameters", parameters(ONE_GROUP))
        assert component.parameters.groups == 6
        fresh = PointKinetics(parameters()).initialise(1.0)
        assert march(component, 0.001, 0.1, 5) == march(fresh, 0.001, 0.1, 5)

    def test_following_the_advice_sizes_the_state(self) -> None:
        """Building with the advised argument gives the new set (rule 2)."""
        one_group = parameters(ONE_GROUP)
        argument = refused(PointKinetics(parameters()), "parameters", one_group)
        component = PointKinetics(**{argument: one_group}).initialise(1.0)
        assert component.parameters is one_group
        assert component.state.shape == (2,)

"""Tests for inverse point kinetics.

The oracle is point kinetics: :class:`PointKinetics` steps exactly at a
constant reactivity, so a power history it produces has a known reactivity
behind it. ``constant_reactivity`` must undo that step exactly;
``linear_power`` must converge to it as the samples close up.
"""

import subprocess
import sys
from decimal import Decimal, localcontext

import numpy as np
import pytest

from dt_tools import HoldLastGood, Twin
from dt_tools.components.parameters import Constant, Function
from dt_tools.components import kinetics
from dt_tools.components.kinetics import (
    U235_THERMAL_6GROUP,
    InversePointKinetics,
    KineticsParameters,
    PointKinetics,
)
from tests.fixed import refused

BETA = 0.0070
GEN_TIME = 42e-6
CENT = 0.01 * BETA

MODES = ["linear_power", "constant_reactivity"]


def parameters(data=U235_THERMAL_6GROUP, **kwargs):
    """The parameter set the figures quoted in #50 were computed with."""
    kwargs.setdefault("beta_eff", BETA)
    kwargs.setdefault("generation_time", GEN_TIME)
    return KineticsParameters(data, **kwargs)


def simulate(params, times, reactivity, extra=None, start=50.0):
    """Power and state at each sample from exact PointKinetics steps, holding
    ``reactivity[k]`` across the interval that ends at ``times[k + 1]``."""
    forward = PointKinetics(params, efold_limit=None)
    forward.initialise(start, ctx=None if extra is None else extra(0))
    power, states = [start], [forward.state]
    for k, (dt, rho) in enumerate(zip(np.diff(times), reactivity)):
        ctx = {"dt": dt, "rho_total": rho}
        if extra is not None:
            ctx.update(extra(k))
        forward.finalize_step(ctx)
        power.append(forward.power)
        states.append(forward.state)
    return np.array(power), states


def invert(component, times, power, extra=None):
    """Drive *component* over a power history in a plain loop, as the
    docstring does, returning one reactivity per sample after the first."""
    reactivity = []
    for k, (dt, p) in enumerate(zip(np.diff(times), power[1:])):
        ctx = {"dt": dt, "power": p}
        if extra is not None:
            ctx.update(extra(k))
        component.execute(ctx)
        component.finalize_step(ctx)
        reactivity.append(ctx["rho_measured"])
    return np.array(reactivity)


@pytest.mark.parametrize("mode", MODES)
class TestEquilibrium:
    """Constant power from ``initialize`` is an equilibrium."""

    def test_a_critical_start_reads_zero(self, mode) -> None:
        """No source: constant power is exactly critical."""
        times = np.arange(0.0, 50.0)
        power = np.full(times.size, 50.0)
        component = InversePointKinetics(
            parameters(), between_samples=mode
        ).initialize(power[0])
        assert invert(component, times, power) == pytest.approx(
            0.0, abs=1e-12 * CENT
        )

    def test_a_source_driven_start_reads_minus_s_lambda_over_n(
        self, mode
    ) -> None:
        """With a source, the same state holds n against rho = -S Lambda/n,
        and is the state PointKinetics.equilibrium gives there."""
        source, held = 2.0e3, 50.0
        times = np.arange(0.0, 50.0)
        power = np.full(times.size, held)
        component = InversePointKinetics(
            parameters(source=source), between_samples=mode
        ).initialize(held)
        expected = -source * GEN_TIME / held

        forward = PointKinetics(parameters(source=source))
        forward.equilibrium(expected)
        assert component.state == pytest.approx(forward.state, rel=1e-12)
        assert invert(component, times, power) == pytest.approx(
            expected, abs=1e-12 * CENT
        )


def exact_precursors(start, end, dt):
    """The linear-power precursor integral from zero inventory, in 50-digit
    decimal arithmetic, through the difference form that cancels in float.

    ``C_i = (beta_i / Lambda) * [n0 (1 - e^{-z}) / lambda
    + (n1 - n0)/dt * (dt/lambda - (1 - e^{-z}) / lambda^2)]``, ``z = lambda dt``.
    """
    data = U235_THERMAL_6GROUP
    with localcontext() as context:
        context.prec = 50
        n0, n1, span = Decimal(start), Decimal(end), Decimal(dt)
        values = []
        for fraction, decay in zip(data.fractions, data.decay_constants):
            rate = Decimal(float(decay))
            decayed = 1 - (-rate * span).exp()
            integral = n0 * decayed / rate + (n1 - n0) / span * (
                span / rate - decayed / rate**2
            )
            production = Decimal(float(fraction)) * Decimal(BETA) / Decimal(
                GEN_TIME
            )
            values.append(float(production * integral))
    return np.array(values)


class TestPrecursorIntegral:
    """The linear-power precursor update is exact, at any step."""

    @pytest.mark.parametrize("dt", [1e-6, 1e-3, 0.01, 0.08, 1.0, 100.0])
    def test_matches_a_high_precision_reference(self, dt) -> None:
        """At 1 us the difference form is wrong by about 1e-8 relative on
        the slowest group; the step must not be.  At 0.01 and 0.08 s the
        slow groups have lambda*dt near 1e-3 to 1e-2, where the closed form
        of phi_2 loses about eps/|x|: summing its series there is what keeps
        the step within 2e-15 (a series used only below 1e-3 gives 8.5e-14,
        below 1e-2, 2.4e-15)."""
        start, end = 1.0, 3.0
        component = InversePointKinetics(
            parameters(), precursor_key="precursors"
        ).set_state([start] + [0.0] * U235_THERMAL_6GROUP.groups)
        ctx = {"dt": dt, "power": end}
        component.execute(ctx)
        # abs=0: these inventories are about 1e-5, so approx's default
        # absolute tolerance of 1e-12 would hide a 1e-8 relative error.
        assert ctx["precursors"] == pytest.approx(
            exact_precursors(start, end, dt), rel=2e-15, abs=0.0
        )


def ramp(times, cents=10.0, duration=100.0):
    """0 to *cents* over *duration*, then held, at each of *times*."""
    return np.minimum(times / duration, 1.0) * cents * CENT


def step(times, cents, at=10.0):
    """Zero, then *cents* from *at* on."""
    return np.where(times >= at, cents * CENT, 0.0)


class TestConstantReactivity:
    """The exact inverse of the forward step: a round trip through
    :class:`PointKinetics` gives back its reactivity and its state."""

    def round_trip(self, params, times, reactivity, extra=None):
        """PointKinetics, then its inverse; the reactivities and final states."""
        power, states = simulate(params, times, reactivity, extra)
        component = InversePointKinetics(
            params, between_samples="constant_reactivity"
        ).initialize(power[0], ctx=None if extra is None else extra(0))
        recovered = invert(component, times, power, extra)
        return recovered, component.state, states[-1]

    @pytest.mark.parametrize(
        "history",
        [
            pytest.param(ramp, id="ramp"),
            pytest.param(lambda t: step(t, 10.0), id="step-up"),
            pytest.param(lambda t: step(t, -10.0), id="step-down"),
        ],
    )
    def test_recovers_the_forward_reactivity(self, history) -> None:
        """Every interval, including the one the step happens in."""
        times = np.arange(0.0, 151.0)
        reactivity = history(times[1:])
        recovered, state, expected = self.round_trip(
            parameters(), times, reactivity
        )
        assert recovered == pytest.approx(reactivity, rel=1e-10, abs=1e-12 * CENT)
        assert state == pytest.approx(expected, rel=1e-10)

    def test_uneven_spacing_and_context_dependent_parameters(self) -> None:
        """Lambda and beta move with a temperature that moves every step."""
        rng = np.random.default_rng(7)
        times = np.concatenate([[0.0], np.cumsum(rng.uniform(0.2, 3.0, 80))])
        temperature = 300.0 + 2.0 * np.arange(times.size)
        params = parameters(
            beta_eff=Function(
                lambda ctx: BETA * (1.0 - 1e-4 * (ctx["fuel_temp"] - 300.0)),
                {"fuel_temp"},
            ),
            generation_time=Function(
                lambda ctx: GEN_TIME * (1.0 + 1e-3 * (ctx["fuel_temp"] - 300.0)),
                {"fuel_temp"},
            ),
        )
        reactivity = ramp(times[1:], duration=times[-1])

        def extra(k):
            return {"fuel_temp": temperature[k]}

        recovered, state, expected = self.round_trip(
            params, times, reactivity, extra
        )
        assert recovered == pytest.approx(reactivity, rel=1e-10, abs=1e-12 * CENT)
        assert state == pytest.approx(expected, rel=1e-10)

    def test_the_search_starts_at_the_linear_power_reactivity(
        self, monkeypatch
    ) -> None:
        """A cost, not an answer: the root is unique wherever the bracket
        starts. Seeded at the linear-power reactivity, a ramp at 1 Hz takes
        9 forward steps a sample; seeded at zero it would take 14 to 16.
        Counted through the forward step itself, the one internal this
        test reaches for, since nothing public sees the cost."""
        steps = []
        propagate = kinetics._Evaluated.propagate  # pylint: disable=protected-access

        def counting(self, *args, **kwargs):
            steps.append(1)
            return propagate(self, *args, **kwargs)

        times = np.arange(0.0, 41.0)
        power, _ = simulate(parameters(), times, ramp(times[1:], duration=40.0))
        component = InversePointKinetics(
            parameters(), between_samples="constant_reactivity"
        ).initialize(power[0])
        monkeypatch.setattr(kinetics._Evaluated, "propagate", counting)  # pylint: disable=protected-access
        per_sample = []
        for dt, p in zip(np.diff(times), power[1:]):
            ctx = {"dt": dt, "power": p}
            steps.clear()
            component.execute(ctx)
            per_sample.append(len(steps))
            component.finalize_step(ctx)
        assert max(per_sample) <= 10

    @pytest.mark.parametrize("dollars", [2.0, 5.0])
    def test_far_above_prompt_critical(self, dollars) -> None:
        """At $5 the power grows by e^670 in the one step, so widening the
        bracket overflows the forward step; that must count as too high."""
        times = np.array([0.0, 1.0])
        reactivity = np.array([dollars * BETA])
        recovered, state, expected = self.round_trip(
            parameters(), times, reactivity
        )
        assert recovered == pytest.approx(reactivity, rel=1e-10)
        assert state == pytest.approx(expected, rel=1e-10)


@pytest.fixture(name="fine_ramp", scope="module")
def fixture_fine_ramp():
    """The ramp's forward power at 10 ms, each substep at its midpoint
    reactivity: within 1e-6 cents of a 5 ms run, far below what is tested."""
    times = np.arange(0.0, 120.005, 0.01)
    power, _ = simulate(parameters(), times, ramp(0.5 * (times[1:] + times[:-1])))
    return times, power


class TestLinearPower:
    """Converges to point kinetics as the samples close up."""

    def ramp_error(self, fine_ramp, interval):
        """Largest reactivity error over the ramp, in cents, at *interval*."""
        stride = int(round(interval / 0.01))
        times, power = fine_ramp[0][::stride], fine_ramp[1][::stride]
        component = InversePointKinetics(parameters()).initialize(power[0])
        recovered = invert(component, times, power)
        return float(np.max(np.abs(recovered - ramp(times[1:])))) / CENT

    def test_a_ramp_converges_at_second_order(self, fine_ramp) -> None:
        """8.3e-3, 2.2e-3 and 5.7e-4 cents at 2, 1 and 0.5 s in #50's
        prototype. The backward slope's first-order error is scaled by
        Lambda, so it does not show."""
        errors = {
            interval: self.ramp_error(fine_ramp, interval)
            for interval in (2.0, 1.0, 0.5)
        }
        assert errors[2.0] < 8.5e-3
        assert errors[1.0] < 2.3e-3
        assert errors[0.5] < 6.0e-4
        for coarse, fine in ((2.0, 1.0), (1.0, 0.5)):
            assert np.log2(errors[coarse] / errors[fine]) == pytest.approx(
                2.0, abs=0.1
            )

    @pytest.mark.parametrize("cents", [10.0, -10.0])
    def test_a_step_is_followed_from_the_next_sample_on(self, cents) -> None:
        """The step lands mid-interval, at 10.5 s, so the forward power kinks
        inside the interval ending at 11 s and a straight line cannot follow
        it there. That sample is left out; from 12 s on the error is within
        0.5 % of the step, and decays with the precursor groups."""
        exact = np.arange(0.0, 150.5, 0.5)
        power, _ = simulate(parameters(), exact, step(exact[:-1], cents, 10.5))
        times, power = exact[::2], power[::2]
        component = InversePointKinetics(parameters()).initialize(power[0])
        error = np.abs(
            invert(component, times, power) - step(times[1:], cents, 10.5)
        ) / abs(cents * CENT)

        after = times[1:] >= 12.0
        assert np.all(error[after] < 0.005)
        assert error[times[1:] == 60.0][0] < 0.1 * error[times[1:] == 12.0][0]
        assert np.all(error[times[1:] < 11.0] < 1e-12)


@pytest.fixture(name="history")
def fixture_history():
    """A 10-cent step at 1 Hz, sampled from exact point kinetics."""
    times = np.arange(0.0, 40.0)
    power, _ = simulate(parameters(), times, step(times[1:], 10.0, 5.0))
    return times, power


@pytest.mark.parametrize("mode", MODES)
class TestComponent:
    """The component contract, in both modes."""

    def test_a_plain_loop_matches_a_twin(self, mode, history) -> None:
        """No twin is needed; driving one gives the same answer."""
        times, power = history
        alone = InversePointKinetics(parameters(), between_samples=mode)
        expected = invert(alone.initialize(power[0]), times, power)

        component = InversePointKinetics(
            parameters(), between_samples=mode
        ).initialize(power[0])
        twin = Twin().add(component)
        recovered = [
            twin.step({"dt": dt, "power": p})["rho_measured"]
            for dt, p in zip(np.diff(times), power[1:])
        ]
        assert recovered == pytest.approx(expected, rel=1e-14, abs=1e-20)
        assert component.state == pytest.approx(alone.state, rel=1e-14)

    def test_execute_is_repeatable_and_only_finalize_advances(
        self, mode, history
    ) -> None:
        """What Gauss-Seidel requires."""
        _, power = history
        component = InversePointKinetics(
            parameters(), between_samples=mode
        ).initialize(power[0])
        before = component.state
        ctx = {"dt": 1.0, "power": power[10]}
        readings = []
        for _ in range(3):
            component.execute(ctx)
            readings.append(ctx["rho_measured"])
        assert readings == [readings[0]] * 3
        assert component.state == pytest.approx(before, rel=0.0, abs=0.0)

        component.finalize_step(ctx)
        assert component.state[0] == power[10]

    def test_a_checkpoint_mid_history_continues_identically(
        self, mode, history
    ) -> None:
        """Saved after 15 samples, loaded into a fresh component."""
        times, power = history
        original = InversePointKinetics(
            parameters(), between_samples=mode
        ).initialize(power[0])
        invert(original, times[:16], power[:16])
        saved = original.state_dict()

        restored = InversePointKinetics(parameters(), between_samples=mode)
        restored.load_state_dict(saved)
        assert invert(restored, times[15:], power[15:]) == pytest.approx(
            invert(original, times[15:], power[15:]), rel=0.0, abs=0.0
        )

    def test_precursors_are_published_when_asked(self, mode, history) -> None:
        """State, not an output, unless a key is given."""
        _, power = history
        assert InversePointKinetics(parameters()).provides == {"rho_measured"}
        component = InversePointKinetics(
            parameters(), between_samples=mode, precursor_key="precursors"
        ).initialize(power[0])
        assert component.provides == {"rho_measured", "precursors"}
        ctx = {"dt": 1.0, "power": power[10]}
        component.execute(ctx)
        component.finalize_step(ctx)
        assert ctx["precursors"] == pytest.approx(
            component.state[1:], rel=0.0, abs=0.0
        )


class TestContract:
    """Keys, and what the component refuses."""

    def test_keys_are_configurable(self) -> None:
        """Parameter keys join the requirements, as for PointKinetics."""
        params = parameters(
            generation_time=Function(lambda ctx: GEN_TIME, {"fuel_temp"})
        )
        component = InversePointKinetics(
            params, power_key="p", dt_key="step", reactivity_key="rho"
        )
        assert component.requires == {"p", "step", "fuel_temp"}
        assert component.provides == {"rho"}

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("power", [0.0, -1.0, np.nan, np.inf])
    def test_unphysical_power_is_rejected_everywhere(self, mode, power) -> None:
        """In execute, initialize, and the first entry of set_state."""

        def build():
            return InversePointKinetics(parameters(), between_samples=mode)

        component = build().initialize(1.0)
        with pytest.raises(ValueError, match="finite and > 0"):
            component.execute({"dt": 1.0, "power": power})
        with pytest.raises(ValueError, match="finite and > 0"):
            build().initialize(power)
        with pytest.raises(ValueError, match="finite and > 0"):
            build().set_state([power] + [1.0] * 6)

    @pytest.mark.parametrize("mode", MODES)
    def test_a_step_before_initialize_is_rejected(self, mode) -> None:
        """Unset, the committed power is zero: no precursor history to
        invert from, so a reading would be invented."""
        component = InversePointKinetics(parameters(), between_samples=mode)
        with pytest.raises(ValueError, match=r"initialize\(\) or set_state"):
            component.execute({"dt": 1.0, "power": 50.0})
        with pytest.raises(ValueError, match=r"initialize\(\) or set_state"):
            component.finalize_step({"dt": 1.0, "power": 50.0})

    def test_state_is_a_copy(self) -> None:
        """Mutating it must not reach into the component."""
        component = InversePointKinetics(parameters()).initialize(50.0)
        component.state[0] = 0.0
        assert component.power == 50.0

    def test_set_state_does_not_keep_the_callers_array(self) -> None:
        """A restart from an array the caller then reuses stays put."""
        values = np.array([50.0] + [1.0] * U235_THERMAL_6GROUP.groups)
        component = InversePointKinetics(parameters())
        assert component.set_state(values) is component
        values[0] = -1.0
        assert component.power == 50.0

    def test_power_is_the_committed_power(self) -> None:
        """As on PointKinetics; it moves only when a step is committed."""
        component = InversePointKinetics(parameters()).initialize(50.0)
        assert component.power == 50.0
        ctx = {"dt": 1.0, "power": 51.0}
        component.execute(ctx)
        assert component.power == 50.0
        component.finalize_step(ctx)
        assert component.power == 51.0
        assert repr(component) == (
            "InversePointKinetics(name='inverse_point_kinetics', groups=6, "
            "between_samples='linear_power', power=51)"
        )

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf])
    def test_a_non_positive_step_is_rejected(self, mode, dt) -> None:
        """A step must advance time, by a finite amount."""
        component = InversePointKinetics(
            parameters(), between_samples=mode
        ).initialize(1.0)
        with pytest.raises(ValueError, match="dt must be finite and > 0"):
            component.execute({"dt": dt, "power": 1.0})

    @pytest.mark.parametrize("mode", MODES)
    def test_set_state_length_is_checked(self, mode) -> None:
        """A restart must match the group count."""
        component = InversePointKinetics(parameters(), between_samples=mode)
        with pytest.raises(ValueError, match="needs 7"):
            component.set_state([1.0, 2.0])

    def test_length_is_checked_before_power(self) -> None:
        """A short state with a bad power is reported as short."""
        with pytest.raises(ValueError, match="needs 7"):
            InversePointKinetics(parameters()).set_state([0.0, 1.0])

    def test_an_unknown_mode_is_rejected(self) -> None:
        """Only the two named assumptions exist."""
        with pytest.raises(ValueError, match=r"^ipk: between_samples must"):
            InversePointKinetics(parameters(), name="ipk", between_samples="cubic")

    def test_constant_reactivity_without_scipy_says_how_to_install(
        self, monkeypatch
    ) -> None:
        """At construction, not partway through a run."""
        monkeypatch.setitem(sys.modules, "scipy.optimize", None)
        with pytest.raises(ImportError, match=r'pip install "reactor-dt-tools\[physics\]"'):
            InversePointKinetics(parameters(), between_samples="constant_reactivity")

    def test_importing_the_components_does_not_import_scipy(self) -> None:
        """Only constant_reactivity loads it, when built, so the components
        import stays light. A fresh interpreter, since this one has scipy."""
        code = (
            "import sys, dt_tools.components; "
            "assert not [m for m in sys.modules if m.split('.')[0] == 'scipy']"
        )
        completed = subprocess.run([sys.executable, "-c", code], check=False)
        assert completed.returncode == 0

    def test_the_default_mode_does_not_need_scipy(self, monkeypatch) -> None:
        """linear_power never imports it."""
        monkeypatch.setitem(sys.modules, "scipy.optimize", None)
        component = InversePointKinetics(parameters()).initialize(1.0)
        ctx = {"dt": 1.0, "power": 1.0}
        component.execute(ctx)
        assert ctx["rho_measured"] == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("cls", [PointKinetics, InversePointKinetics])
class TestSharedState:
    """The state layout both directions keep: power, then the precursors."""

    @pytest.mark.parametrize("size", [2, 8])
    def test_a_wrong_length_says_what_it_needs(self, cls, size) -> None:
        """The same message from either class, short or long."""
        with pytest.raises(ValueError) as caught:
            cls(parameters()).set_state([1.0] * size)
        assert str(caught.value) == (
            f"state has {size} entries but this model has 6 groups, so it "
            "needs 7 (power plus one per group)"
        )

    def test_the_name_is_a_string(self, cls) -> None:
        """Whatever it was given."""
        assert cls(parameters(), name=123).name == "123"

    def test_a_checkpoint_saves_only_the_state(self, cls) -> None:
        """One key, and a fresh component loads it back exactly."""
        values = [50.0] + [float(k) for k in range(1, 7)]
        saved = cls(parameters()).set_state(values).state_dict()
        assert set(saved) == {"state"}

        restored = cls(parameters())
        restored.load_state_dict(saved)
        assert restored.state.tolist() == values

    def test_a_fresh_component_holds_zeros_for_each_entry(self, cls) -> None:
        """Power and six precursors, all zero, before anything is set."""
        assert cls(parameters()).state.tolist() == [0.0] * 7

    def test_published_precursors_are_a_copy(self, cls) -> None:
        """Editing the published inventory leaves the committed one alone."""
        ctx = {"dt": 0.1, "power": 51.0, "rho_total": 0.1 * BETA}
        component = cls(parameters(), precursor_key="precursors")
        component.set_state([50.0] + [1.0e4] * 6)
        component.execute(ctx)
        component.finalize_step(ctx)
        committed = component.state[1:].tolist()
        ctx["precursors"][:] = -1.0
        assert component.state[1:].tolist() == committed


class TestHoldingAGap:
    """A bad sample held at the last good power, inside a twin (#52)."""

    @staticmethod
    def _twin():
        """Inverse kinetics in equilibrium at 50 W, with power held."""
        return (
            Twin()
            .add(InversePointKinetics(parameters()).initialize(50.0))
            .add_filter(HoldLastGood("power", above=0.0))
        )

    @pytest.mark.parametrize(
        "bad", [0.0, -1.0, float("nan"), float("inf"), None, ""],
        ids=["zero", "negative", "nan", "inf", "none", "empty"],
    )
    def test_one_bad_sample_does_not_end_the_run(self, bad) -> None:
        """At steady 50 W, the reactivity stays at zero across it."""
        samples = [50.0] * 3 + [bad] + [50.0] * 6
        twin = self._twin()
        steps = [twin.step({"dt": 1.0, "power": p}) for p in samples]
        assert [ctx["rho_measured"] for ctx in steps] == pytest.approx(
            [0.0] * len(samples), abs=1e-15
        )
        assert [ctx["power_held"] for ctx in steps] == [0, 0, 0, 1] + [0] * 6


#: Step sizes and measured powers for the reuse tests (#134): even steps with
#: one change in the middle, and a power that moves every sample, so a run
#: both reuses a step's work and has to redo it.
REUSE_STEPS = [1.0] * 6 + [0.5] * 4 + [1.0] * 6
REUSE_POWERS = [
    50.0, 50.4, 51.1, 50.9, 51.8, 52.6, 52.3, 52.9, 53.4,
    53.2, 54.1, 55.0, 54.7, 55.9, 56.4, 56.1, 57.3,
]


def fresh_step(mode, start, ctx, params=parameters):
    """The reactivity, published precursors and committed state of one step,
    from fresh parameters and fresh components started at *start*, which
    have nothing to reuse."""

    def fresh():
        return InversePointKinetics(
            params(), between_samples=mode, precursor_key="precursors"
        ).set_state(start)

    published = dict(ctx)
    fresh().execute(published)
    committed = fresh()
    committed.finalize_step(ctx)
    return published["rho_measured"], published["precursors"], committed.state


def count_phi2(monkeypatch):
    """Count the calls to ``_phi2`` from here on."""
    calls = []
    phi2 = kinetics._phi2  # pylint: disable=protected-access

    def counting(x):
        calls.append(x)
        return phi2(x)

    monkeypatch.setattr(kinetics, "_phi2", counting)
    return calls


class TestReuse:
    """Work that repeats from step to step is done once, and no result
    changes by a bit (#134)."""

    @pytest.mark.parametrize("mode", MODES)
    def test_constants_are_evaluated_once(self, mode, monkeypatch) -> None:
        """Five Constants, each called once over the whole history."""
        calls = []
        call = Constant.__call__

        def counting(parameter, ctx):
            calls.append(parameter)
            return call(parameter, ctx)

        monkeypatch.setattr(Constant, "__call__", counting)
        component = InversePointKinetics(parameters(), between_samples=mode)
        component.initialize(REUSE_POWERS[0])
        invert(component, np.cumsum([0.0] + REUSE_STEPS), REUSE_POWERS)
        assert len(calls) == 5

    @pytest.mark.parametrize("mode", MODES)
    def test_a_function_with_no_keys_is_called_every_step(self, mode) -> None:
        """A bare callable declares no keys but can still move, through a
        closure here, and the next step sees it."""
        beta = [BETA]
        component = InversePointKinetics(
            parameters(beta_eff=lambda ctx: beta[0]), between_samples=mode
        ).initialize(50.0)
        for power in (50.4, 51.1, 50.9):
            ctx = {"dt": 1.0, "power": power}
            component.execute(ctx)
            component.finalize_step(ctx)

        beta[0] = 0.0072
        start = component.state
        ctx = {"dt": 1.0, "power": 51.8}
        component.execute(ctx)
        moved = fresh_step(
            mode, start, ctx, lambda: parameters(beta_eff=0.0072)
        )
        assert ctx["rho_measured"] == moved[0]
        assert ctx["rho_measured"] != fresh_step(mode, start, ctx)[0]

    def test_phi2_is_computed_once_at_a_constant_step(
        self, monkeypatch
    ) -> None:
        """Evenly spaced data repeats x = -λ dt at every step."""
        calls = count_phi2(monkeypatch)
        component = InversePointKinetics(parameters()).initialize(50.0)
        times = np.arange(0.0, 7.0)
        invert(component, times, REUSE_POWERS[: times.size])
        assert len(calls) == 1

    def test_a_new_step_size_is_computed_again(self, monkeypatch) -> None:
        """And gives the same bits as a component that never saw the old
        one."""
        calls = count_phi2(monkeypatch)
        component = InversePointKinetics(
            parameters(), precursor_key="precursors"
        ).initialize(50.0)
        times = np.arange(0.0, 4.0)
        invert(component, times, REUSE_POWERS[: times.size])

        start = component.state
        ctx = {"dt": 0.5, "power": 51.3}
        component.execute(ctx)
        component.finalize_step(ctx)
        assert len(calls) == 2
        expected = fresh_step("linear_power", start, ctx)
        assert ctx["rho_measured"] == expected[0]
        assert np.array_equal(ctx["precursors"], expected[1])
        assert np.array_equal(component.state, expected[2])

    def test_new_decay_constants_are_computed_again(self, monkeypatch) -> None:
        """Decay constants that depend on the context can change at a
        constant step."""
        decay = Function(
            lambda ctx: U235_THERMAL_6GROUP.decay_constants * ctx["scale"],
            {"scale"},
        )

        def params():
            return parameters(decay_constants=decay)

        calls = count_phi2(monkeypatch)
        component = InversePointKinetics(
            params(), precursor_key="precursors"
        ).initialize(50.0, {"scale": 1.0})
        times = np.arange(0.0, 4.0)
        invert(
            component, times, REUSE_POWERS[: times.size],
            extra=lambda k: {"scale": 1.0},
        )

        start = component.state
        ctx = {"dt": 1.0, "power": 51.3, "scale": 1.01}
        component.execute(ctx)
        component.finalize_step(ctx)
        assert len(calls) == 2
        expected = fresh_step("linear_power", start, ctx, params)
        assert ctx["rho_measured"] == expected[0]
        assert np.array_equal(ctx["precursors"], expected[1])
        assert np.array_equal(component.state, expected[2])

    def test_decay_constants_in_a_new_shape_are_computed_again(
        self, monkeypatch
    ) -> None:
        """The same bytes in a new shape are new decay constants."""
        decay = Function(
            lambda ctx: U235_THERMAL_6GROUP.decay_constants.reshape(
                ctx["shape"]
            ),
            {"shape"},
        )
        calls = count_phi2(monkeypatch)
        component = InversePointKinetics(
            parameters(decay_constants=decay)
        ).initialize(50.0, {"shape": (6,)})
        component.execute({"dt": 1.0, "power": 50.4, "shape": (6,)})
        with pytest.raises(ValueError):
            component.execute({"dt": 1.0, "power": 50.4, "shape": (2, 3)})
        assert len(calls) == 2

    @pytest.mark.parametrize("mode", MODES)
    def test_every_step_matches_a_fresh_component(self, mode) -> None:
        """Bit for bit, the reactivity, published precursors and committed
        state of every step equal those of fresh parameters and fresh
        components started from the same state, which reuse nothing.

        Not values recorded from the code before #134: those differ in the
        last bits between numpy 2.2 and 2.4 on the same machine, so CI's
        numpy would fail them. Run on these inputs, the change gave the
        same bits as the code before it under numpy 2.2, 2.4 and 2.5.
        """
        component = InversePointKinetics(
            parameters(), between_samples=mode, precursor_key="precursors"
        ).initialize(REUSE_POWERS[0])
        for dt, power in zip(REUSE_STEPS, REUSE_POWERS[1:]):
            start = component.state
            ctx = {"dt": dt, "power": power}
            expected = fresh_step(mode, start, ctx)
            component.execute(ctx)
            component.finalize_step(ctx)
            assert ctx["rho_measured"] == expected[0]
            assert np.array_equal(ctx["precursors"], expected[1])
            assert np.array_equal(component.state, expected[2])

    @pytest.mark.parametrize("mode", MODES)
    def test_components_stepped_in_turn_do_not_share(self, mode) -> None:
        """Two components at different steps, stepped alternately, give
        what each gives alone."""
        steps = (1.0, 0.5)

        def make():
            return InversePointKinetics(
                parameters(), between_samples=mode
            ).initialize(REUSE_POWERS[0])

        def run(component, dt, k):
            """The step's reactivity, then the state it commits."""
            ctx = {"dt": dt, "power": REUSE_POWERS[k + 1]}
            component.execute(ctx)
            component.finalize_step(ctx)
            return [ctx["rho_measured"], *component.state]

        alone = []
        for dt in steps:
            component = make()
            alone.append([run(component, dt, k) for k in range(8)])
        pair = (make(), make())
        in_turn = ([], [])
        for k in range(8):
            for component, dt, results in zip(pair, steps, in_turn):
                results.append(run(component, dt, k))
        assert np.array_equal(in_turn, alone)


class TestFixedSettings:
    """The stepping method and the state's size are chosen once (#147)."""

    def test_a_new_stepping_method_is_refused(self) -> None:
        """It keeps stepping, and reporting, the method it was built with."""
        times = np.arange(0.0, 5.0)
        power = 50.0 * np.exp(0.01 * times)
        component = InversePointKinetics(parameters()).initialize(power[0])
        refused(component, "between_samples", "constant_reactivity")
        assert component.between_samples == "linear_power"
        assert "between_samples='linear_power'" in repr(component)
        fresh = InversePointKinetics(parameters()).initialize(power[0])
        np.testing.assert_array_equal(
            invert(component, times, power), invert(fresh, times, power)
        )

    def test_following_the_stepping_advice_switches_method(self) -> None:
        """Building with the advised argument gives the new method (rule 2)."""
        argument = refused(
            InversePointKinetics(parameters()),
            "between_samples",
            "constant_reactivity",
        )
        component = InversePointKinetics(
            parameters(), **{argument: "constant_reactivity"}
        )
        assert component.between_samples == "constant_reactivity"
        assert "between_samples='constant_reactivity'" in repr(component)

    def test_a_new_parameter_set_is_refused(self) -> None:
        """A one-group set would meet a six-group state."""
        component = InversePointKinetics(parameters()).initialize(50.0)
        refused(component, "parameters", parameters(U235_THERMAL_6GROUP.collapse()))
        assert component.parameters.groups == 6
        assert component.state.shape == (7,)

    def test_following_the_parameters_advice_sizes_the_state(self) -> None:
        """Building with the advised argument gives the new set (rule 2)."""
        one_group = parameters(U235_THERMAL_6GROUP.collapse())
        argument = refused(
            InversePointKinetics(parameters()), "parameters", one_group
        )
        component = InversePointKinetics(**{argument: one_group})
        assert component.parameters is one_group
        assert component.initialize(50.0).state.shape == (2,)

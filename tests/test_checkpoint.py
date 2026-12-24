"""Tests for checkpointing a twin to HDF5 and restarting from the file.

The test that matters is the first: a coupled model stepped, saved, rebuilt
from the file alone and stepped on must give exactly what the original
gives.  The rest pin down the pieces that test relies on.
"""

import dataclasses
import enum
import functools
import math
import re
import warnings
from collections import namedtuple
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest

import dt_tools
from dt_tools import (
    Component,
    Derived,
    Estimator,
    Filter,
    HoldLastGood,
    Mapped,
    ScalarKalman,
    Twin,
)
from dt_tools.components import (
    U235_FAST_6GROUP,
    U235_THERMAL_6GROUP,
    BatemanComponent,
    ChainBatemanComponent,
    ControlRod,
    ControlSearch,
    DecayChain,
    DelayedNeutronData,
    FuelPin,
    FuelTemperature,
    Function,
    InversePointKinetics,
    KineticsParameters,
    Material,
    MultigroupBalance,
    MultigroupCrossSections,
    MultigroupKinetics,
    Nuclide,
    PointKinetics,
    ReactivityFeedback,
    ReactivitySum,
    RodBank,
    SurfaceHTC,
    Transition,
    in_dollars,
    parameters,
    xenon_samarium_chain,
    xs,
)
from dt_tools.components.ml import PredictionComponent, PredictionParameter
from dt_tools.components.multigroup.xs_set import XsSetComponent
from dt_tools.core.checkpoint import Checkpointable
from dt_tools.io import MemoryReporter, Source, run
from fixtures.triga import triga_pin, triga_surface_htc
from tests.components import SampledPower

h5py = pytest.importorskip("h5py", reason="the hdf5 extra is not installed")

# pylint: disable=wrong-import-position,import-error,ungrouped-imports
from dt_tools.io.checkpoint import (  # noqa: E402
    CheckpointError,
    CheckpointReporter,
    checkpoint_metadata,
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)

DT = 0.5
P0 = 1.0e5


class Poisons(ChainBatemanComponent):
    """Xenon and samarium, driven by the flux."""

    name = "poisons"


def flux_from_power(ctx):
    """Core-average flux, n/cm^2/s."""
    return ctx["power"] * 1.0e7


def reactor() -> Twin:
    """Kinetics and fuel temperature in a feedback loop, with everything a
    checkpoint has to carry beside it: a lagged chain on its own rate, a
    filter in the loop, an estimator outside it, and a pin ensemble."""
    kinetics = PointKinetics(
        KineticsParameters(
            U235_THERMAL_6GROUP, beta_eff=0.007, generation_time=4.6e-5
        )
    )
    kinetics.initialise(P0)
    fuel = FuelTemperature(triga_pin(cells=4))
    fuel.initialise(P0)
    twin = Twin()
    twin.add(kinetics)
    twin.add(fuel)
    twin.add(ReactivityFeedback(
        value_key="fuel_temp", coefficient=-1.05e-4,
        reference=float(fuel.profile.mean()),
    ))
    twin.add(ReactivitySum(["rho_feedback", "rho_external"]))
    twin.add(Derived("flux", flux_from_power, requires={"power"}))
    twin.add(Poisons(xenon_samarium_chain(0.13)), every=3)
    twin.add(Estimator(
        "power_estimate", ScalarKalman("power"), estimate_key="power_est"
    ))
    twin.add(Mapped(
        lambda index: FuelTemperature(triga_pin(cells=3, pin_count=1)), 3,
        scatter={"power": "pin_power"}, prefix="pin_",
    ))
    twin.add(Derived("pin_power", pin_powers, requires={"power"}))
    twin.add_filter(ScalarKalman("fuel_temp", measurement_variance=0.1))
    twin.set_initial("fuel_temp", float(fuel.profile.mean()))
    twin.set_initial("power", P0)
    return twin


class Passthrough(Filter):
    """A user-written filter: the value back, unchanged."""

    def estimate(self, value, ctx):
        return value


class Smoother(Filter):
    """A user-written filter that lists only its own state, as README shows."""

    state_attrs = ("_ema",)

    def __init__(self, key):
        super().__init__(key)
        self._ema = None

    def estimate(self, value, ctx):
        return value if self._ema is None else 0.5 * (self._ema + value)

    def commit(self, value):
        self._ema = self.estimate(value, {})


def pin_powers(ctx):
    """Three pins at slightly different powers."""
    return tuple(ctx["power"] / 114.0 * f for f in (0.9, 1.0, 1.1))


def inputs(step: int) -> dict:
    """A reactivity insertion that changes partway through."""
    return {"dt": DT, "rho_external": 2e-4 if step < 6 else -1e-4}


def march(twin: Twin, start: int, stop: int) -> list[dict]:
    """Step *twin* and keep every context."""
    return [dict(twin.step(inputs(step)).data) for step in range(start, stop)]


def assert_same(left: list[dict], right: list[dict]) -> None:
    """Exactly equal contexts, step by step."""
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert set(a) == set(b)
        for key in a:
            np.testing.assert_array_equal(
                np.asarray(a[key]), np.asarray(b[key]), err_msg=key
            )


def rebuild(_make_twin, path) -> Twin:
    """The twin rebuilt from *path* alone, with none built by hand."""
    return load_checkpoint(path)


def restore(make_twin, path) -> Twin:
    """The state in *path*, restored into a twin from *make_twin*."""
    return restore_checkpoint(make_twin(), path)


class TestRestart:
    def test_a_rebuilt_twin_steps_on_exactly_as_the_original(self, tmp_path):
        """Bit for bit, from the file alone."""
        reference = reactor()
        expected = march(reference, 0, 10)

        original = reactor()
        march(original, 0, 4)
        save_checkpoint(original, tmp_path / "restart.h5")
        del original

        restarted = load_checkpoint(tmp_path / "restart.h5")
        assert_same(march(restarted, 4, 10), expected[4:])

    def test_restore_into_a_twin_built_by_hand(self, tmp_path):
        """The path for a twin that cannot be rebuilt: the state alone."""
        reference = reactor()
        expected = march(reference, 0, 8)

        original = reactor()
        march(original, 0, 5)
        save_checkpoint(original, tmp_path / "state.h5", rebuild=False)

        fresh = restore_checkpoint(reactor(), tmp_path / "state.h5")
        assert_same(march(fresh, 5, 8), expected[5:])

    @pytest.mark.parametrize("reload", [rebuild, restore])
    def test_a_hold_restarts_partway_through_a_gap(self, tmp_path, reload):
        """The next bad sample is held as if the run had not stopped."""
        def make_twin():
            """A twin that does nothing but hold power."""
            return Twin().add_filter(HoldLastGood("power", above=0.0))

        def held(twin, samples):
            """The power and its held count at each step."""
            return [
                (ctx["power"], ctx["power_held"])
                for ctx in (twin.step({"power": p}) for p in samples)
            ]

        samples = [50.0, 51.0, None, "", float("nan"), 0.0, 52.0]
        expected = held(make_twin(), samples)

        original = make_twin()
        held(original, samples[:4])
        save_checkpoint(original, tmp_path / "gap.h5")
        restarted = reload(make_twin, tmp_path / "gap.h5")
        assert held(restarted, samples[4:]) == expected[4:]
        assert expected[4:] == [(51.0, 3), (51.0, 4), (52.0, 0)]

    @pytest.mark.parametrize("reload", [rebuild, restore])
    def test_held_filter_diagnostics_restart(self, tmp_path, reload):
        """A skipped step after a restart repeats what the run step showed."""
        def make_twin():
            """A held and a smoothed power, from a model on every other step."""
            return (
                Twin()
                .add(SampledPower([50.0, None]), every=2)
                .add_filter(HoldLastGood("power"))
                .add_filter(ScalarKalman("power", measurement_variance=4.0))
            )

        keys = ("power", "power_held", "power_variance", "power_innovation")

        def diagnostics(twin, steps):
            """The held and filtered keys at each step."""
            return [
                {key: ctx[key] for key in keys}
                for ctx in (twin.step() for _ in range(steps))
            ]

        expected = diagnostics(make_twin(), 4)

        # Saved after the second run, so the next step is a skipped one.
        original = make_twin()
        diagnostics(original, 3)
        save_checkpoint(original, tmp_path / "skip.h5")
        restarted = reload(make_twin, tmp_path / "skip.h5")
        assert diagnostics(restarted, 1) == expected[3:]
        assert expected[3] == expected[2]

    @pytest.mark.parametrize("reload", [rebuild, restore])
    def test_a_hold_of_an_int_too_large_for_a_float_saves(
        self, tmp_path, reload
    ):
        """Huge ints held, or passed, still leave a state a file can hold."""
        def make_twin():
            """A twin that does nothing but hold power."""
            return Twin().add_filter(HoldLastGood("power", above=0.0))

        def held(twin, samples):
            """The power and its held count at each step."""
            return [
                (ctx["power"], ctx["power_held"])
                for ctx in (twin.step({"power": p}) for p in samples)
            ]

        samples = [10**20, -10**400, 10**400, None, 52.0]
        expected = held(make_twin(), samples)

        original = make_twin()
        held(original, samples[:3])
        save_checkpoint(original, tmp_path / "huge.h5")
        restarted = reload(make_twin, tmp_path / "huge.h5")
        assert held(restarted, samples[3:]) == expected[3:]
        assert expected[3:] == [(1e20, 3), (52.0, 0)]

    @pytest.mark.parametrize("reload", [rebuild, restore])
    @pytest.mark.parametrize("make_filter", [ScalarKalman, Passthrough])
    def test_a_filter_whose_last_input_is_beyond_64_bits_saves(
        self, tmp_path, reload, make_filter
    ):
        """Any filter, not only a hold: the last input is saved as a float."""
        def make_twin():
            """A twin that does nothing but filter x."""
            return Twin().add_filter(make_filter("x"))

        def filtered(twin, samples):
            """The context at each step."""
            return [dict(twin.step({"x": x}).data) for x in samples]

        samples = [3 * 10**19, 10**20, 2 * 10**20, 5, 7.5]
        expected = filtered(make_twin(), samples)

        original = make_twin()
        filtered(original, samples[:2])
        save_checkpoint(original, tmp_path / "huge.h5")
        restarted = reload(make_twin, tmp_path / "huge.h5")
        assert_same(filtered(restarted, samples[2:]), expected[2:])

    @pytest.mark.parametrize("reload", [rebuild, restore])
    def test_a_filter_whose_state_leaves_out_its_last_input_saves(
        self, tmp_path, reload
    ):
        """A subclass may replace the base state_attrs, not extend them."""
        def make_twin():
            """A twin that does nothing but smooth x."""
            return Twin().add_filter(Smoother("x"))

        def filtered(twin, samples):
            """The context at each step."""
            return [dict(twin.step({"x": x}).data) for x in samples]

        samples = [1.0, 3.0, 5.0, 6.0]
        expected = filtered(make_twin(), samples)

        original = make_twin()
        filtered(original, samples[:2])
        save_checkpoint(original, tmp_path / "smoother.h5")
        restarted = reload(make_twin, tmp_path / "smoother.h5")
        assert_same(filtered(restarted, samples[2:]), expected[2:])
        # A fresh Smoother would give 5.0 first, so a lost _ema shows.
        assert [ctx["x"] for ctx in expected[2:]] == [3.5, 4.75]

    def test_a_state_only_file_says_how_to_load_it(self, tmp_path):
        """Pointing at restore_checkpoint rather than failing on a missing group."""
        save_checkpoint(reactor(), tmp_path / "state.h5", rebuild=False)
        with pytest.raises(CheckpointError, match="restore_checkpoint"):
            load_checkpoint(tmp_path / "state.h5")

    def test_restoring_into_a_different_twin_is_refused(self, tmp_path):
        """Before anything is loaded."""
        save_checkpoint(reactor(), tmp_path / "restart.h5")
        other = Twin().add(Derived("flux", flux_from_power, requires={"power"}))
        with pytest.raises(KeyError, match="missing"):
            restore_checkpoint(other, tmp_path / "restart.h5")


def gauge(ctx):
    """What the search drives to its target."""
    return 2.0 * ctx["knob"] + ctx["load"]


class TestSharing:
    def test_a_component_shared_with_a_search_model_comes_back_shared(
        self, tmp_path
    ):
        """Identity survives, so the search still drives the outer twin's."""
        shared = Derived("gauge", gauge, requires={"knob", "load"})
        twin = Twin().add(ControlSearch(
            "search", knob_key="knob", gauge_key="gauge", target=1.0,
            bounds=(-10.0, 10.0), model=Twin().add(shared),
        )).add(shared)
        knobs = [twin.step({"load": load})["knob"] for load in (0.0, 1.0)]
        save_checkpoint(twin, tmp_path / "restart.h5")

        loaded = load_checkpoint(tmp_path / "restart.h5")
        search, derived = loaded.components
        assert search.model.components[0] is derived
        assert loaded.step({"load": 3.0})["knob"] == pytest.approx(
            twin.step({"load": 3.0})["knob"]
        )
        assert knobs[1] == pytest.approx(0.5)


def cooling_generation_time(ctx):
    """A generation time that falls as the fuel heats, s."""
    return 4.6e-5 * (1.0 - 2.0e-5 * (ctx["fuel_temp"] - 293.15))


def delayed_fraction(_ctx):
    """A constant beta_eff, as a module-level function."""
    return 0.007


def source_strength(_ctx):
    """A constant neutron source, as a module-level function."""
    return 1.0e3


class ScaledParameters(KineticsParameters):
    """A user's subclass, whose constructor takes arguments of its own."""

    def __init__(self, data, beta, generation_time, *, scale):
        super().__init__(
            data, beta_eff=beta * scale, generation_time=generation_time
        )
        self.scale = scale


def kinetics_twin(**kwargs) -> Twin:
    """A twin of point kinetics alone, its parameters built from *kwargs*."""
    kwargs.setdefault("beta_eff", 0.007)
    kwargs.setdefault("generation_time", 4.6e-5)
    return twin_of(KineticsParameters(U235_THERMAL_6GROUP, **kwargs))


def twin_of(params: KineticsParameters) -> Twin:
    """A twin of point kinetics alone, on *params*, started critical."""
    kinetics = PointKinetics(params)
    kinetics.initialise(P0, {"fuel_temp": 600.0})
    return Twin().add(kinetics)


def reloaded_parameters(twin: Twin, path) -> KineticsParameters:
    """The kinetics parameters of *twin*, saved to *path* and rebuilt."""
    save_checkpoint(twin, path)
    return load_checkpoint(path).components[0].parameters


class TestReassignedKineticsParameters:
    """A checkpoint keeps the parameters as they are now (#141)."""

    @pytest.mark.parametrize("field, value, expected", [
        ("beta_eff", 0.0072, 0.0072),
        ("generation_time", 5.0e-5, 5.0e-5),
        ("source", 1.0e3, 1.0e3),
        ("fractions", [1.0] * 6, np.full(6, 1.0 / 6.0)),
        ("decay_constants", [1.0] * 6, np.ones(6)),
    ])
    def test_a_reassigned_parameter_is_kept(
        self, tmp_path, field, value, expected
    ):
        """Not the value the constructor was first given."""
        twin = kinetics_twin()
        setattr(twin.components[0].parameters, field, value)
        params = reloaded_parameters(twin, tmp_path / "c.h5")
        np.testing.assert_array_equal(
            getattr(params.evaluate({}), field), expected
        )

    @pytest.mark.parametrize("field", ["fractions", "decay_constants"])
    def test_none_keeps_the_datas_values(self, tmp_path, field):
        """None set after an override comes back as the data's values."""
        twin = kinetics_twin(**{field: [1.0] * 6})
        setattr(twin.components[0].parameters, field, None)
        params = reloaded_parameters(twin, tmp_path / "c.h5")
        np.testing.assert_array_equal(
            getattr(params.evaluate({}), field),
            getattr(kinetics_twin().components[0].parameters.evaluate({}), field),
        )

    def test_reassigned_data_is_kept(self, tmp_path):
        """The data too, which sets the group count."""
        twin = kinetics_twin()
        twin.components[0].parameters.data = U235_FAST_6GROUP
        params = reloaded_parameters(twin, tmp_path / "c.h5")
        assert params.data.name == U235_FAST_6GROUP.name
        np.testing.assert_array_equal(
            params.data.decay_constants, U235_FAST_6GROUP.decay_constants
        )
        live = twin.components[0].parameters.evaluate({})
        for field in ("fractions", "decay_constants"):
            np.testing.assert_array_equal(
                getattr(params.evaluate({}), field), getattr(live, field),
                err_msg=field,
            )

    @pytest.mark.parametrize("field", ["fractions", "decay_constants"])
    def test_a_parameter_left_to_the_data_keeps_its_values(
        self, tmp_path, field
    ):
        """Even when the data's own arrays were reassigned first, which a
        checkpoint of the data does not keep."""
        data = DelayedNeutronData(
            fractions=U235_THERMAL_6GROUP.fractions,
            decay_constants=U235_THERMAL_6GROUP.decay_constants,
        )
        setattr(data, field, np.full(6, 0.5))
        params = KineticsParameters(data, beta_eff=0.007, generation_time=4.6e-5)
        back = reloaded_parameters(twin_of(params), tmp_path / "c.h5")
        np.testing.assert_array_equal(
            getattr(back.evaluate({}), field), getattr(params.evaluate({}), field)
        )

    def test_parameters_never_reassigned_restore_as_built(self, tmp_path):
        """Each one evaluates as it did, and still reads what it read."""
        twin = kinetics_twin(
            beta_eff=delayed_fraction,
            generation_time=Function(cooling_generation_time, depends_on={"fuel_temp"}),
        )
        params = reloaded_parameters(twin, tmp_path / "c.h5")
        ctx = {"fuel_temp": 600.0}
        evaluated = params.evaluate(ctx)
        built = twin.components[0].parameters.evaluate(ctx)
        assert params.depends_on == {"fuel_temp"}
        for field in ("beta_eff", "generation_time", "source", "fractions",
                      "decay_constants"):
            np.testing.assert_array_equal(
                getattr(evaluated, field), getattr(built, field), err_msg=field
            )

    def test_a_reassigned_function_is_stored_by_name(self, tmp_path):
        """A module-level function, given bare, comes back as itself."""
        twin = kinetics_twin()
        twin.components[0].parameters.source = source_strength
        params = reloaded_parameters(twin, tmp_path / "c.h5")
        assert params.source.func is source_strength

    def test_a_subclass_is_rebuilt_from_its_own_arguments(self, tmp_path):
        """As before #141: what its constructor's arguments mean is its
        own, so a reassignment is its to keep."""
        params = ScaledParameters(U235_THERMAL_6GROUP, 0.0035, 4.6e-5, scale=2.0)
        params.beta_eff = 0.0072
        back = reloaded_parameters(twin_of(params), tmp_path / "c.h5")
        assert (back.scale, back.evaluate({}).beta_eff) == (2.0, 0.007)

    def test_data_given_by_keyword_is_kept(self, tmp_path):
        """And given once, however it was first given."""
        params = KineticsParameters(
            data=U235_THERMAL_6GROUP, beta_eff=0.007, generation_time=4.6e-5
        )
        params.data = U235_FAST_6GROUP
        back = reloaded_parameters(twin_of(params), tmp_path / "c.h5")
        assert back.data.name == U235_FAST_6GROUP.name

    def test_a_reassigned_lambda_is_refused(self, tmp_path):
        """As it is when given to the constructor, naming the parameter."""
        twin = kinetics_twin()
        twin.components[0].parameters.source = lambda ctx: 1.0e3
        with pytest.raises(CheckpointError, match=r"kwargs/source/.*lambda"):
            save_checkpoint(twin, tmp_path / "c.h5")


def round_trip(value, tmp_path):
    """*value*, saved in a twin's initial data and rebuilt from the file."""
    save_checkpoint(Twin(initial_data={"value": value}), tmp_path / "c.h5")
    return load_checkpoint(tmp_path / "c.h5").initial_data["value"]


def assign(attribute, value):
    """An edit that reassigns *attribute*."""
    return lambda obj: setattr(obj, attribute, value)


def edit_in_place(attribute, index, value):
    """An edit that sets one entry of the array *attribute* holds."""
    return lambda obj: getattr(obj, attribute).__setitem__(index, value)


def interpolated_table():
    """An interpolated parameter to edit."""
    return parameters.Interpolated("z", [0.0, 1.0], [0.0, 1.0])


def polynomial_fit():
    """A polynomial parameter to edit."""
    return parameters.Polynomial("z", [0.0, 1.0])


#: Each declared attribute reassigned, and each array attribute edited in
#: place, with the class that is built and edited.
EDITS = [
    pytest.param(
        lambda: parameters.Constant(0.007),
        "value",
        assign("value", 0.0072),
        id="parameters.Constant.value-reassigned",
    ),
    pytest.param(
        lambda: parameters.Constant([1.0, 2.0]),
        "value",
        edit_in_place("value", 0, 9.0),
        id="parameters.Constant.value-list-in-place",
    ),
    pytest.param(
        lambda: parameters.Constant(np.array([1, 2])),
        "value",
        edit_in_place("value", 0, 9.0),
        id="parameters.Constant.value-int-array-in-place",
    ),
    pytest.param(
        lambda: parameters.Constant(np.array([1.0, 2.0])),
        "value",
        edit_in_place("value", 0, 9.0),
        id="parameters.Constant.value-float-array-in-place",
    ),
    pytest.param(
        interpolated_table,
        "key",
        assign("key", "w"),
        id="parameters.Interpolated.key-reassigned",
    ),
    pytest.param(
        interpolated_table,
        "points",
        assign("points", np.array([0.0, 2.0])),
        id="parameters.Interpolated.points-reassigned",
    ),
    pytest.param(
        interpolated_table,
        "points",
        edit_in_place("points", 1, 2.0),
        id="parameters.Interpolated.points-in-place",
    ),
    pytest.param(
        interpolated_table,
        "values",
        assign("values", np.array([0.0, 5.0])),
        id="parameters.Interpolated.values-reassigned",
    ),
    pytest.param(
        interpolated_table,
        "values",
        edit_in_place("values", 1, 5.0),
        id="parameters.Interpolated.values-in-place",
    ),
    pytest.param(
        interpolated_table,
        "strict",
        assign("strict", True),
        id="parameters.Interpolated.strict-reassigned",
    ),
    pytest.param(
        polynomial_fit,
        "key",
        assign("key", "w"),
        id="parameters.Polynomial.key-reassigned",
    ),
    pytest.param(
        polynomial_fit,
        "coefficients",
        assign("coefficients", np.array([1.0, 2.0])),
        id="parameters.Polynomial.coefficients-reassigned",
    ),
    pytest.param(
        polynomial_fit,
        "coefficients",
        edit_in_place("coefficients", 1, 2.0),
        id="parameters.Polynomial.coefficients-in-place",
    ),
    pytest.param(
        polynomial_fit,
        "span",
        assign("span", (0.0, 10.0)),
        id="parameters.Polynomial.span-reassigned",
    ),
    pytest.param(
        lambda: parameters.FromKey("z"),
        "key",
        assign("key", "w"),
        id="parameters.FromKey.key-reassigned",
    ),
    pytest.param(
        lambda: parameters.FromKey("z"),
        "scale",
        assign("scale", 3.0),
        id="parameters.FromKey.scale-reassigned",
    ),
    pytest.param(
        lambda: parameters.Function(delayed_fraction),
        "func",
        assign("func", source_strength),
        id="parameters.Function.func-reassigned",
    ),
    pytest.param(
        lambda: xs.Constant(0.5),
        "value",
        assign("value", 0.7),
        id="xs.Constant.value-reassigned",
    ),
]


class Gain(Checkpointable):
    """A user's class that names part of its configuration."""

    configuration_attrs = ("gain", "offset")

    def __init__(self, key, gain, *, offset=0.0, label=""):
        self.key = key
        self.gain = float(gain)
        self.offset = offset
        self.label = label


class Doubled(Gain):
    """A subclass whose constructor gives the parent's name a meaning of
    its own."""

    def __init__(self, key, gain):
        super().__init__(key, 2 * gain)


class Labeled(Gain):
    """A subclass that keeps its parent's constructor."""


class HalvedConstant(parameters.Constant):
    """A user's Constant whose constructor gives value a meaning of its
    own."""

    def __init__(self, value):
        super().__init__(value / 2.0)


class Offset(Gain):
    """A subclass with its own constructor and its own configuration."""

    configuration_attrs = ("offset",)

    def __init__(self, key, offset):
        super().__init__(key, 1.0, offset=offset)


class TestConfiguration:
    """A checkpoint writes the configuration as it is now (#143)."""

    def test_a_reassigned_attribute_is_written(self):
        """In the constructor call, where its argument was."""
        gain = Gain("x", 2)
        gain.gain = 3.0
        assert gain.checkpoint_args() == (("x", 3.0), {"offset": 0.0})

    def test_a_subclass_with_its_own_constructor_keeps_its_arguments(self):
        """The parent's names may mean nothing to it, as in #141."""
        doubled = Doubled("x", 1.5)
        doubled.gain = 9.0
        assert doubled.checkpoint_args() == (("x", 1.5), {})
        assert type(doubled)(*doubled.checkpoint_args()[0]).gain == 3.0

    def test_a_constant_with_its_own_constructor_is_rebuilt_from_it(
        self, tmp_path
    ):
        """Through the file, from its own argument, not its edited value."""
        halved = HalvedConstant(4.0)
        halved.value = 7.0
        back = round_trip(halved, tmp_path)
        assert (type(back), back.value) == (HalvedConstant, 2.0)

    def test_a_subclass_with_its_parents_constructor_keeps_an_edit(self):
        """The parent's names mean the same in it."""
        labeled = Labeled("x", 2)
        labeled.gain = 3.0
        assert labeled.checkpoint_args() == (("x", 3.0), {"offset": 0.0})

    def test_a_subclass_may_declare_its_own_configuration(self):
        """Which is written in place of its parent's."""
        offset = Offset("x", 1.0)
        offset.gain, offset.offset = 5.0, 2.0
        assert offset.checkpoint_args() == (("x", 2.0), {})

    @pytest.mark.parametrize("init, name", [
        (lambda self, gain: None, "derived"),
        (lambda self, **options: None, "gain"),
        (lambda self, **options: None, "options"),
        (lambda self, *gains: None, "gains"),
    ], ids=["not-a-parameter", "a-keyword", "all-keywords", "positionals"])
    def test_a_name_the_constructor_cannot_take_is_refused(self, init, name):
        """When the class is written, not when a checkpoint drops the edit:
        an edit to it could not be put back into the call."""
        with pytest.raises(
            TypeError, match=rf"Misnamed.*'{name}'.*not a single parameter"
        ):
            type("Misnamed", (Checkpointable,), {
                "configuration_attrs": (name,), "__init__": init,
            })

    def test_a_positional_only_parameter_keeps_an_edit(self):
        """Binding puts it back by position, so it is not refused."""
        class Positional(Checkpointable):
            configuration_attrs = ("gain",)

            def __init__(self, gain, /):
                self.gain = gain

        positional = Positional(1.0)
        positional.gain = 5.0
        assert positional.checkpoint_args() == ((5.0,), {})

    def test_following_the_advice_for_a_misnamed_entry_works(self):
        """Naming only the constructor's own parameters."""
        class Named(Checkpointable):
            configuration_attrs = ("gain",)

            def __init__(self, gain):
                self.gain = gain
                self.derived = 2 * gain

        named = Named(1.0)
        named.gain = 5.0
        assert named.checkpoint_args() == ((5.0,), {})

    def test_an_empty_declaration_writes_the_call_as_given(self):
        """Keywords stay keywords: nothing is read back from the object."""
        class Unconfigured(Gain):
            configuration_attrs = ()

        unconfigured = Unconfigured(key="x", gain=2)
        unconfigured.gain = 3.0
        assert unconfigured.checkpoint_args() == ((), {"key": "x", "gain": 2})

    def test_an_undeclared_argument_is_written_as_given(self):
        """Only the configuration named is read back from the object."""
        gain = Gain("x", 2, label="first")
        gain.label = "second"
        assert gain.checkpoint_args()[1]["label"] == "first"

    @pytest.mark.parametrize("make, attribute, edit", EDITS)
    def test_an_edit_is_restored(self, tmp_path, make, attribute, edit):
        """Through the file, as the live object holds it, and as its own
        class."""
        live = make()
        edit(live)
        back = round_trip(live, tmp_path)
        assert type(back) is type(live)
        np.testing.assert_array_equal(
            getattr(back, attribute), getattr(live, attribute)
        )

    def test_an_edited_kinetics_parameter_is_restored(self, tmp_path):
        """The case #143 was filed for: an edit to the Constant itself."""
        twin = kinetics_twin()
        params = twin.components[0].parameters
        params.beta_eff.value = 0.0072
        params.decay_constants.value = list(U235_THERMAL_6GROUP.decay_constants)
        params.decay_constants.value[0] = 1.0
        back = reloaded_parameters(twin, tmp_path / "c.h5").evaluate({})
        assert back.beta_eff == 0.0072
        assert back.decay_constants[0] == 1.0

    def test_the_keys_a_function_reads_are_written_as_kept(self, tmp_path):
        """Not as the iterator it was given, which is spent by then."""
        function = parameters.Function(
            cooling_generation_time, depends_on=(k for k in ["fuel_temp"])
        )
        assert round_trip(function, tmp_path).depends_on == {"fuel_temp"}

    def test_a_reassigned_lambda_is_refused(self, tmp_path):
        """As it is when given to the constructor, naming where it is."""
        function = parameters.Function(delayed_fraction)
        function.func = lambda ctx: 0.0072
        with pytest.raises(CheckpointError, match=r"func.*lambda"):
            round_trip(function, tmp_path)

    def test_an_edit_the_constructor_refuses_is_refused_on_loading(
        self, tmp_path
    ):
        """Saved as it is, and refused by the constructor, naming the class."""
        table = parameters.Interpolated("z", [0.0, 1.0], [0.0, 1.0])
        table.points = np.array([1.0, 0.0])
        with pytest.raises(ValueError, match="strictly increasing") as caught:
            round_trip(table, tmp_path)
        assert "Interpolated" in "".join(caught.value.__notes__)

    def test_restoring_keeps_the_twins_own_configuration(self, tmp_path):
        """Configuration travels in the constructor call, not the state."""
        twin = kinetics_twin()
        twin.components[0].parameters.beta_eff.value = 0.0072
        save_checkpoint(twin, tmp_path / "c.h5")
        restored = restore_checkpoint(kinetics_twin(), tmp_path / "c.h5")
        assert restored.components[0].parameters.evaluate({}).beta_eff == 0.007

    def test_a_file_written_before_configuration_still_loads(
        self, tmp_path, monkeypatch
    ):
        """Written with an empty declaration, which writes the constructor's
        arguments exactly as given, as master's writer did."""
        live = parameters.Polynomial("z", [0.0, 1.0], span=(0.0, 2.0))
        with monkeypatch.context() as patched:
            patched.setattr(parameters.Polynomial, "configuration_attrs", ())
            save_checkpoint(Twin(initial_data={"value": live}), tmp_path / "c.h5")
        back = load_checkpoint(tmp_path / "c.h5").initial_data["value"]
        assert (back.key, back.span) == ("z", (0.0, 2.0))
        np.testing.assert_array_equal(back.coefficients, [0.0, 1.0])


class TestWhatCannotBeStored:
    def test_a_lambda_is_named_where_it_is(self, tmp_path):
        """The message carries the path to the offending value."""
        twin = Twin().add(Derived("y", lambda ctx: 2 * ctx["x"], requires={"x"}))
        with pytest.raises(CheckpointError, match=r"components/0.*lambda"):
            save_checkpoint(twin, tmp_path / "restart.h5")

    def test_a_failed_write_leaves_the_last_checkpoint(self, tmp_path):
        """And no partial file beside it."""
        path = tmp_path / "restart.h5"
        save_checkpoint(Twin(initial_data={"x": 1.0}), path)
        with pytest.raises(CheckpointError):
            save_checkpoint(Twin(initial_data={"x": lambda: 0}), path)
        assert load_checkpoint(path).initial_data == {"x": 1.0}
        assert list(tmp_path.iterdir()) == [path]

    def test_a_component_that_advances_but_saves_nothing_warns(self):
        """A restart would silently begin it as constructed."""
        with pytest.warns(UserWarning, match="declares no state_attrs"):
            Twin().add(Forgetful()).state_dict()

    def test_a_stateless_component_does_not_warn(self):
        """No finalize_step, nothing to save."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Twin().add(Derived("y", flux_from_power, requires={"power"})).state_dict()

    def test_only_checkpointable_classes_are_built(self, tmp_path):
        """A file naming any other class is refused, not called."""
        path = tmp_path / "restart.h5"
        save_checkpoint(Twin(initial_data={"p": Point(1, 2)}), path)
        with h5py.File(path, "a") as handle:
            handle["twin/kwargs/initial_data/p"].attrs["class"] = "subprocess:Popen"
        with pytest.raises(CheckpointError, match="will not build"):
            load_checkpoint(path)


    @pytest.mark.parametrize("value, match", [
        (object(), "cannot store 'object'"),
        (np.array([None]), "dtype object"),
        (2**70, "64 bits"),
    ])
    def test_an_unstorable_value_is_refused(self, tmp_path, value, match):
        """Named, rather than pickled or flattened."""
        with pytest.raises(CheckpointError, match=match):
            save_checkpoint(Twin(initial_data={"v": value}), tmp_path / "c.h5")

    def test_an_object_inside_its_own_arguments_is_refused(self, tmp_path):
        """It could not be constructed before itself."""
        box = Box([])
        box.items.append(box)
        with pytest.raises(CheckpointError, match="its own constructor"):
            save_checkpoint(Twin(initial_data={"b": box}), tmp_path / "c.h5")

    def test_a_function_stored_under_another_name_is_refused(self, tmp_path):
        """Its name would import something else, or nothing."""
        with pytest.raises(CheckpointError, match="does not import back"):
            save_checkpoint(Twin(initial_data={"f": renamed}), tmp_path / "c.h5")

    def test_a_different_filter_count_is_refused(self, tmp_path):
        """Filters are matched by position, so the count must agree."""
        save_checkpoint(Twin().add_filter(ScalarKalman("x")), tmp_path / "c.h5")
        with pytest.raises(KeyError, match="1 filters"):
            restore_checkpoint(Twin(), tmp_path / "c.h5")

    def test_a_constructor_that_fails_says_what_it_was_building(self, tmp_path):
        """The note carries the node and the class."""
        path = tmp_path / "c.h5"
        save_checkpoint(Twin(initial_data={"p": Point(1, 2)}), path)
        with h5py.File(path, "a") as handle:
            del handle["twin/kwargs/initial_data/p/kwargs/y"]
        with pytest.raises(TypeError) as caught:
            load_checkpoint(path)
        assert "Point" in "".join(caught.value.__notes__)


@dataclass
class Box:
    """A mutable dataclass, which can be made to contain itself."""

    items: list


def renamed(ctx):
    """A function whose name no longer finds it."""
    return ctx


renamed.__qualname__ = "not_here"


class Forgetful(Component):
    """Counts steps, and declares nothing to save."""

    name = "forgetful"
    requires: set = set()
    provides = {"count"}

    def __init__(self):
        self.count = 0

    def execute(self, ctx):
        ctx["count"] = self.count

    def finalize_step(self, ctx):
        self.count += 1


class Colour(enum.Enum):
    """An enum to round-trip."""

    RED = 1


@dataclass(frozen=True)
class Point:
    """A dataclass to round-trip."""

    x: float
    y: float

    def norm(self):
        """A bound method to round-trip."""
        return math.hypot(self.x, self.y)


Pair = namedtuple("Pair", ["a", "b"])


class TestEncoding:
    """Values carried as a twin's initial data, so the whole path is used."""

    def round_trip(self, tmp_path, data):
        """Save *data* as initial data, and read it back."""
        save_checkpoint(Twin(initial_data=data), tmp_path / "c.h5")
        return load_checkpoint(tmp_path / "c.h5").initial_data

    def test_scalars_keep_their_type(self, tmp_path):
        """An int stays an int, bytes stay bytes."""
        data = {"n": None, "b": True, "i": 3, "f": 0.5, "c": 1 + 2j,
                "s": "text", "y": b"\x00\x01"}
        back = self.round_trip(tmp_path, data)
        assert back == data
        assert [type(v) for v in back.values()] == [type(v) for v in data.values()]

    def test_arrays(self, tmp_path):
        """Dtype kind and shape, including a 0-d array."""
        data = {"f": np.arange(6.0).reshape(2, 3), "i": np.arange(3),
                "b": np.array([True, False]), "s": np.array(["a", "bc"]),
                "z": np.array(2.5)}
        back = self.round_trip(tmp_path, data)
        for key, value in data.items():
            np.testing.assert_array_equal(back[key], value)
            assert back[key].dtype.kind == value.dtype.kind
            assert back[key].shape == value.shape

    def test_containers(self, tmp_path):
        """Including keys HDF5 cannot use as names."""
        data = {"l": [1, [2.0]], "t": (1, "a"), "s": {3, 1}, "fs": frozenset("ab"),
                "awkward keys": {"a/b": 1, "": 2, 3: "three"},
                "nested": {"inner": {"x": (1.0,)}}}
        assert self.round_trip(tmp_path, data) == data

    def test_references(self, tmp_path):
        """Stored by import path, and the same object comes back."""
        point = Point(3.0, 4.0)
        data = {"func": flux_from_power, "builtin": math.sqrt,
                "ufunc": np.sin, "cls": Point, "enum": Colour.RED,
                "method": point.norm, "partial": functools.partial(round, ndigits=1),
                "pair": Pair(1, 2), "point": point}
        back = self.round_trip(tmp_path, data)
        assert back["func"] is flux_from_power
        assert back["builtin"] is math.sqrt
        assert back["ufunc"] is np.sin
        assert back["cls"] is Point
        assert back["enum"] is Colour.RED
        assert back["method"]() == 5.0
        assert back["method"].__self__ is back["point"]
        assert back["partial"](1.26) == 1.3
        assert back["pair"] == Pair(1, 2) and isinstance(back["pair"], Pair)

    def test_material_from_density_is_storable(self, tmp_path):
        """Its heat capacity was a lambda; it must not be."""
        steel = Material.from_density("ss", 15.0, 8000.0, 500.0)
        back = self.round_trip(tmp_path, {"m": steel})["m"]
        temperature = np.array([300.0, 600.0])
        np.testing.assert_array_equal(
            back.heat_capacity(temperature), steel.heat_capacity(temperature)
        )


class TestFile:
    def test_metadata_round_trips(self, tmp_path):
        """Beside the format's own attributes."""
        save_checkpoint(Twin(), tmp_path / "c.h5", metadata={"steps": 7})
        meta = checkpoint_metadata(tmp_path / "c.h5")
        assert meta["steps"] == 7
        assert meta["format"] == "dt_tools.checkpoint"

    def test_the_file_records_the_dt_tools_version(self, tmp_path):
        """For provenance: the version that wrote it, which names a commit."""
        save_checkpoint(Twin(), tmp_path / "c.h5")
        meta = checkpoint_metadata(tmp_path / "c.h5")
        assert meta["dt_tools_version"] == dt_tools.__version__

    def test_reserved_metadata_is_refused(self, tmp_path):
        """The format's attributes cannot be overwritten."""
        with pytest.raises(CheckpointError, match="reserved"):
            save_checkpoint(Twin(), tmp_path / "c.h5", metadata={"version": 2})

    def test_a_file_that_is_not_a_checkpoint_is_refused(self, tmp_path):
        """An empty HDF5 file, say."""
        with h5py.File(tmp_path / "other.h5", "w"):
            pass
        with pytest.raises(CheckpointError, match="not a dt_tools checkpoint"):
            load_checkpoint(tmp_path / "other.h5")

    def test_a_newer_version_is_refused(self, tmp_path):
        """Rather than misread."""
        save_checkpoint(Twin(), tmp_path / "c.h5")
        with h5py.File(tmp_path / "c.h5", "a") as handle:
            handle.attrs["version"] = 99
        with pytest.raises(CheckpointError, match="version 99"):
            load_checkpoint(tmp_path / "c.h5")

    def test_state_is_readable_by_name(self, tmp_path):
        """The layout is inspectable without dt_tools."""
        twin = reactor()
        march(twin, 0, 2)
        save_checkpoint(twin, tmp_path / "c.h5")
        with h5py.File(tmp_path / "c.h5", "r") as handle:
            np.testing.assert_array_equal(
                handle["state/components/point_kinetics/state"][()],
                twin.components[0].state,
            )


class Steps(Source):
    """The reactor's inputs, for a fixed number of steps."""

    def __init__(self, count):
        self.remaining = iter(range(count))

    def read(self):
        step = next(self.remaining, None)
        return None if step is None else inputs(step)


class TestReporter:
    def test_writes_on_its_cadence_and_at_the_end(self, tmp_path):
        """Seven steps on a cadence of three still leaves step seven."""
        path = tmp_path / "restart.h5"
        twin = reactor()
        reporter = CheckpointReporter(twin, path, every=3)
        run(twin, Steps(7), [MemoryReporter(), reporter])
        assert checkpoint_metadata(path)["steps"] == 7

        reference = reactor()
        expected = march(reference, 0, 9)
        assert_same(march(load_checkpoint(path), 7, 9), expected[7:])

    def test_every_must_be_positive(self, tmp_path):
        """Zero would never write."""
        with pytest.raises(ValueError, match="every"):
            CheckpointReporter(Twin(), tmp_path / "c.h5", every=0)


class FileStrategy:
    """Shaped like an ml_tools strategy, down to its HDF5 reader and writer."""

    def __init__(self, slope=1.0):
        self.slope = slope
        self.input_features = {"x": None}
        self.predicted_feature_names = ["y"]

    def write_model_to_hdf5(self, group):
        """Write the one parameter."""
        group.create_dataset("slope", data=self.slope)

    @classmethod
    def read_from_file(cls, file_name):
        """Read it back from a file of its own."""
        with h5py.File(file_name, "r") as handle:
            return cls(float(handle["slope"][()]))


def predict_with_slope(strategy, values):
    """The predict seam, for FileStrategy."""
    return {"y": np.array([strategy.slope * values["x"]])}


class TestThirdParty:
    def test_a_strategy_is_written_by_its_own_writer(self, tmp_path):
        """And read back by its own reader."""
        twin = Twin().add(PredictionComponent(
            FileStrategy(2.5), predict=predict_with_slope
        ))
        save_checkpoint(twin, tmp_path / "c.h5")
        loaded = load_checkpoint(tmp_path / "c.h5")
        assert loaded.run({"x": 2.0})["y"] == 5.0

    def test_an_xs_set_round_trips(self, tmp_path):
        """Entries in order, with its group-count key."""
        xs_set = pytest.importorskip("xs_tools.model.xs_set")
        original = xs_set.XSSet(num_groups_key="XSTR")
        original["XSTR"] = np.array([0.2, 0.9])
        original["XSF"] = np.array([0.01, 0.1])
        save_checkpoint(Twin(initial_data={"xs": original}), tmp_path / "c.h5")
        back = load_checkpoint(tmp_path / "c.h5").initial_data["xs"]
        assert back.keys() == original.keys()
        assert back == original

    def test_a_real_strategy_round_trips(self, tmp_path):
        """End to end against ml_tools itself, when it is available."""
        pytest.importorskip("ml_tools")
        # pylint: disable=import-error,import-outside-toplevel
        from sklearn.linear_model import LinearRegression

        from ml_tools import SeriesCollection, State, StateSeries
        from ml_tools.model.feature_processor import NoProcessing
        from ml_tools.model.sklearn_strategy import SklearnStrategy

        rng = np.random.default_rng(0)
        series = [
            StateSeries([State({
                "a": np.array([a]), "b": np.array([b]),
                "y": np.array([3.0 * a - 2.0 * b]),
            })])
            for a, b in rng.uniform(0, 5, size=(60, 2))
        ]
        strategy = SklearnStrategy(
            {"a": NoProcessing(), "b": NoProcessing()}, "y", LinearRegression
        )
        strategy.train(SeriesCollection(series))
        save_checkpoint(Twin().add(PredictionComponent(strategy)), tmp_path / "c.h5")

        loaded = load_checkpoint(tmp_path / "c.h5")
        assert loaded.run({"a": 2.0, "b": 1.0})["y"] == pytest.approx(4.0, abs=1e-3)


class TwoFeatureStrategy(FileStrategy):
    """A FileStrategy that predicts two features."""

    def __init__(self, slope=1.0):
        super().__init__(slope)
        self.predicted_feature_names = ["y", "z"]


def predict_twice(strategy, values):
    """Another predict seam, for FileStrategy."""
    return {name: np.array([2.0 * strategy.slope * values["x"]])
            for name in strategy.predicted_feature_names}


class Decaying(BatemanComponent):
    """A user's Bateman component, built on the base's constructor."""

    name = "decaying"

    def transition_matrix(self, ctx):
        return -np.eye(len(self.nuclide_names))


def described(value):
    """*value* as plain data, an object as the call a checkpoint writes."""
    if isinstance(value, Checkpointable):
        args, kwargs = value.checkpoint_args()
        return type(value), described(list(args)), described(kwargs)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return type(value), {
            field.name: described(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if field.init
        }
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tolist()
    if isinstance(value, (list, tuple)):
        return type(value), [described(member) for member in value]
    if isinstance(value, Mapping):
        return {key: described(member) for key, member in value.items()}
    return value


def declarer(obj):
    """The class whose configuration_attrs *obj* uses."""
    return next(
        cls for cls in type(obj).__mro__ if "configuration_attrs" in vars(cls)
    )


def append(attribute, value):
    """An edit that appends *value* to the list *attribute* holds."""
    return lambda obj: getattr(obj, attribute).append(value)


def callable_search(**kwargs):
    """A search on a callable gauge."""
    return ControlSearch(
        "search", knob_key="knob", target=1.0, bounds=(-10.0, 10.0),
        evaluate=linear_gauge, depends_on={"load"}, **kwargs,
    )


class LabeledParameters(KineticsParameters):
    """A user's subclass that keeps the constructor."""


class CenteredSearch(ControlSearch):
    """A user's search whose constructor takes no initial position."""

    def __init__(self, name, half_width):
        super().__init__(
            name, knob_key="knob", target=1.0,
            bounds=(-half_width, half_width), evaluate=linear_gauge,
            depends_on={"load"},
        )


def modeled_search():
    """A search on a model twin's gauge."""
    return ControlSearch(
        "search", knob_key="knob", gauge_key="gauge", target=1.0,
        bounds=(-10.0, 10.0),
        model=Twin().add(Derived("gauge", gauge, requires={"knob", "load"})),
    )


def linear_gauge(knob, ctx):
    """A gauge as a callable of the knob and the state."""
    return 2.0 * knob + ctx["load"]


def steeper_gauge(knob, ctx):
    """Another gauge."""
    return 3.0 * knob + ctx["load"]


def kinetics_parameters():
    """Point-kinetics parameters to edit."""
    return KineticsParameters(
        U235_THERMAL_6GROUP, beta_eff=0.007, generation_time=4.6e-5
    )


def two_group(**kwargs):
    """A two-group set with neutron speeds and an energy release."""
    return MultigroupCrossSections(
        2,
        total=[0.03, 0.1],
        scatter=[[0.0, 0.0], [0.02, 0.0]],
        nu_fission=[0.005, 0.1],
        chi=[1.0, 0.0],
        velocities=[1.0e7, 2.2e5],
        kappa_fission=[3.0e-11, 3.0e-11],
        **kwargs,
    )


def multigroup_kinetics():
    """Multigroup kinetics to edit."""
    return MultigroupKinetics(two_group(), U235_THERMAL_6GROUP, beta_eff=0.007)


def film_htc(power):
    """A clad-surface heat transfer coefficient, W/m^2/K."""
    return 1000.0 + 1.0e-4 * power


def decay_chain():
    """A two-nuclide chain to edit."""
    return DecayChain(
        [Nuclide("a", decay_constant=1.0e-3), Nuclide("b", 1.0e-4)],
        [Transition("a", "b")],
        fission_xs=0.1,
    )


#: Each class #146 declares, with the names it declares.
DECLARED = {
    ControlRod: ("name", "worth"),
    RodBank: ("rods", "reactivity_key", "reference", "per_rod_prefix"),
    ReactivityFeedback: (
        "value_key", "coefficient", "reference", "reactivity_key"
    ),
    ReactivitySum: ("terms", "total_key"),
    type(in_dollars(0.5, 0.007)): ("worth", "beta_eff"),
    ControlSearch: (
        "knob_key", "target", "bounds", "gauge_key", "model", "evaluate",
        "tolerance", "max_iterations", "warm_start", "strict",
        "saturation_key", "same_step",
    ),
    KineticsParameters: (
        "data", "beta_eff", "generation_time", "source", "fractions",
        "decay_constants",
    ),
    PointKinetics: (
        "reactivity_key", "dt_key", "power_key", "precursor_key",
        "efold_limit",
    ),
    InversePointKinetics: (
        "power_key", "dt_key", "reactivity_key", "precursor_key"
    ),
    MultigroupBalance: (
        "cross_sections", "k_key", "flux_key", "reactivity_key", "power_key",
        "normalisation",
    ),
    MultigroupKinetics: (
        "beta_eff", "fractions", "decay_constants", "delayed_spectrum",
        "source", "dt_key", "flux_key", "power_key", "fission_source_key",
        "precursor_key", "substeps", "guard_prompt_critical", "step_limit",
    ),
    MultigroupCrossSections: (
        "groups", "total", "scatter", "nu_fission", "chi", "diffusion",
        "buckling", "velocities", "kappa_fission", "volume", "name",
    ),
    Filter: ("key",),
    ScalarKalman: (
        "key", "process_variance", "measurement_variance", "transition",
        "observation",
    ),
    HoldLastGood: ("key", "above", "below", "max_held"),
    Estimator: ("conditioner", "estimate_key"),
    FuelPin: ("surface_htc", "pin_count", "atol", "rtol", "max_iterations"),
    FuelTemperature: (
        "steady_state", "power_key", "htc_key", "dt_key", "prefix",
        "profile_key", "coolant_key",
    ),
    SurfaceHTC: ("correlation", "power_key", "htc_key"),
    DecayChain: ("transitions", "fission_xs"),
    BatemanComponent: ("dt_key",),
    ChainBatemanComponent: ("flux_key", "dt_key"),
    PredictionComponent: ("predict",),
    PredictionParameter: ("feature", "predict"),
    XsSetComponent: ("key", "predict"),
}


def owner_edit(make, attribute, edit, how="reassigned"):
    """One case of :data:`OWNER_EDITS`, named for its class and attribute."""
    return pytest.param(
        make, attribute, edit,
        id=f"{type(make()).__name__}.{attribute}-{how}",
    )


def reassigned(make, **values):
    """A case per attribute in *values*, each reassigned to its value."""
    return [
        owner_edit(make, attribute, assign(attribute, value))
        for attribute, value in values.items()
    ]


#: Each attribute DECLARED names reassigned, and each list or dict edited
#: in place, with the class that is built and edited.
OWNER_EDITS = [
    *reassigned(
        lambda: ControlRod("a", 0.5),
        name="b", worth=parameters.Constant(0.7),
    ),
    *reassigned(
        lambda: RodBank([ControlRod("a", 0.5)]),
        rods=[ControlRod("b", 0.2)],
        reactivity_key="rho_bank",
        reference=parameters.Constant(0.1),
        per_rod_prefix="rod_",
    ),
    owner_edit(
        lambda: RodBank([ControlRod("a", 0.5)]),
        "rods", append("rods", ControlRod("b", 0.2)), how="appended",
    ),
    *reassigned(
        lambda: ReactivityFeedback(value_key="fuel_temp", coefficient=-1.0e-4),
        value_key="clad_temp",
        coefficient=parameters.Constant(-2.0e-4),
        reference=parameters.Constant(300.0),
        reactivity_key="rho_temp",
    ),
    *reassigned(
        lambda: ReactivitySum(["rho_rods", "rho_temp"]),
        terms={"rho_rods": 1.0, "rho_xenon": -1.0},
        total_key="rho",
    ),
    owner_edit(
        lambda: ReactivitySum(["rho_rods", "rho_temp"]),
        "terms", edit_in_place("terms", "rho_xenon", -1.0), how="in-place",
    ),
    *reassigned(
        lambda: in_dollars(0.5, 0.007),
        worth=parameters.Constant(0.6),
        beta_eff=parameters.Constant(0.0072),
    ),
    *reassigned(
        callable_search,
        knob_key="rod",
        target=parameters.Constant(2.0),
        bounds=(-5.0, 5.0),
        evaluate=steeper_gauge,
        tolerance=1.0e-6,
        max_iterations=7,
        warm_start=None,
        strict=True,
        saturation_key="saturated",
        same_step=True,
    ),
    *reassigned(
        modeled_search,
        gauge_key="other_gauge",
        model=Twin(max_iterations=7).add(
            Derived("gauge", gauge, requires={"knob", "load"})
        ),
    ),
    *reassigned(
        kinetics_parameters,
        data=U235_FAST_6GROUP,
        beta_eff=parameters.Constant(0.0072),
        generation_time=parameters.Constant(5.0e-5),
        source=parameters.Constant(1.0e3),
        fractions=parameters.Constant([1.0 / 6.0] * 6),
        decay_constants=parameters.Constant([1.0] * 6),
    ),
    *reassigned(
        lambda: PointKinetics(kinetics_parameters()),
        reactivity_key="rho",
        dt_key="step",
        power_key="core_power",
        precursor_key="precursors",
        efold_limit=2.0,
    ),
    *reassigned(
        lambda: InversePointKinetics(kinetics_parameters()),
        power_key="core_power",
        dt_key="step",
        reactivity_key="rho",
        precursor_key="precursors",
    ),
    *reassigned(
        lambda: MultigroupBalance(two_group()),
        cross_sections=two_group(name="other"),
        k_key="k",
        flux_key="phi",
        reactivity_key="rho",
        normalisation=parameters.Constant(2.0),
    ),
    *reassigned(
        lambda: MultigroupBalance(two_group(), power_key="power"),
        power_key="core_power",
    ),
    *reassigned(
        multigroup_kinetics,
        beta_eff=parameters.Constant(0.0072),
        fractions=parameters.Constant([1.0 / 6.0] * 6),
        decay_constants=parameters.Constant([1.0] * 6),
        delayed_spectrum=parameters.Constant([1.0, 0.0]),
        source=parameters.Constant([1.0, 0.0]),
        dt_key="step",
        flux_key="phi",
        power_key="core_power",
        fission_source_key="fission_source",
        precursor_key="precursors",
        substeps=4,
        guard_prompt_critical=False,
        step_limit=0.5,
    ),
    *reassigned(
        two_group,
        groups=3,
        total=parameters.Constant([0.04, 0.1]),
        scatter=parameters.Constant([[0.0, 0.0], [0.03, 0.0]]),
        nu_fission=parameters.Constant([0.006, 0.1]),
        chi=parameters.Constant([0.9, 0.1]),
        diffusion=parameters.Constant(1.0),
        buckling=parameters.Constant(1.0e-3),
        velocities=parameters.Constant([2.0e7, 2.2e5]),
        kappa_fission=parameters.Constant([3.2e-11, 3.2e-11]),
        volume=parameters.Constant(2.0),
        name="core",
    ),
    *reassigned(lambda: Passthrough("x"), key="y"),
    *reassigned(
        lambda: ScalarKalman("x"),
        key="y",
        process_variance=0.2,
        measurement_variance=0.3,
        transition=0.9,
        observation=2.0,
    ),
    *reassigned(
        lambda: HoldLastGood("x", above=0.0, below=10.0, max_held=3),
        key="y", above=1.0, below=5.0, max_held=5,
    ),
    *reassigned(
        lambda: Estimator("estimator", ScalarKalman("x"), estimate_key="x_est"),
        conditioner=ScalarKalman("y"),
        estimate_key="x_hat",
    ),
    *reassigned(
        lambda: triga_pin(cells=3),
        surface_htc=2000.0,
        pin_count=57,
        atol=1.0e-5,
        rtol=1.0e-9,
        max_iterations=50,
    ),
    *reassigned(
        lambda: FuelTemperature(triga_pin(cells=3)),
        steady_state=True,
        power_key="core_power",
        htc_key="htc",
        dt_key="step",
        prefix="pin_",
        profile_key="profile",
        coolant_key="coolant",
    ),
    *reassigned(
        lambda: SurfaceHTC(triga_surface_htc),
        correlation=film_htc,
        power_key="core_power",
        htc_key="htc",
    ),
    *reassigned(
        decay_chain,
        transitions=(Transition("a", "b", branching=0.5),),
        fission_xs=xs.Constant(0.2),
    ),
    *reassigned(lambda: Decaying(["a", "b"]), dt_key="step"),
    *reassigned(
        lambda: Poisons(xenon_samarium_chain(0.13)),
        flux_key="phi", dt_key="step",
    ),
    *reassigned(
        lambda: PredictionComponent(FileStrategy(), predict=predict_with_slope),
        predict=predict_twice,
    ),
    *reassigned(
        lambda: PredictionParameter(
            TwoFeatureStrategy(), "y", predict=predict_with_slope
        ),
        feature="z",
        predict=predict_twice,
    ),
    *reassigned(
        lambda: XsSetComponent(
            TwoFeatureStrategy(), key="y", predict=predict_with_slope
        ),
        key="z",
        predict=predict_twice,
    ),
]


class TestOwnersConfiguration:
    """A checkpoint keeps the configuration of every owner and setting the
    live twin reads (#146)."""

    def test_a_rod_bank_restores_as_it_is_now(self, tmp_path):
        """The case #146 was filed for: a rod's worth, and the reference."""
        bank = RodBank([ControlRod("a", 0.5)])
        bank.rods[0].worth = parameters.Constant(0.7)
        bank.reference = parameters.Constant(0.1)
        back = round_trip(bank, tmp_path)
        assert (back.rods[0].worth.value, back.reference.value) == (0.7, 0.1)

    def test_a_search_restores_within_its_narrowed_bounds(self, tmp_path):
        """Bounds that leave out where it started, with the knob inside."""
        twin = Twin().add(callable_search(initial=0.0))
        twin.step({"load": -9.0})
        twin.components[0].bounds = (1.0, 10.0)
        save_checkpoint(twin, tmp_path / "c.h5")
        back = load_checkpoint(tmp_path / "c.h5").components[0]
        assert (back.bounds, back.knob) == ((1.0, 10.0), 5.0)

    def test_a_search_whose_knob_is_outside_its_bounds_is_refused_on_loading(
        self, tmp_path
    ):
        """Saved as it is, and refused by the constructor."""
        twin = Twin().add(callable_search(initial=0.0))
        twin.step({"load": -9.0})
        twin.components[0].bounds = (6.0, 10.0)
        save_checkpoint(twin, tmp_path / "c.h5")
        with pytest.raises(ValueError, match=r"initial 5\.0 is outside"):
            load_checkpoint(tmp_path / "c.h5")

    def test_following_the_advice_for_a_knob_outside_its_bounds_loads(
        self, tmp_path
    ):
        """Widen the bounds to the knob the message names, before saving."""
        twin = Twin().add(callable_search(initial=0.0))
        twin.step({"load": -9.0})
        twin.components[0].bounds = (6.0, 10.0)
        save_checkpoint(twin, tmp_path / "c.h5")
        with pytest.raises(ValueError, match="widen the bounds") as caught:
            load_checkpoint(tmp_path / "c.h5")
        knob = float(re.search(r"initial (\S+) is", str(caught.value))[1])
        twin.components[0].bounds = (knob, 10.0)
        save_checkpoint(twin, tmp_path / "c.h5")
        back = load_checkpoint(tmp_path / "c.h5").components[0]
        assert (back.bounds, back.knob) == ((5.0, 10.0), 5.0)

    def test_following_the_advice_to_move_the_knob_loads(self, tmp_path):
        """Solve again within the narrowed bounds, before saving."""
        twin = Twin().add(callable_search(initial=0.0))
        twin.step({"load": -9.0})
        search = twin.components[0]
        search.bounds = (6.0, 10.0)
        save_checkpoint(twin, tmp_path / "c.h5")
        with pytest.raises(ValueError, match=r"call solve_now\(\)"):
            load_checkpoint(tmp_path / "c.h5")
        search.solve_now({"load": -9.0})
        save_checkpoint(twin, tmp_path / "c.h5")
        back = load_checkpoint(tmp_path / "c.h5").components[0]
        assert (back.bounds, back.knob) == ((6.0, 10.0), 6.0)

    def test_a_search_with_its_own_constructor_keeps_its_arguments(
        self, tmp_path
    ):
        """Which need not take an initial position."""
        twin = Twin().add(CenteredSearch("search", 4.0))
        twin.step({"load": -9.0})
        back = load_checkpoint(save_checkpoint(twin, tmp_path / "c.h5"))
        assert (back.components[0].bounds, back.components[0].knob) == (
            (-4.0, 4.0), 4.0
        )

    def test_the_list_a_bank_was_built_from_stays_the_callers(self, tmp_path):
        """Appending to it changes neither the bank nor its checkpoint."""
        rods = [ControlRod("a", 0.5)]
        bank = RodBank(rods)
        rods.append(ControlRod("b", 0.2))
        back = round_trip(bank, tmp_path)
        assert [rod.name for rod in bank.rods] == ["a"]
        assert [rod.name for rod in back.rods] == ["a"]

    @pytest.mark.parametrize("terms", [
        ["rho_rods", "rho_temp"],
        {"rho_rods": 1.0, "rho_temp": 1.0},
    ], ids=["list", "dict"])
    def test_the_terms_a_sum_was_built_from_stay_the_callers(
        self, tmp_path, terms
    ):
        """Adding to them changes neither the sum nor its checkpoint."""
        total = ReactivitySum(terms)
        if isinstance(terms, list):
            terms.append("rho_xenon")
        else:
            terms["rho_xenon"] = -1.0
        back = round_trip(total, tmp_path)
        assert total.terms == {"rho_rods": 1.0, "rho_temp": 1.0}
        assert back.terms == {"rho_rods": 1.0, "rho_temp": 1.0}

    def test_kinetics_parameters_sharing_the_constructor_keep_an_edit(
        self, tmp_path
    ):
        """A subclass that keeps the constructor keeps its meaning too,
        which #141 left to the exact class."""
        params = LabeledParameters(
            U235_THERMAL_6GROUP, beta_eff=0.007, generation_time=4.6e-5
        )
        params.beta_eff = 0.0072
        back = reloaded_parameters(twin_of(params), tmp_path / "c.h5")
        assert (type(back), back.evaluate({}).beta_eff) == (
            LabeledParameters, 0.0072
        )

    def test_a_file_written_before_configuration_steps_on_the_same(
        self, tmp_path, monkeypatch
    ):
        """Each object written as the call it was built with, as files
        were written before configuration was checkpointed (#143), restarts
        exactly as the twin it was saved from."""
        twin = reactor().add(MultigroupBalance(
            two_group(), flux_key="mg_flux", power_key="power"
        ))
        twin.add(callable_search(initial=0.0)).set_initial("load", -9.0)
        march(twin, 0, 3)
        with monkeypatch.context() as patched:
            patched.setattr(
                Checkpointable, "checkpoint_args",
                lambda obj: obj._init_args,  # pylint: disable=protected-access
            )
            patched.delattr(ControlSearch, "checkpoint_args")
            save_checkpoint(twin, tmp_path / "c.h5")
        loaded = load_checkpoint(tmp_path / "c.h5")
        assert_same(march(loaded, 3, 6), march(twin, 3, 6))

    def test_a_power_constraint_added_later_is_refused_on_loading(
        self, tmp_path
    ):
        """Saved as it is, beside the normalisation it was built with, and
        refused by the constructor, as ADR 0004 says."""
        balance = MultigroupBalance(two_group())
        balance.power_key = "power"
        with pytest.raises(ValueError, match="not both"):
            round_trip(balance, tmp_path)

    def test_a_balance_held_at_power_restores(self, tmp_path):
        """With no normalisation, as it was built."""
        back = round_trip(MultigroupBalance(two_group(), power_key="power"),
                          tmp_path)
        assert (back.power_key, back.normalisation) == ("power", None)

    @pytest.mark.parametrize("make, attribute, edit", OWNER_EDITS)
    def test_an_edit_is_restored(self, tmp_path, make, attribute, edit):
        """Through the file, as the live object holds it, and as its own
        class."""
        live = make()
        edit(live)
        assert described(getattr(live, attribute)) != described(
            getattr(make(), attribute)
        )
        back = round_trip(live, tmp_path)
        assert type(back) is type(live)
        assert described(getattr(back, attribute)) == described(
            getattr(live, attribute)
        )

    @pytest.mark.parametrize("cls", DECLARED, ids=lambda cls: cls.__name__)
    def test_each_class_declares_its_configuration(self, cls):
        """The names #146 lists, on the class itself."""
        assert vars(cls).get("configuration_attrs") == DECLARED[cls]

    def test_every_declared_name_is_edited(self):
        """By a case of the edits above, so none goes untested."""
        edited = {
            (declarer(case.values[0]()), case.values[1]) for case in OWNER_EDITS
        }
        assert edited == {
            (cls, name) for cls, names in DECLARED.items() for name in names
        }

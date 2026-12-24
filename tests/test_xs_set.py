"""Tests for cross sections taken from a predicted ``XSSet``.

These run without ``xs_tools`` installed, which is the point of the adapter
reading the set through ``in``, ``[]`` and ``keys()``: a plain dict stands in
for an ``XSSet`` everywhere except the one test at the end that trains the
real thing.
"""

import numpy as np
import pytest

from dt_tools import Component, Twin
from dt_tools.components.multigroup import (
    MultigroupBalance,
    MultigroupCrossSections,
)
from dt_tools.components.multigroup.xs_set import (
    XsSetComponent,
    XsSetCrossSections,
    XsSetNames,
    xs_set_entry,
    xs_set_parameters,
)
from dt_tools.components.parameters import FromKey
from tests.fixed import refused

# A two-group set, given twice: once the way xs_tools stores it, and once
# the way MultigroupCrossSections takes it. Everything below turns on the
# two being the same physics.
#
#   D = 1 / (3 XSTR)      total = XSRM + in-group scatter
#   XSS is [from][into]   scatter is [into][from]
TRANSPORT = [1.0 / (3.0 * 1.4), 1.0 / (3.0 * 0.4)]
FROM_INTO = [[0.500, 0.025], [0.000, 1.100]]
INTO_FROM = [[0.500, 0.000], [0.025, 1.100]]
REMOVAL = [0.527 - 0.500, 1.200 - 1.100]
TOTAL = [0.527, 1.200]
NU_FISSION = [0.0, 0.0272]
CHI = [1.0, 0.0]
KAPPA = [0.0, 3.584e-13]
BUCKLING = 3.12e-3
VOLUME = 131380.0


def xs_set(**overrides):
    """The set as xs_tools would publish it, as a plain mapping."""
    values = {
        "XSTR": np.array(TRANSPORT),
        "XSS": np.array(FROM_INTO),
        "XSRM": np.array(REMOVAL),
        "NXSF": np.array(NU_FISSION),
        "CHI": np.array(CHI),
        "KXSF": np.array(KAPPA),
        "BB": BUCKLING,
    }
    values.update(overrides)
    return values


def hand_built(**overrides):
    """The same physics, written out by hand."""
    arguments = {
        "total": TOTAL,
        "scatter": INTO_FROM,
        "nu_fission": NU_FISSION,
        "chi": CHI,
        "diffusion": [1.4, 0.4],
        "buckling": BUCKLING,
        "kappa_fission": KAPPA,
        "volume": VOLUME,
    }
    arguments.update(overrides)
    return MultigroupCrossSections(groups=2, **arguments)


class StubStrategy:
    """A trained strategy that predicts a cross-section set.

    Shaped like an ml_tools strategy, and its own predict seam.
    """

    def __init__(self, outputs=("xsset",), value=None):
        self.input_features = {"bank": None}
        self.predicted_feature_names = list(outputs)
        self.isTrained = True  # pylint: disable=invalid-name
        self._value = xs_set() if value is None else value
        self.calls = 0

    def __call__(self, _strategy, values):
        """Predict, shifting the thermal removal with the bank position."""
        self.calls += 1
        predicted = self._value
        if isinstance(predicted, dict):
            predicted = dict(predicted)
            predicted["XSRM"] = (
                np.array(REMOVAL) + [0.0, 0.01 * values["bank"]]
            )
        result = {name: 1.0 for name in self.predicted_feature_names}
        result[self.predicted_feature_names[0]] = predicted
        return result


class TestTheSetIsTheHandBuiltPhysics:
    """The whole point: the conversion changes nothing but the notation."""

    def test_k_and_spectrum_match_a_hand_built_set(self) -> None:
        """Same operators, so the same eigenvalue and the same shape."""
        expected_k, expected_shape = hand_built().evaluate({}).solve()
        got_k, got_shape = (
            XsSetCrossSections(2, volume=VOLUME)
            .evaluate({"xsset": xs_set()})
            .solve()
        )
        assert got_k == pytest.approx(expected_k, rel=1e-12)
        assert got_shape == pytest.approx(expected_shape, rel=1e-12)

    def test_loss_and_production_operators_match(self) -> None:
        """Not just the eigenvalue -- every entry of both operators."""
        expected = hand_built().evaluate({})
        got = XsSetCrossSections(2, volume=VOLUME).evaluate(
            {"xsset": xs_set()}
        )
        assert got.loss == pytest.approx(expected.loss)
        assert got.production == pytest.approx(expected.production)
        assert got.absorption == pytest.approx(expected.absorption)
        assert got.leakage == pytest.approx(expected.leakage)
        assert got.kappa_fission == pytest.approx(expected.kappa_fission)

    def test_removal_gets_its_in_group_scatter_back(self) -> None:
        """XSRM excludes in-group scattering; the total puts it back."""
        parameters = xs_set_parameters()
        assert parameters["total"]({"xsset": xs_set()}) == pytest.approx(TOTAL)

    def test_scattering_is_transposed(self) -> None:
        """xs_tools stores from-into, the balance takes into-from."""
        parameters = xs_set_parameters()
        assert parameters["scatter"]({"xsset": xs_set()}) == pytest.approx(
            np.array(INTO_FROM)
        )

    def test_diffusion_comes_from_the_transport_cross_section(self) -> None:
        """D = 1 / (3 Sigma_tr)."""
        parameters = xs_set_parameters()
        assert parameters["diffusion"]({"xsset": xs_set()}) == pytest.approx(
            [1.4, 0.4]
        )


class TestShapes:
    """A set is stored flat as often as not."""

    def test_a_flat_scattering_matrix_is_reshaped(self) -> None:
        """A (G*G,) XSS reads the same as a (G, G) one."""
        flat = xs_set(XSS=np.array(FROM_INTO).reshape(-1))
        parameters = xs_set_parameters()
        assert parameters["scatter"]({"xsset": flat}) == pytest.approx(
            np.array(INTO_FROM)
        )

    def test_a_flat_matrix_that_is_not_square_is_rejected(self) -> None:
        """Three values cannot be a scattering matrix."""
        parameters = xs_set_parameters()
        with pytest.raises(ValueError, match="not a square matrix"):
            parameters["scatter"]({"xsset": xs_set(XSS=np.zeros(3))})

    def test_a_scalar_buckling_broadcasts(self) -> None:
        """One number for the core, which is what BB usually is."""
        assert XsSetCrossSections(2).evaluate(
            {"xsset": xs_set(BB=BUCKLING)}
        ).leakage == pytest.approx([1.4 * BUCKLING, 0.4 * BUCKLING])

    def test_a_per_group_buckling_is_taken_as_given(self) -> None:
        """A set may carry one buckling per group instead."""
        assert XsSetCrossSections(2).evaluate(
            {"xsset": xs_set(BB=[2.0e-3, 4.0e-3])}
        ).leakage == pytest.approx([1.4 * 2.0e-3, 0.4 * 4.0e-3])


class TestWhatIsMissingIsSaidPlainly:
    """The set arrives from a model, so its contents are not guaranteed."""

    def test_a_missing_cross_section_names_itself_and_what_is_there(
        self,
    ) -> None:
        """The message has to be enough to fix the names with."""
        broken = xs_set()
        del broken["NXSF"]
        with pytest.raises(KeyError, match="'NXSF'") as caught:
            XsSetCrossSections(2).evaluate({"xsset": broken})
        assert "XSRM" in str(caught.value)
        assert "nu_fission" in str(caught.value)

    def test_something_that_is_not_a_set_is_rejected(self) -> None:
        """A strategy predicting a number is the likely mistake."""
        with pytest.raises(TypeError, match="XSSet"):
            XsSetCrossSections(2).evaluate({"xsset": 1.234})

    def test_a_zero_transport_cross_section_is_rejected(self) -> None:
        """D = 1 / (3 XSTR) would be a pole, not a diffusion coefficient."""
        with pytest.raises(ValueError, match="must be > 0"):
            XsSetCrossSections(2).evaluate(
                {"xsset": xs_set(XSTR=np.array([0.0, 0.8333]))}
            )

    def test_the_group_count_is_still_checked(self) -> None:
        """A three-group set does not quietly become a two-group one."""
        wrong = xs_set(NXSF=np.zeros(3))
        with pytest.raises(ValueError, match="nu_fission must be 2"):
            XsSetCrossSections(2).evaluate({"xsset": wrong})


class TestNames:
    """MPACT's names are a default, not a requirement."""

    def test_every_name_can_be_changed(self) -> None:
        """A set from somewhere else reads the same with its own names."""
        renamed = {
            "tr": np.array(TRANSPORT),
            "s": np.array(FROM_INTO),
            "rm": np.array(REMOVAL),
            "nf": np.array(NU_FISSION),
            "chi": np.array(CHI),
        }
        names = XsSetNames(
            transport="tr",
            removal="rm",
            scatter="s",
            nu_fission="nf",
            chi="chi",
            kappa_fission=None,
            buckling=None,
        )
        expected, _ = hand_built(
            buckling=0.0, kappa_fission=None
        ).evaluate({}).solve()
        got, _ = (
            XsSetCrossSections(2, names=names)
            .evaluate({"xsset": renamed})
            .solve()
        )
        assert got == pytest.approx(expected, rel=1e-12)

    def test_a_set_may_carry_the_diffusion_coefficient_itself(self) -> None:
        """The xs_tools readers put D next to XSTR; read it rather than XSTR."""
        names = XsSetNames(diffusion="D", transport=None)
        carried = xs_set(D=np.array([1.4, 0.4]))
        del carried["XSTR"]
        expected = hand_built().evaluate({})
        got = XsSetCrossSections(2, names=names, volume=VOLUME).evaluate(
            {"xsset": carried}
        )
        assert got.loss == pytest.approx(expected.loss)

    def test_a_set_may_carry_the_total_cross_section_itself(self) -> None:
        """Then there is no in-group scatter to add back."""
        names = XsSetNames(total="XST", removal=None)
        carried = xs_set(XST=np.array(TOTAL))
        del carried["XSRM"]
        expected = hand_built().evaluate({})
        got = XsSetCrossSections(2, names=names, volume=VOLUME).evaluate(
            {"xsset": carried}
        )
        assert got.loss == pytest.approx(expected.loss)

    def test_naming_both_of_a_pair_is_rejected(self) -> None:
        """Which of the two the set means would be a guess."""
        with pytest.raises(ValueError, match="exactly one of diffusion"):
            XsSetNames(diffusion="D")

    def test_naming_neither_of_a_pair_is_rejected(self) -> None:
        """A set with no total and no removal has no loss operator."""
        with pytest.raises(ValueError, match="exactly one of total"):
            XsSetNames(removal=None)

    def test_no_buckling_means_no_leakage(self) -> None:
        """Explicit, rather than a set that silently lost its leakage."""
        names = XsSetNames(buckling=None)
        operators = XsSetCrossSections(2, names=names).evaluate(
            {"xsset": xs_set()}
        )
        assert operators.leakage == pytest.approx([0.0, 0.0])

    def test_no_energy_release_leaves_kappa_fission_unset(self) -> None:
        """A set for k and the spectrum only."""
        sections = XsSetCrossSections(2, names=XsSetNames(kappa_fission=None))
        assert sections.kappa_fission is None
        assert sections.evaluate({"xsset": xs_set()}).kappa_fission is None


class TestWhatElseTheSetCarries:
    """A set is not limited to what the balance takes."""

    def test_velocities_can_come_from_the_set(self) -> None:
        """Which is where a set that carries them should be read."""
        names = XsSetNames(velocities="VEL")
        carried = xs_set(VEL=np.array([1.0e7, 2.2e5]))
        operators = XsSetCrossSections(2, names=names).evaluate(
            {"xsset": carried}
        )
        assert operators.velocities == pytest.approx([1.0e7, 2.2e5])

    def test_velocities_may_still_be_given_at_the_constructor(self) -> None:
        """For a set that does not carry them."""
        sections = XsSetCrossSections(2, velocities=[1.0e7, 2.2e5])
        assert sections.evaluate(
            {"xsset": xs_set()}
        ).velocities == pytest.approx([1.0e7, 2.2e5])

    def test_giving_velocities_twice_is_rejected(self) -> None:
        """Which of the two the model meant would be a guess."""
        with pytest.raises(ValueError, match="do not also pass"):
            XsSetCrossSections(
                2, names=XsSetNames(velocities="VEL"), velocities=[1.0, 2.0]
            )

    def test_any_entry_can_be_read_as_a_parameter(self) -> None:
        """Delayed neutron data next to the group constants, say."""
        beta = xs_set_entry("BETA_EFF")
        assert beta.depends_on == {"xsset"}
        assert beta({"xsset": xs_set(BETA_EFF=0.0068)}) == pytest.approx(0.0068)

    def test_an_entry_from_another_key(self) -> None:
        """Two cores, two sets, one parameter each."""
        beta = xs_set_entry("BETA_EFF", key="core_xs")
        assert beta.depends_on == {"core_xs"}
        assert beta({"core_xs": xs_set(BETA_EFF=0.0068)}) == pytest.approx(
            0.0068
        )

    def test_a_missing_entry_says_what_the_set_holds(self) -> None:
        """The same message the group constants get."""
        with pytest.raises(KeyError, match="BETA_EFF"):
            xs_set_entry("BETA_EFF")({"xsset": xs_set()})


class TestExtraAbsorption:
    """The poison a model was trained without."""

    def test_it_adds_to_the_total_cross_section(self) -> None:
        """Per group, so a thermal poison stays thermal."""
        parameters = xs_set_parameters(extra_absorption=[0.0, 0.05])
        assert parameters["total"]({"xsset": xs_set()}) == pytest.approx(
            [TOTAL[0], TOTAL[1] + 0.05]
        )

    def test_it_may_depend_on_the_state(self) -> None:
        """Which is the whole use: an inventory the twin tracks."""
        sections = XsSetCrossSections(
            2, extra_absorption=FromKey("poison_absorption")
        )
        assert sections.depends_on == {"xsset", "poison_absorption"}
        clean = sections.evaluate({"xsset": xs_set(), "poison_absorption": 0.0})
        poisoned = sections.evaluate(
            {"xsset": xs_set(), "poison_absorption": 0.02}
        )
        assert poisoned.solve()[0] < clean.solve()[0]

    def test_a_missing_dependency_is_caught_before_it_is_read(self) -> None:
        """Declared, so the resolver and the set both check it."""
        sections = XsSetCrossSections(
            2, extra_absorption=FromKey("poison_absorption")
        )
        with pytest.raises(KeyError, match="poison_absorption"):
            sections.evaluate({"xsset": xs_set()})


class TestTheKeyIsTheWiring:
    """One dependency, so the resolver can see it."""

    def test_the_set_is_the_only_dependency(self) -> None:
        """Everything else is read out of it."""
        assert XsSetCrossSections(2).depends_on == {"xsset"}

    def test_the_key_can_be_renamed(self) -> None:
        """Two cores in one twin need two keys."""
        sections = XsSetCrossSections(2, key="core_xs")
        assert sections.depends_on == {"core_xs"}
        assert sections.evaluate({"core_xs": xs_set()}).solve()[0] > 0.0

    def test_repr_names_the_key(self) -> None:
        """Because the key is what has to line up with the component."""
        assert "core_xs" in repr(XsSetCrossSections(2, key="core_xs"))


class TestTheComponent:
    """Wrapping the strategy that predicts the set."""

    def test_it_takes_its_wiring_from_the_strategy(self) -> None:
        """requires and provides, as any prediction component does."""
        strategy = StubStrategy()
        component = XsSetComponent(strategy, predict=strategy)
        assert component.requires == {"bank"}
        assert component.provides == {"xsset"}
        assert component.key == "xsset"

    def test_the_set_is_published_unconverted(self) -> None:
        """Not turned into a float, which is what a scalar prediction gets."""
        strategy = StubStrategy()
        component = XsSetComponent(strategy, predict=strategy)
        context = Twin().add(component).run({"bank": 0.0})
        assert isinstance(context["xsset"], dict)
        assert context["xsset"]["NXSF"] == pytest.approx(NU_FISSION)

    def test_other_predictions_are_still_numbers(self) -> None:
        """A strategy may predict a set and a few scalars beside it."""
        strategy = StubStrategy(outputs=("xsset", "burnup"))
        component = XsSetComponent(strategy, key="xsset", predict=strategy)
        context = Twin().add(component).run({"bank": 0.0})
        assert isinstance(context["burnup"], float)

    def test_the_set_must_be_named_when_there_is_a_choice(self) -> None:
        """Guessing which of two predictions is the set would be a guess."""
        strategy = StubStrategy(outputs=("xsset", "burnup"))
        with pytest.raises(ValueError, match="say which"):
            XsSetComponent(strategy, predict=strategy)

    def test_a_key_the_strategy_does_not_predict_is_rejected(self) -> None:
        """At construction, not at the first step."""
        strategy = StubStrategy()
        with pytest.raises(ValueError, match="does not predict 'core_xs'"):
            XsSetComponent(strategy, key="core_xs", predict=strategy)

    def test_a_prediction_that_is_not_a_set_is_rejected(self) -> None:
        """Named, so it is clear which component and which feature."""
        strategy = StubStrategy(value=3.0)
        component = XsSetComponent(strategy, predict=strategy)
        with pytest.raises(TypeError, match="cannot be read"):
            Twin().add(component).run({"bank": 0.0})


class TestEndToEnd:
    """Predicting into a balance, which is what this is for."""

    def build(self):
        """A twin: predict a set, solve the balance against it."""
        strategy = StubStrategy()
        twin = (
            Twin()
            .add(XsSetComponent(strategy, predict=strategy))
            .add(
                MultigroupBalance(
                    XsSetCrossSections(2, volume=VOLUME),
                    power_key="power",
                    flux_key="group_flux",
                )
            )
        )
        return twin, strategy

    def test_the_balance_reads_what_the_model_predicted(self) -> None:
        """At bank 0 the prediction is the hand-built set exactly."""
        twin, _ = self.build()
        expected, _ = hand_built().evaluate({}).solve()
        context = twin.run({"bank": 0.0, "power": 1.1e6})
        assert context["k_eff"] == pytest.approx(expected, rel=1e-12)

    def test_moving_the_bank_moves_k(self) -> None:
        """The set is re-read every solve, not captured at construction."""
        twin, _ = self.build()
        withdrawn = twin.run({"bank": 0.0, "power": 1.1e6})["k_eff"]
        inserted = twin.run({"bank": 5.0, "power": 1.1e6})["k_eff"]
        assert inserted < withdrawn

    def test_the_flux_is_normalised_to_power(self) -> None:
        """kappa Sigma_f comes from the set, so the watts are the set's."""
        twin, _ = self.build()
        context = twin.run({"bank": 0.0, "power": 1.1e6})
        flux = np.asarray(context["group_flux"])
        assert VOLUME * float(np.dot(KAPPA, flux)) == pytest.approx(1.1e6)

    def coupled(self, kind):
        """A Doppler loop: the set moves with a temperature it drives."""
        class Surrogate(Component):
            """The thermal removal follows the fuel temperature."""

            name = "cross_sections"
            requires = {"fuel_temp"}
            provides = {"xsset"}

            def execute(self, ctx):
                """Publish a set at this temperature."""
                ctx["xsset"] = kind(
                    REMOVAL[1] + 2e-5 * (ctx["fuel_temp"] - 300.0)
                )

        class Fuel(Component):
            """A temperature that follows the thermal flux."""

            name = "fuel"
            requires = {"group_flux"}
            provides = {"fuel_temp"}

            def execute(self, ctx):
                """Heat up with the flux."""
                ctx["fuel_temp"] = 300.0 + 1e-11 * float(
                    np.asarray(ctx["group_flux"])[1]
                )

        return (
            Twin()
            .add(Surrogate())
            .add(Fuel())
            .add(
                MultigroupBalance(
                    XsSetCrossSections(2, volume=VOLUME),
                    power_key="power",
                    flux_key="group_flux",
                )
            )
        )

    def test_a_set_in_a_coupled_group_converges(self) -> None:
        """The set is a feedback key, and has to converge like any other.

        Measured element by element against the group's own tolerances --
        not by equality, which would report "changed" every sweep and
        never converge.
        """
        def as_dict(thermal_removal):
            """The set at a thermal removal."""
            return xs_set(XSRM=np.array([REMOVAL[0], thermal_removal]))

        context = self.coupled(as_dict).run({
            "power": 1.1e6, "fuel_temp": 300.0, "xsset": as_dict(REMOVAL[1]),
        })
        assert context["fuel_temp"] > 300.0
        assert context["k_eff"] > 0.0

    def test_a_real_xs_set_in_a_coupled_group_converges(self) -> None:
        """The same, through xs_tools' own container."""
        pytest.importorskip("xs_tools")

        # pylint: disable=import-error
        from xs_tools import XSSet

        def as_set(thermal_removal):
            """The set at a thermal removal, as an XSSet."""
            values = XSSet()
            for name, value in xs_set().items():
                values[name] = value
            values["XSRM"] = np.array([REMOVAL[0], thermal_removal])
            return values

        context = self.coupled(as_set).run({
            "power": 1.1e6, "fuel_temp": 300.0, "xsset": as_set(REMOVAL[1]),
        })
        assert context["fuel_temp"] > 300.0
        assert isinstance(context["xsset"], XSSet)

    def test_importing_this_module_loads_neither_package(self) -> None:
        """The reason the set is read by duck typing."""
        import subprocess  # pylint: disable=import-outside-toplevel
        import sys  # pylint: disable=import-outside-toplevel

        code = (
            "import sys, dt_tools.components.multigroup.xs_set as m; "
            "assert 'xs_tools' not in sys.modules; "
            "assert 'ml_tools' not in sys.modules"
        )
        assert subprocess.run(
            [sys.executable, "-c", code], check=False
        ).returncode == 0

    def test_round_trip_through_a_real_xs_tools_model(self) -> None:
        """Against xs_tools itself, when it is installed."""
        pytest.importorskip("xs_tools")

        # Optional by design: CI installs neither xs_tools nor ml_tools,
        # because ml_tools pulls in tensorflow. importorskip guards the run;
        # pylint sees the imports statically.
        # pylint: disable=import-error
        from ml_tools import SeriesCollection, State, StateSeries
        from ml_tools.model.feature_processor import NoProcessing
        from xs_tools import LinearInterpolationStrategy, XSSet, XSSetProcessor

        def real_set(bank):
            """The same two-group set, with the bank in the thermal removal."""
            values = XSSet()
            for name, value in xs_set().items():
                values[name] = value
            values["XSRM"] = np.array(REMOVAL) + [0.0, 0.01 * bank]
            return values

        strategy = LinearInterpolationStrategy(
            input_features={"bank": NoProcessing()},
            predicted_features={"xsset": XSSetProcessor(xsset=real_set(0.0))},
        )
        strategy.train(SeriesCollection([
            StateSeries([
                State({"bank": np.array([bank]), "xsset": real_set(bank)})
            ])
            for bank in (0.0, 1.0, 2.0)
        ]))

        twin = (
            Twin()
            .add(XsSetComponent(strategy))
            .add(MultigroupBalance(XsSetCrossSections(2, volume=VOLUME)))
        )
        context = twin.run({"bank": 0.0, "power": 1.1e6})

        expected, _ = hand_built().evaluate({}).solve()
        assert isinstance(context["xsset"], XSSet)
        assert context["k_eff"] == pytest.approx(expected, rel=1e-6)
        assert twin.run({"bank": 2.0, "power": 1.1e6})["k_eff"] < expected


class TestFixedSettings:
    """The parameters and the features are built once (#147)."""

    def test_a_new_key_is_refused(self) -> None:
        """The parameters were built to read the old key."""
        cross_sections = XsSetCrossSections(2, volume=VOLUME)
        refused(cross_sections, "key", "other")
        assert cross_sections.key == "xsset"
        assert cross_sections.depends_on == {"xsset"}
        assert "key='xsset'" in repr(cross_sections)

    def test_following_the_key_advice_reads_the_new_key(self) -> None:
        """Building with the advised argument gives the new key (rule 2)."""
        argument = refused(XsSetCrossSections(2), "key", "other")
        cross_sections = XsSetCrossSections(
            2, volume=VOLUME, **{argument: "other"}
        )
        assert cross_sections.key == "other"
        assert cross_sections.depends_on == {"other"}
        k, _ = cross_sections.evaluate({"other": xs_set()}).solve()
        assert k == pytest.approx(hand_built().evaluate({}).solve()[0])

    def test_new_names_are_refused(self) -> None:
        """The parameters were built to read the old names."""
        cross_sections = XsSetCrossSections(2, volume=VOLUME)
        names = cross_sections.names
        refused(cross_sections, "names", XsSetNames(removal="REM"))
        assert cross_sections.names is names
        k, _ = cross_sections.evaluate({"xsset": xs_set()}).solve()
        assert k == pytest.approx(hand_built().evaluate({}).solve()[0])

    def test_following_the_names_advice_reads_the_new_names(self) -> None:
        """Building with the advised argument gives the new names (rule 2)."""
        new = XsSetNames(removal="REM")
        argument = refused(XsSetCrossSections(2), "names", new)
        cross_sections = XsSetCrossSections(2, volume=VOLUME, **{argument: new})
        assert cross_sections.names is new
        renamed = xs_set(REM=np.array(REMOVAL))
        del renamed["XSRM"]
        k, _ = cross_sections.evaluate({"xsset": renamed}).solve()
        assert k == pytest.approx(hand_built().evaluate({}).solve()[0])

    def test_a_component_refuses_a_new_strategy(self) -> None:
        """XsSetComponent inherits PredictionComponent's refusal."""
        strategy = StubStrategy()
        component = XsSetComponent(strategy, predict=strategy)
        refused(component, "strategy", StubStrategy(outputs=("other",)))
        assert component.strategy is strategy
        assert component.provides == {"xsset"}

    def test_following_the_component_advice_takes_its_features(self) -> None:
        """Building with the advised argument gives the new strategy (rule 2)."""
        other = StubStrategy(outputs=("other",))
        strategy = StubStrategy()
        argument = refused(
            XsSetComponent(strategy, predict=strategy), "strategy", other
        )
        component = XsSetComponent(**{argument: other}, predict=other)
        assert component.strategy is other
        assert component.provides == {"other"}

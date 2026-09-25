"""Tests for running one component over a distribution.

Standard library only, like the adapter itself: nothing here imports numpy,
which is what keeps it usable from a core-only install.
"""

import pytest

from dt_tools import CollisionError, Component, Derived, Mapped, Twin


class Scale(Component):
    """One scattered input, one shared input, one output."""

    name = "scale"
    requires = {"x", "gain"}
    provides = {"y"}

    def execute(self, ctx):
        """Publish the scaled value."""
        ctx["y"] = ctx["x"] * ctx["gain"]


class Accumulate(Component):
    """State, advanced from a key read at finalize time."""

    name = "accumulate"
    requires = set()
    provides = {"total"}
    finalizes_from = {"x"}

    def __init__(self, start: float = 0.0) -> None:
        self._total = start

    def initialise(self, total: float) -> "Accumulate":
        """Commit a starting total, as a real component would."""
        self._total = total
        return self

    def execute(self, ctx):
        """Report the committed total."""
        ctx["total"] = self._total

    def finalize_step(self, ctx):
        """Advance it, once per step."""
        self._total += ctx["x"]


class Profile(Component):
    """A member publishing a short profile rather than a single number."""

    name = "profile"
    requires = {"x", "level"}
    provides = {"shape"}

    def execute(self, ctx):
        """Publish three points scaled by the shared level."""
        base = ctx["x"] * ctx["level"]
        ctx["shape"] = [base, 2.0 * base, 3.0 * base]


class TestFansOut:
    """One component becomes many, and their outputs come back together."""

    def test_it_runs_once_per_element(self) -> None:
        """Gathered in member order, under the prefixed key."""
        twin = Twin().add(
            Mapped(lambda index: Scale(), 3,
                   scatter={"x": "xs"}, prefix="each_")
        )
        context = twin.run({"xs": (1.0, 2.0, 3.0), "gain": 10.0})
        assert context["each_y"] == (10.0, 20.0, 30.0)

    def test_unscattered_keys_are_shared(self) -> None:
        """Only what is named in scatter varies; the rest is read as-is."""
        mapped = Mapped(lambda index: Scale(), 2, scatter={"x": "xs"})
        assert mapped.requires == {"xs", "gain"}

    def test_the_factory_is_given_the_index(self) -> None:
        """So members may differ even when these do not."""
        seen: list[int] = []

        def factory(index: int) -> Scale:
            seen.append(index)
            return Scale()

        Mapped(factory, 4, scatter={"x": "xs"})
        assert seen == [0, 1, 2, 3]

    def test_members_are_separate_objects(self) -> None:
        """Each gets its own state; one factory call per member."""
        mapped = Mapped(lambda index: Accumulate(), 3, scatter={"x": "xs"})
        assert len({id(member) for member in mapped.members}) == 3

    def test_members_are_exposed_for_initialisation(self) -> None:
        """A plain loop, rather than a hook nobody would remember."""
        mapped = Mapped(lambda index: Accumulate(), 2, scatter={"x": "xs"})
        for member, start in zip(mapped.members, (5.0, 7.0)):
            member.initialise(start)
        context = Twin().add(mapped).run({"xs": (0.0, 0.0)})
        assert context["total"] == (5.0, 7.0)


class TestContracts:
    """What the resolver is told, derived rather than declared."""

    def test_provides_is_prefixed(self) -> None:
        """Which is what lets two fidelities coexist."""
        mapped = Mapped(lambda index: Scale(), 2,
                        scatter={"x": "xs"}, prefix="pin_")
        assert mapped.provides == {"pin_y"}

    def test_finalize_reads_are_translated_too(self) -> None:
        """A component that reads its driver at finalize scatters on it."""
        mapped = Mapped(lambda index: Accumulate(), 2, scatter={"x": "xs"})
        assert mapped.finalizes_from == {"xs"}
        assert mapped.requires == set()

    def test_the_name_defaults_to_the_prefix_and_the_member(self) -> None:
        """Unique whenever the prefixes are, which they must already be."""
        mapped = Mapped(lambda index: Scale(), 2,
                        scatter={"x": "xs"}, prefix="pin_")
        assert mapped.name == "pin_scale"

    def test_the_name_falls_back_when_there_is_no_prefix(self) -> None:
        """So an ensemble is distinguishable from the component it maps."""
        mapped = Mapped(lambda index: Scale(), 2, scatter={"x": "xs"})
        assert mapped.name == "mapped:scale"

    def test_the_name_can_be_given(self) -> None:
        """For a plan that reads better under another one."""
        mapped = Mapped(lambda index: Scale(), 2,
                        scatter={"x": "xs"}, name="pins")
        assert mapped.name == "pins"

    def test_it_reprs_as_what_it_is(self) -> None:
        """Count and scatter, which is what distinguishes two of them."""
        mapped = Mapped(lambda index: Scale(), 3,
                        scatter={"x": "xs"}, prefix="pin_")
        assert repr(mapped) == (
            "Mapped(name='pin_scale', count=3, scatter={'x': 'xs'}, "
            "provides=['pin_y'])"
        )


class TestTheMemberView:
    """What a member sees of the shared context."""

    def test_a_member_sees_shared_and_scattered_keys(self) -> None:
        """Both, and its own writes, through the ordinary Mapping surface."""
        seen: list[tuple] = []

        class Nosy(Component):
            """Inspects the view it is handed."""

            name = "nosy"
            requires = {"x", "gain"}
            provides = {"y"}

            def execute(self, ctx):
                """Publish, then read back what is visible."""
                ctx["y"] = ctx["x"]
                seen.append(("gain" in ctx, ctx.get("missing", 7),
                             "y" in set(ctx), len(ctx) == len(set(ctx))))

        Twin().add(
            Mapped(lambda index: Nosy(), 2, scatter={"x": "xs"}, prefix="m_")
        ).run({"xs": (1.0, 2.0), "gain": 3.0})
        assert seen == [(True, 7, True, True)] * 2

    def test_a_member_can_read_back_its_own_write(self) -> None:
        """Some components publish an inventory and derive from it."""

        class TwoStep(Component):
            """Writes, then reads what it wrote."""

            name = "two_step"
            requires = {"x"}
            provides = {"y", "z"}

            def execute(self, ctx):
                """Second key from the first."""
                ctx["y"] = ctx["x"] * 2.0
                ctx["z"] = ctx["y"] + 1.0

        context = Twin().add(
            Mapped(lambda index: TwoStep(), 2, scatter={"x": "xs"}, prefix="m_")
        ).run({"xs": (1.0, 2.0)})
        assert context["m_z"] == (3.0, 5.0)


class TestState:
    """The two-phase contract composes over the members."""

    def test_execute_does_not_advance_anything(self) -> None:
        """Repeatable, which is what a Gauss-Seidel sweep needs."""
        mapped = Mapped(lambda index: Accumulate(), 2, scatter={"x": "xs"})
        twin = Twin().add(mapped)
        first = twin.run({"xs": (1.0, 2.0)})["total"]
        second = twin.run({"xs": (1.0, 2.0)})["total"]
        assert first == second == (0.0, 0.0)

    def test_finalize_advances_each_member_once(self) -> None:
        """And each from its own element of the distribution."""
        mapped = Mapped(lambda index: Accumulate(), 2, scatter={"x": "xs"})
        twin = Twin().add(mapped)
        twin.step({"xs": (1.0, 2.0)})
        twin.step({"xs": (1.0, 2.0)})
        assert twin.step({"xs": (1.0, 2.0)})["total"] == (2.0, 4.0)


class TestRefusals:
    """Everything it rejects, it rejects at construction where it can."""

    def test_a_count_below_one(self) -> None:
        """There is no ensemble of nothing."""
        with pytest.raises(ValueError, match="count must be >= 1"):
            Mapped(lambda index: Scale(), 0, scatter={"x": "xs"})

    def test_a_factory_that_is_not_callable(self) -> None:
        """The commonest slip: passing the component, not a factory."""
        with pytest.raises(TypeError, match="factory must be callable"):
            Mapped(Scale(), 2, scatter={"x": "xs"})

    def test_a_factory_that_returns_something_else(self) -> None:
        """Named with the index, so which call is obvious."""
        with pytest.raises(TypeError, match=r"factory\(0\) returned int"):
            Mapped(lambda index: 1, 2)

    def test_members_that_disagree_about_what_they_provide(self) -> None:
        """A gathered key has to come from every member."""

        class Other(Scale):
            """Provides something else."""

            provides = {"z"}

            def execute(self, ctx):
                """Publish under the other name."""
                ctx["z"] = 0.0

        def factory(index: int) -> Scale:
            return Scale() if index == 0 else Other()

        with pytest.raises(ValueError, match=r"member \[1\] provides"):
            Mapped(factory, 2, scatter={"x": "xs"})

    def test_scattering_a_key_nobody_reads(self) -> None:
        """A typo, and it names what the members do read."""
        with pytest.raises(ValueError, match="cannot scatter"):
            Mapped(lambda index: Scale(), 2, scatter={"power": "powers"})

    def test_a_count_that_is_not_an_integer(self) -> None:
        """Rather than an unhelpful one from range()."""
        with pytest.raises(TypeError, match="count must be an integer"):
            Mapped(lambda index: Scale(), 2.5, scatter={"x": "xs"})

    def test_members_that_provide_nothing(self) -> None:
        """There would be nothing to gather."""

        class Nothing(Component):
            """Reads and publishes nothing."""

            name = "nothing"
            requires = {"x"}
            provides: set = set()

            def execute(self, ctx):
                """Write nothing."""

        with pytest.raises(ValueError, match="provides nothing"):
            Mapped(lambda index: Nothing(), 2, scatter={"x": "xs"})

    def test_scattering_from_its_own_output(self) -> None:
        """Which would otherwise resolve as a cycle of one that does nothing."""
        with pytest.raises(ValueError, match="cannot depend on its own"):
            Mapped(lambda index: Scale(), 2,
                   scatter={"x": "pin_y"}, prefix="pin_")

    def test_a_mapping_where_a_distribution_was_meant(self) -> None:
        """It has a length, and would be indexed by key rather than position."""
        twin = Twin().add(Mapped(lambda index: Scale(), 3, scatter={"x": "xs"}))
        with pytest.raises(ValueError, match="indexed by position"):
            twin.run({"xs": {0: 1.0, 1: 2.0, 2: 3.0}, "gain": 1.0})

    def test_a_string_where_a_distribution_was_meant(self) -> None:
        """Which would otherwise scatter characters, silently."""
        twin = Twin().add(Mapped(lambda index: Scale(), 3, scatter={"x": "xs"}))
        with pytest.raises(ValueError, match="indexed by position"):
            twin.run({"xs": "abc", "gain": 1.0})

    def test_a_distribution_of_the_wrong_length(self) -> None:
        """Checked every step, since the length is data."""
        twin = Twin().add(Mapped(lambda index: Scale(), 3, scatter={"x": "xs"}))
        with pytest.raises(ValueError, match="holds 2 values but there are 3"):
            twin.run({"xs": (1.0, 2.0), "gain": 1.0})

    def test_a_scalar_where_a_distribution_was_meant(self) -> None:
        """Refused rather than broadcast: it cannot be seen in the output."""
        twin = Twin().add(Mapped(lambda index: Scale(), 2, scatter={"x": "xs"}))
        with pytest.raises(ValueError, match="is float, not a sequence"):
            twin.run({"xs": 1.0, "gain": 1.0})

    def test_a_member_that_leaves_a_provided_key_unset(self) -> None:
        """Which would otherwise gather a ragged tuple."""

        class Silent(Scale):
            """Declares y and does not write it."""

            def execute(self, ctx):
                """Write nothing."""

        twin = Twin().add(Mapped(lambda index: Silent(), 2, scatter={"x": "xs"}))
        with pytest.raises(KeyError, match="did not write it"):
            twin.run({"xs": (1.0, 2.0), "gain": 1.0})

    def test_a_member_cannot_write_at_finalize(self) -> None:
        """The view is read-only, exactly as the twin's own is."""

        class Writer(Accumulate):
            """Tries to publish from finalize_step."""

            def finalize_step(self, ctx):
                """Which is not allowed."""
                ctx["total"] = 1.0

        twin = Twin().add(Mapped(lambda index: Writer(), 2, scatter={"x": "xs"}))
        with pytest.raises(TypeError, match="read-only view"):
            twin.step({"xs": (1.0, 2.0)})


class TestErrorsNameTheMember:
    """With 114 of them, an unattributed traceback is no use."""

    def test_an_execute_failure_carries_the_index(self) -> None:
        """The original exception, with a note saying which member."""

        class Fragile(Scale):
            """Fails on the second member."""

            def execute(self, ctx):
                """Divide by the value it was given."""
                ctx["y"] = 1.0 / ctx["x"]

        twin = Twin().add(
            Mapped(lambda index: Fragile(), 3, scatter={"x": "xs"}, name="pins")
        )
        with pytest.raises(ZeroDivisionError) as caught:
            twin.run({"xs": (1.0, 0.0, 3.0), "gain": 1.0})
        assert any("pins: raised by member [1]" in note
                   for note in caught.value.__notes__)

    def test_a_finalize_failure_carries_the_index(self) -> None:
        """Same treatment on the other side of the step."""

        class Fragile(Accumulate):
            """Fails at finalize."""

            def finalize_step(self, ctx):
                """Raise rather than advance."""
                raise RuntimeError("no")

        twin = Twin().add(
            Mapped(lambda index: Fragile(), 2, scatter={"x": "xs"}, name="pins")
        )
        with pytest.raises(RuntimeError) as caught:
            twin.step({"xs": (1.0, 2.0)})
        assert any("pins: raised by member [0]" in note
                   for note in caught.value.__notes__)


class TestInATwin:
    """It is a component, and the resolver treats it as one."""

    def test_it_resolves_downstream_of_its_distribution(self) -> None:
        """The scatter key is an ordinary dependency."""
        twin = (
            Twin()
            .add(Mapped(lambda index: Scale(), 2,
                        scatter={"x": "xs"}, prefix="pin_"))
            .add(Derived("xs", lambda ctx: (ctx["p"], 2 * ctx["p"]),
                         requires={"p"}))
        )
        assert [step.name for step in twin.validate({"p": 1.0, "gain": 1.0})] == [
            "xs", "pin_scale"
        ]
        assert twin.run({"p": 2.0, "gain": 10.0})["pin_y"] == (20.0, 40.0)

    def test_two_fidelities_coexist_under_different_prefixes(self) -> None:
        """A shared solve in the loop, an ensemble beside it."""
        twin = (
            Twin()
            .add(Scale())
            .add(Mapped(lambda index: Scale(), 2,
                        scatter={"x": "xs"}, prefix="pin_"))
        )
        context = twin.run({"x": 1.0, "xs": (2.0, 3.0), "gain": 10.0})
        assert context["y"] == 10.0
        assert context["pin_y"] == (20.0, 30.0)

    def test_without_a_prefix_the_outputs_collide(self) -> None:
        """Caught by the resolver, which names the key and both components."""
        twin = (
            Twin()
            .add(Scale())
            .add(Mapped(lambda index: Scale(), 2, scatter={"x": "xs"}))
        )
        with pytest.raises(CollisionError, match="mapped:scale, scale"):
            twin.validate({"x": 1.0, "xs": (1.0, 2.0), "gain": 1.0})

    def test_a_gathered_key_reduces_through_derived(self) -> None:
        """Where the weighting is worth reading, rather than inside Mapped."""
        twin = (
            Twin()
            .add(Mapped(lambda index: Scale(), 3,
                        scatter={"x": "xs"}, prefix="pin_"))
            .add(Derived("mean_y", lambda ctx: sum(ctx["pin_y"]) / 3,
                         requires={"pin_y"}))
        )
        context = twin.run({"xs": (1.0, 2.0, 3.0), "gain": 2.0})
        assert context["mean_y"] == pytest.approx(4.0)

    def test_gathered_profiles_converge_inside_a_cycle(self) -> None:
        """The gather is a tuple of lists, and it is a feedback key.

        Scored element by element, so the group converges on its
        tolerances rather than on the gather comparing exactly equal.
        """
        twin = (
            Twin(max_iterations=50)
            .add(Mapped(lambda index: Profile(), 2,
                        scatter={"x": "xs"}, prefix="pin_"))
            .add(Derived(
                "level",
                lambda ctx: 1.0 + 0.01 * sum(
                    sum(profile) for profile in ctx["pin_shape"]
                ),
                requires={"pin_shape"},
            ))
        )
        context = twin.run({"xs": (1.0, 2.0), "level": 1.0, "pin_shape": ()})
        # level = 1 + 0.01 * 6 * level * (1 + 2), so level = 1 / 0.82.
        assert context["level"] == pytest.approx(1.0 / 0.82)
        assert context["pin_shape"][0][2] == pytest.approx(3.0 / 0.82)

    def test_a_scattered_finalize_read_makes_no_edge(self) -> None:
        """So an ensemble of chains stays out of the cycle, as one does.

        And it has to *run*: a finalize read creates no edge, so the key it
        scatters from is produced after this component, and fetching it any
        earlier than finalize breaks the case the declaration exists for.
        """
        mapped = Mapped(lambda index: Accumulate(), 2,
                        scatter={"x": "xs"}, prefix="each_")
        twin = (
            Twin()
            .add(mapped)
            .add(Derived("xs", lambda ctx: (ctx["each_total"][0] + 1.0, 1.0),
                         requires={"each_total"}))
        )
        assert [step.name for step in twin.validate()] == ["each_accumulate", "xs"]
        twin.step({})
        twin.step({})
        assert twin.step({})["each_total"] == (3.0, 2.0)

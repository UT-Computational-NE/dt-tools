"""Tests for the components that move values around.

Standard library only, like the components themselves: nothing here imports
numpy, which is what keeps them usable from a core-only install.
"""

import pytest

from dt_tools import Component, Derived, Rename, Twin
from dt_tools.core.resolve import MissingKeysError


class TestDerivedComputes:
    """The common case: one key from one function."""

    def test_it_publishes_what_the_function_returns(self) -> None:
        """Which is the whole point of it."""
        component = Derived(
            "watts", lambda ctx: 1.1e6 * ctx["fraction"], requires={"fraction"}
        )
        context = Twin().add(component).run({"fraction": 0.5})
        assert context["watts"] == pytest.approx(5.5e5)

    def test_wiring_comes_from_the_declaration(self) -> None:
        """Declared, because a callable's reads cannot be recovered."""
        component = Derived("y", lambda ctx: ctx["a"] + ctx["b"], requires=("a", "b"))
        assert component.requires == {"a", "b"}
        assert component.provides == {"y"}

    def test_the_name_defaults_to_the_keys(self) -> None:
        """A plan reads as what each step produces."""
        assert Derived("y", lambda ctx: 1.0).name == "y"
        assert Derived({"y": lambda c: 1, "x": lambda c: 2}).name == "y+x"
        assert Derived("y", lambda ctx: 1.0, name="scale").name == "scale"

    def test_a_function_per_key(self) -> None:
        """Names in one place, rather than restated in a returned dict."""
        component = Derived(
            {
                "doubled": lambda ctx: ctx["x"] * 2,
                "halved": lambda ctx: ctx["x"] / 2,
            },
            requires={"x"},
        )
        assert component.provides == {"doubled", "halved"}
        context = Twin().add(component).run({"x": 8.0})
        assert (context["doubled"], context["halved"]) == (16.0, 4.0)

    def test_one_function_for_several_keys(self) -> None:
        """Worth it when the keys share the work."""
        calls = []

        def summarise(ctx):
            """One pass over the profile, two numbers out."""
            calls.append(1)
            return {"mean": sum(ctx["p"]) / len(ctx["p"]), "peak": max(ctx["p"])}

        component = Derived(("mean", "peak"), summarise, requires={"p"})
        context = Twin().add(component).run({"p": [1.0, 5.0, 3.0]})
        assert (context["mean"], context["peak"]) == (3.0, 5.0)
        assert len(calls) == 1

    def test_a_missing_key_from_a_shared_function_is_caught(self) -> None:
        """Otherwise a provided key is unset and fails somewhere unrelated."""
        component = Derived(
            ("mean", "peak"), lambda ctx: {"mean": 1.0}, requires=set()
        )
        with pytest.raises(KeyError, match="peak"):
            Twin().add(component).run({})

    def test_it_is_repeatable(self) -> None:
        """Nothing to advance, so a coupled group may call it freely."""
        component = Derived("y", lambda ctx: ctx["x"] * 2, requires={"x"})
        context = {"x": 3}
        component.execute(context)
        first = context["y"]
        component.execute(context)
        assert context["y"] == first


class TestDerivedRefusals:
    """What it will not let a model do."""

    def test_a_function_is_required(self) -> None:
        """A key with nothing to compute it is a typo."""
        with pytest.raises(TypeError, match="no function"):
            Derived("y")

    def test_two_ways_of_giving_the_function_is_rejected(self) -> None:
        """Which one wins would be a guess."""
        with pytest.raises(TypeError, match="not both"):
            Derived({"y": lambda ctx: 1.0}, lambda ctx: 2.0)

    def test_something_that_is_not_callable_is_rejected(self) -> None:
        """At construction, naming the key."""
        with pytest.raises(TypeError, match="'y'"):
            Derived({"y": 3.0})

    def test_providing_what_it_requires_is_rejected(self) -> None:
        """A component cannot depend on its own output."""
        with pytest.raises(ValueError, match="cannot depend on its own"):
            Derived("y", lambda ctx: ctx["y"], requires={"y"})

    def test_no_keys_is_rejected(self) -> None:
        """A component that provides nothing cannot be ordered."""
        with pytest.raises(ValueError, match="empty"):
            Derived([], lambda ctx: 1.0)

    def test_a_repeated_key_is_rejected(self) -> None:
        """It would be written twice and mean one thing."""
        with pytest.raises(ValueError, match="repeats"):
            Derived(("y", "y"), lambda ctx: {"y": 1.0})

    def test_an_undeclared_read_still_fails_at_resolve(self) -> None:
        """The declaration is what the resolver checks, so it must be true."""
        component = Derived("y", lambda ctx: ctx["missing"], requires={"a"})
        with pytest.raises(MissingKeysError):
            Twin().add(component).validate({})


class TestRename:
    """Republishing a key under the names a model wants."""

    def test_it_copies_the_value(self) -> None:
        """Unchanged: a conversion is not a rename."""
        context = Twin().add(Rename({"n_xe135": "Xe-135 ND"})).run(
            {"n_xe135": 2.6e14}
        )
        assert context["Xe-135 ND"] == 2.6e14

    def test_wiring_comes_from_the_mapping(self) -> None:
        """Nothing to declare: the sources are the mapping."""
        component = Rename({"a": "b", "c": ("d", "e")})
        assert component.requires == {"a", "c"}
        assert component.provides == {"b", "d", "e"}

    def test_one_source_can_drive_several_names(self) -> None:
        """One knob, four inputs of the same trained model."""
        component = Rename({"bank": ("rod_TR", "rod_RR", "rod_S1", "rod_S2")})
        context = Twin().add(component).run({"bank": 500.0})
        assert [context[f"rod_{r}"] for r in ("TR", "RR", "S1", "S2")] == [
            500.0
        ] * 4

    def test_the_name_defaults_to_the_targets(self) -> None:
        """Two of them in one twin must not collide.

        A component name has to be unique, and the resolver drops the
        second of two that share one -- silently, since it has no name of
        its own to complain about.  Naming a Rename after what it writes
        cannot collide, because two components cannot provide one key.
        """
        assert Rename({"a": "p"}).name == "rename:p"
        assert Rename({"a": ("p", "q")}).name == "rename:p+q"
        assert Rename({"a": "p"}, name="inputs").name == "inputs"

    def test_two_of_them_survive_in_one_twin(self) -> None:
        """The failure this defaults against: one silently disappearing."""

        class Sink(Component):
            """Needs what both of them republish."""

            name = "sink"
            requires = {"p", "q"}
            provides = {"done"}

            def execute(self, ctx):
                """Prove both arrived."""
                ctx["done"] = ctx["p"] + ctx["q"]

        twin = (
            Twin().add(Rename({"a": "p"})).add(Rename({"b": "q"})).add(Sink())
        )
        assert len(twin.validate({"a": 1.0, "b": 2.0})) == 3
        assert twin.run({"a": 1.0, "b": 2.0})["done"] == 3.0

    def test_a_renamed_value_is_the_same_object(self) -> None:
        """Not a copy: worth knowing before mutating one in place."""
        profile = [1.0, 2.0]
        context = Twin().add(Rename({"p": ("a", "b")})).run({"p": profile})
        assert context["a"] is profile and context["b"] is profile

    def test_renaming_nothing_is_rejected(self) -> None:
        """An empty mapping is a mistake, not a no-op."""
        with pytest.raises(ValueError, match="no keys"):
            Rename({})

    def test_two_sources_to_one_name_is_rejected(self) -> None:
        """The winner would depend on the order of the mapping."""
        with pytest.raises(ValueError, match="two sources"):
            Rename({"a": "x", "b": "x"})

    def test_a_key_that_is_both_source_and_target_is_rejected(self) -> None:
        """a -> b and b -> c is order-dependent, so it is not allowed."""
        with pytest.raises(ValueError, match="both renamed"):
            Rename({"a": "b", "b": "c"})


class TestInATwin:
    """Adapters are components, and the resolver treats them as such."""

    def test_they_are_ordered_by_their_declarations(self) -> None:
        """Rename feeds Derived feeds a component, without being told."""

        class Consumer(Component):
            """Reads what the adapters produced."""

            name = "consumer"
            requires = {"watts"}
            provides = {"answer"}

            def execute(self, ctx):
                """Publish what it was given."""
                ctx["answer"] = ctx["watts"]

        twin = (
            Twin()
            .add(Consumer())
            .add(Derived("watts", lambda ctx: 1.1e6 * ctx["p"], requires={"p"}))
            .add(Rename({"power_fraction": "p"}))
        )
        assert [step.name for step in twin.validate({"power_fraction": 1.0})] == [
            "rename:p", "watts", "consumer"
        ]
        assert twin.run({"power_fraction": 0.5})["answer"] == pytest.approx(5.5e5)

    def test_an_adapter_can_close_a_loop(self) -> None:
        """Nothing special: it iterates like any other component."""

        class Halve(Component):
            """Feeds back what the adapter produced."""

            name = "halve"
            requires = {"doubled"}
            provides = {"x"}

            def execute(self, ctx):
                """Move x toward its fixed point."""
                ctx["x"] = 0.5 * ctx["doubled"] * 0.5

        twin = (
            Twin()
            .add(Halve())
            .add(Derived("doubled", lambda ctx: 2.0 * ctx["x"], requires={"x"}))
        )
        context = twin.run({"x": 1.0, "doubled": 2.0})
        assert context["x"] == pytest.approx(0.0, abs=1e-6)

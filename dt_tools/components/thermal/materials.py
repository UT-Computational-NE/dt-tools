"""Materials and the radial stack they are arranged into."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from dt_tools.components.thermal.properties import (
    Function,
    PropertyLike,
    as_property,
)
from dt_tools.core.checkpoint import Checkpointable, _Fixed, _fixed_error

__all__ = ["Gap", "Layer", "Material"]

#: What else a new material needs, after a refused field.
_NEW_PIN = ", and a new pin from it"

#: How a scaled heat capacity is rebuilt: through the material.
_FROM_DENSITY = ", through from_density" + _NEW_PIN


class _Scaled(Checkpointable):  # pylint: disable=too-few-public-methods
    """A property times a constant, as a callable a checkpoint can store.

    Fixed once built, like the properties: a pin finds its band from it.
    :meth:`Material.from_density` is how a user builds one, so the refusal
    advises a new material from it, with the density or specific heat.
    """

    factor = _Fixed(
        "The constant.", argument="density", build="Material", then=_FROM_DENSITY
    )
    prop = _Fixed(
        "The property it multiplies.",
        argument="specific_heat",
        build="Material",
        then=_FROM_DENSITY,
    )

    def __init__(self, factor: float, prop: PropertyLike) -> None:
        self._factor = float(factor)
        self._prop = as_property(prop)

    def __call__(self, temperature: Any) -> Any:
        """The scaled value at *temperature*."""
        return self._factor * self._prop(temperature)

    def __repr__(self) -> str:
        """Return a string representation."""
        return f"{self._factor:g} * {self._prop!r}"


@dataclass
class Material:
    """Thermal properties of one solid region.

    Both properties are normalised to :class:`Property` on construction, so
    they may be given as numbers, polynomial coefficient sequences or
    callables and will be objects afterwards.

    A material is fixed once built: a pin finds its property band from
    the correlations when it is built, so a new value would not reach it.
    Build a new material, and a new pin from it.

    Attributes:
        name: Identifier, used in error messages.
        conductivity: Thermal conductivity, W/m/K.
        heat_capacity: *Volumetric* heat capacity, J/m^3/K -- that is,
            density times specific heat.  Use :meth:`from_density` when the
            two are known separately.
    """

    name: str
    conductivity: PropertyLike
    heat_capacity: PropertyLike

    def __post_init__(self) -> None:
        """Normalise the property specifications.

        Raises:
            TypeError: If either property is not a recognised form.
            ValueError: If a polynomial has no coefficients.
        """
        for attribute in ("conductivity", "heat_capacity"):
            try:
                setattr(self, attribute, as_property(getattr(self, attribute)))
            except (TypeError, ValueError) as exc:
                raise type(exc)(
                    f"{self.name!r}: {attribute} is invalid: {exc}"
                ) from None
        object.__setattr__(self, "_built", True)

    def __setattr__(self, name: str, value: Any) -> None:
        """Set a field while the material is built, and refuse after.

        Raises:
            AttributeError: For a field, once the material is built.
        """
        self._refuse_a_built_field(name)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Refuse a field, as for a reassignment.

        Raises:
            AttributeError: For a field, once the material is built.
        """
        self._refuse_a_built_field(name)
        object.__delattr__(self, name)

    def _refuse_a_built_field(self, name: str) -> None:
        """Raise if *name* is a field, or the lock, and the material is built."""
        if not self.__dict__.get("_built", False):
            return
        if name == "_built":
            raise AttributeError(
                f"{type(self).__name__}._built marks the material as built, "
                "so it can't be changed. Build a new "
                f"{type(self).__name__} with the values you want."
            )
        if name in {field.name for field in fields(self)}:
            raise _fixed_error(self, name, then=_NEW_PIN)

    @classmethod
    def from_density(
        cls,
        name: str,
        conductivity: PropertyLike,
        density: float,
        specific_heat: PropertyLike,
    ) -> "Material":
        """Build a material from density and specific heat separately.

        Properties are usually published that way, while the conduction
        equation wants their product.

        Args:
            name: Identifier.
            conductivity: Thermal conductivity, W/m/K.
            density: Mass density, kg/m^3.  Taken as constant.
            specific_heat: Specific heat, J/kg/K.

        Returns:
            A material whose ``heat_capacity`` is ``density * specific_heat``.

        Raises:
            ValueError: If *density* is not positive.
        """
        if density <= 0:
            raise ValueError(f"{name!r}: density must be > 0, got {density}")
        return cls(
            name=name,
            conductivity=conductivity,
            heat_capacity=Function(_Scaled(density, specific_heat)),
        )


@dataclass(frozen=True)
class Layer:
    """A meshed solid annulus of the pin.

    Attributes:
        material: Its thermal properties.
        thickness: Radial extent, m.
        cells: Number of equal-width finite-volume cells.
        generates_heat: Whether fission power is deposited here.  The pin's
            volumetric source is the pin power divided by the total volume
            of all heat-generating layers.
    """

    material: Material
    thickness: float
    cells: int = 10
    generates_heat: bool = False


@dataclass(frozen=True)
class Gap:
    """An unmeshed annulus represented by a contact conductance.

    A helium gap is thin, has negligible heat capacity, and carries a
    temperature drop out of all proportion to its thickness -- in a TRIGA
    element at 100 kW, 128 K/mm against 1.3 for the clad and 0.6 for the
    fuel.  Modelling it as a resistance rather than a meshed region puts that
    resistance where it belongs without spending cells on 63 um of helium.

    The gap occupies radial space, so it displaces the layers outside it,
    but it stores no energy and its own conduction is not resolved.

    Attributes:
        thickness: Radial extent, m.
        conductance: Heat transfer coefficient across the gap, W/m^2/K.
            Applied at the mean of the two gap radii, so that the heat
            leaving the inner surface equals the heat entering the outer one.
    """

    thickness: float
    conductance: float

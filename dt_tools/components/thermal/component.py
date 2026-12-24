"""The dt_tools component wrapping a fuel pin."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Mapping

from dt_tools.components.thermal.pin import FuelPin, _is_bool, _not_a_number
from dt_tools.core.checkpoint import _Fixed
from dt_tools.core.component import Component

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = ["FuelTemperature", "SurfaceHTC"]

#: The pin's settings a solve reads, besides its coolant temperature.  The
#: same names as ``FuelPin.configuration_attrs``, which a test checks.
_PIN_SETTINGS = ("surface_htc", "pin_count", "atol", "rtol", "max_iterations")


def _number(ctx: Mapping[str, Any], key: str, quantity: str,
            unit: str) -> float:
    """The number in the context under *key*, refusing a bool (rule 4).

    Args:
        ctx: The context.
        key: The key to read.
        quantity: What the number is, for the advice.
        unit: The unit it is read in, for the advice.

    Raises:
        TypeError: If the value is a bool.
    """
    value = ctx[key]
    if _is_bool(value):
        raise _not_a_number(
            value, f"the value under {key!r}",
            f"Publish {quantity} under {key!r} as a number, in {unit}.",
        )
    return float(value)


class SurfaceHTC(Component):
    """The clad-surface heat transfer coefficient, as a context key.

    Where the film is set by natural circulation, that circulation is
    driven by the *core* -- so the coefficient is a property of the coolant
    channel, not of any one pin.  Deriving it here and
    publishing it means a pin is handed the number rather than a power to
    re-derive it from, which is the difference between an ensemble member
    having its own film and sharing the core's.

    It also makes the coefficient ordinary: reportable, plottable, and read
    straight from shared context by every member of a
    :class:`~dt_tools.core.adapters.Mapped` ensemble, since only scattered
    keys vary.

    Example:
        >>> from dt_tools.components import SurfaceHTC
        >>> twin.add(SurfaceHTC(lambda power: 770.0 + 2.5e-4 * power))

    Args:
        correlation: Callable of the total core power in W, returning the
            coefficient in W/m^2/K.
        power_key: Context key holding the total core power, W.
        htc_key: Context key the coefficient is published under.

    Raises:
        TypeError: If *correlation* is not callable.
    """

    configuration_attrs = ("correlation", "power_key", "htc_key")

    def __init__(
        self,
        correlation: Callable[[float], float],
        *,
        power_key: str = "power",
        htc_key: str = "surface_htc",
    ) -> None:
        if not callable(correlation):
            raise TypeError(
                f"correlation must be callable, got {type(correlation).__name__}"
            )
        self.correlation = correlation
        self.power_key = power_key
        self.htc_key = htc_key

    @property
    def name(self) -> str:
        """Named for the key it publishes, so two of them can coexist."""
        return self.htc_key

    @property
    def requires(self) -> set[str]:
        """The core power the correlation is evaluated at."""
        return {self.power_key}

    @property
    def provides(self) -> set[str]:
        """The coefficient."""
        return {self.htc_key}

    def execute(self, ctx: Any) -> None:
        """Evaluate the correlation at this step's core power.

        Raises:
            TypeError: If the core power is a bool.
            ValueError: If the correlation returns a coefficient that is not
                positive, which would make the film a source rather than a
                sink.
        """
        power = _number(ctx, self.power_key, "the total core power", "W")
        value = float(self.correlation(power))
        if value <= 0:
            raise ValueError(
                f"{self.name} correlation returned {value} W/m^2/K at "
                f"{power} W; it must be > 0"
            )
        ctx[self.htc_key] = value


class FuelTemperature(Component):  # pylint: disable=too-many-instance-attributes
    """Pin temperatures for the rest of the twin, from the power it sees.

    Publishes the reductions a reactor model actually consumes -- an
    average fuel temperature for the reactivity feedback, a centreline
    temperature for the safety limit, a clad surface temperature for the
    thermal-hydraulics -- and keeps the radial profile private, in the
    component, as the state it carries between steps.

    Two modes.  In the default transient mode each step is one
    implicit-Euler step from the committed profile, so the pin has thermal
    inertia and lags a power change.  With ``steady_state=True`` every step
    solves the steady problem instead, which is what a slow manoeuvre or an
    initialisation wants.

    The two-phase split works as it does for any stateful component:
    ``execute`` solves from the *committed* profile and writes its outputs
    without touching that profile, so repeating a Gauss-Seidel sweep at the
    same power gives the same answer; ``finalize_step`` commits.  The solve
    is cached on the inputs it was called with -- the power, the surface
    coefficient, the step size, the coolant temperature, and the pin's
    ``surface_htc``, ``pin_count``, ``atol``, ``rtol`` and
    ``max_iterations`` -- so the commit reuses the last sweep's work rather
    than repeating it, and a cache miss merely costs a re-solve rather than
    giving a wrong answer.  A callable ``surface_htc`` is keyed by identity,
    so a change to state inside it between two sweeps of one step is not
    seen: set a new callable on the pin instead.

    Example:
        >>> from dt_tools.components import FuelTemperature
        >>> fuel = FuelTemperature(pin).initialise(power=1.0e5)
        >>> twin.add(fuel)

    Args:
        pin: The meshed pin to solve.
        steady_state: Solve the steady problem each step instead of
            marching in time.
        power_key: Context key holding the power heating this pin, W.
        htc_key: Context key holding the clad-surface heat transfer
            coefficient, W/m^2/K, as published by :class:`SurfaceHTC`.
            None leaves the pin to resolve its own, which is right whenever
            it stands for the whole core.  An ensemble scattered over
            per-pin powers must set this: the pins share a coolant channel,
            so the film is the core's, not each pin's.
        dt_key: Context key holding the step size, s.  Unused when
            *steady_state*.
        prefix: Prepended to every published key, to disambiguate more than
            one pin in a model.
        profile_key: Publish the whole radial profile under this key as
            well.  None keeps it private.
        coolant_key: Context key holding the bulk coolant temperature, K.
            None keeps the pin's construction value.  Given, the profile is
            solved against and its reductions read against that value each
            step, so a pool that warms through a day is the sink the fuel
            sees rather than the one it was built with.

    Raises:
        ValueError: If no layer of *pin* generates heat, so that there is no
            fuel temperature to report.
    """

    state_attrs = ("_temperature",)
    configuration_attrs = (
        "steady_state", "power_key", "htc_key", "dt_key", "prefix",
        "profile_key", "coolant_key",
    )

    pin = _Fixed("The meshed pin to solve.")

    def __init__(  # pylint: disable=too-many-arguments
        self,
        pin: FuelPin,
        *,
        steady_state: bool = False,
        power_key: str = "power",
        htc_key: str | None = None,
        dt_key: str = "dt",
        prefix: str = "",
        profile_key: str | None = None,
        coolant_key: str | None = None,
    ) -> None:
        self._pin = pin
        self.steady_state = bool(steady_state)
        self.power_key = power_key
        self.htc_key = htc_key
        self.dt_key = dt_key
        self.prefix = prefix
        self.profile_key = profile_key
        self.coolant_key = coolant_key
        self._temperature = np.full(pin.cells, pin.coolant_temperature)
        self._cache_key: tuple[Any, ...] | None = None
        self._cache: np.ndarray | None = None

        if not pin.heated_layer_names:
            raise ValueError(
                "this pin has no heat-generating layer, so there is no fuel "
                "temperature to report; mark one Layer generates_heat=True"
            )

    # -- Component contract ------------------------------------------

    @property
    def name(self) -> str:
        """Component name, prefixed if the model holds more than one pin."""
        return f"{self.prefix}fuel_temperature"

    @property
    def requires(self) -> set[str]:
        """The power, and the step size unless solving steady state."""
        keys = {self.power_key}
        if self.htc_key is not None:
            keys.add(self.htc_key)
        if self.coolant_key is not None:
            keys.add(self.coolant_key)
        if not self.steady_state:
            keys.add(self.dt_key)
        return keys

    @property
    def provides(self) -> set[str]:
        """The published reductions, and the profile if asked for."""
        keys = {
            f"{self.prefix}{suffix}"
            for suffix in (
                "fuel_temp",
                "fuel_centreline_temp",
                "fuel_surface_temp",
                "clad_temp",
                "clad_surface_temp",
            )
        }
        if self.profile_key is not None:
            keys.add(self.profile_key)
        return keys

    def execute(self, ctx: Any) -> None:
        """Solve for this step's profile and publish its reductions.

        Reads the committed profile without changing it, so a repeated
        sweep at the same power returns the same temperatures.

        Raises:
            TypeError: If a number it reads from the context -- the power,
                the coefficient, the step size or the coolant temperature --
                is a bool.  The pin's coolant temperature is then unchanged.
        """
        # A trial solve.  A coupled group may hand this sweep a power its
        # next sweep will retract, so the profile is published as it comes
        # and judged only once the step has converged, in finalize_step.
        temperature = self._solve(ctx, strict=False)
        self._publish(ctx, temperature)

    def finalize_step(self, ctx: Mapping[str, Any]) -> None:
        """Commit the converged profile as the state for the next step.

        Raises:
            TypeError: If a number it reads from the context is a bool, as
                in :meth:`execute`.
            ThermalConvergenceError: If the committed solve does not
                converge.
            ValueError: If the converged profile puts a property correlation
                outside its valid range.  Both raised here and not in
                :meth:`execute`, so that a trial iterate that strays or
                stalls and is pulled back costs nothing, while a committed
                profile that is outside the fit or unsettled is refused.
        """
        # Strict: the committed solve must converge and must lie inside the
        # correlations' range.  The trial solves this step were neither.
        self._cache_key = None
        self._cache = None
        temperature = self._solve(ctx, strict=True)
        self._temperature = temperature
        # Cleared again so the next step cannot reuse this one's result
        # even if its inputs happen to repeat: the committed profile has
        # moved, and it is not part of the key.
        self._cache_key = None
        self._cache = None

    # -- Solving ------------------------------------------------------

    def _solve(self, ctx: Mapping[str, Any], *,
               strict: bool = True) -> np.ndarray:
        """Solve, reusing the last identical call within this step.

        Args:
            ctx: The context, for the power, the coefficient, the step
                size and the coolant temperature.
            strict: Passed to :meth:`FuelPin.solve`.  The cache does not
                key on it: a converged profile is the same profile either
                way, and an unconverged trial cached non-strict is re-solved
                strict at commit because finalize_step clears the cache
                first.

        Raises:
            TypeError: If the power, the coefficient, the step size or the
                coolant temperature is a bool.  Each is read before the pin
                is changed, so a refused coolant leaves the pin as it was.
        """
        power = self._power(ctx)
        surface_htc = self._coefficient(ctx)
        dt = (None if self.steady_state
              else _number(ctx, self.dt_key, "the step size", "s"))
        coolant = (None if self.coolant_key is None
                   else _number(ctx, self.coolant_key,
                                "the bulk coolant temperature", "K"))
        if coolant is not None:
            # The sink the profile is solved against and the reductions are
            # read against.  Set before the solve, and read back below.
            self.pin.coolant_temperature = coolant
        # Compared by their bits, so -0.0 is not 0.0.  The coolant is the
        # pin's, which is what the solve reads, whether it came from the
        # context or a caller set it on the pin.  So are the other
        # settings, which a caller may set between two sweeps.
        settings = tuple(
            _setting(getattr(self.pin, name)) for name in _PIN_SETTINGS
        )
        key = None if None in settings else (
            power.hex(),
            None if surface_htc is None else surface_htc.hex(),
            None if dt is None else dt.hex(),
            float(self.pin.coolant_temperature).hex(),
        ) + settings
        if key is None or self._cache_key != key or self._cache is None:
            if self.steady_state:
                result = self.pin.solve(
                    power, guess=self._temperature, surface_htc=surface_htc,
                    strict=strict,
                )
            else:
                result = self.pin.solve(
                    power, self._temperature, dt, surface_htc=surface_htc,
                    strict=strict,
                )
            self._cache_key = key
            self._cache = result
        return self._cache

    def _coefficient(self, ctx: Mapping[str, Any]) -> float | None:
        """This step's heat transfer coefficient.

        None lets the pin resolve its own.

        Raises:
            TypeError: If the coefficient is a bool.
        """
        if self.htc_key is None:
            return None
        return _number(ctx, self.htc_key,
                       "the surface heat transfer coefficient", "W/m^2/K")

    def _power(self, ctx: Mapping[str, Any]) -> float:
        """This step's total power.

        Raises:
            TypeError: If the power is a bool.
        """
        return _number(ctx, self.power_key, "the total power", "W")

    def _publish(self, ctx: Any, temperature: np.ndarray) -> None:
        """Write the reductions into the context."""
        pin = self.pin
        heated = pin.heated
        ctx[f"{self.prefix}fuel_temp"] = pin.average(
            temperature, heated_only=True
        )
        ctx[f"{self.prefix}fuel_centreline_temp"] = float(temperature.max())
        ctx[f"{self.prefix}fuel_surface_temp"] = float(
            temperature[np.flatnonzero(heated)[-1]]
        )
        ctx[f"{self.prefix}clad_temp"] = pin.average(
            temperature, pin.layer_names[-1]
        )
        ctx[f"{self.prefix}clad_surface_temp"] = pin.wall_temperature(
            temperature,
            self._power(ctx),
            surface_htc=self._coefficient(ctx),
        )
        if self.profile_key is not None:
            ctx[self.profile_key] = temperature.copy()

    # -- State --------------------------------------------------------

    @property
    def profile(self) -> np.ndarray:
        """A copy of the committed radial profile, K."""
        return self._temperature.copy()

    def initialise(
        self, power: float, surface_htc: float | None = None
    ) -> "FuelTemperature":
        """Commit the steady-state profile at *power*.

        A twin started from a uniform coolant temperature spends its first
        seconds heating up, and that transient swamps whatever is being
        studied.  Starting from the steady state at the initial power avoids
        it.

        Args:
            power: Total power to equilibrate against, W.
            surface_htc: Clad-surface heat transfer coefficient, W/m^2/K.
                None lets the pin resolve its own; a member of an ensemble
                passes the core's, matching what its ``htc_key`` will carry.
                Getting this wrong starts the pin at the wrong temperature
                and the transient then has to walk it back.

        Returns:
            Self, for chaining.
        """
        self._temperature = self.pin.solve(
            power, guess=self._temperature, surface_htc=surface_htc
        )
        self._cache_key = None
        self._cache = None
        return self

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Put back a saved profile, through :meth:`set_profile`."""
        super().load_state_dict(state)
        self.set_profile(self._temperature)

    def set_profile(self, temperature: Sequence[float]) -> "FuelTemperature":
        """Replace the committed profile, for a restart.

        Args:
            temperature: One entry per mesh cell, K.

        Returns:
            Self, for chaining.

        Raises:
            ValueError: If the length does not match the mesh.
        """
        values = np.asarray(temperature, dtype=float).ravel()
        if values.size != self.pin.cells:
            raise ValueError(
                f"profile has {values.size} entries but the mesh has "
                f"{self.pin.cells} cells"
            )
        self._temperature = values.copy()
        self._cache_key = None
        self._cache = None
        return self


class _Identity:  # pylint: disable=too-few-public-methods
    """An object as a cache key holds it, equal to the very same one only."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Identity) and other.value is self.value


def _setting(value: Any) -> Any:
    """A pin setting as the cache's key holds it.

    A callable, such as a ``surface_htc`` correlation, by identity, so a new
    one is a change even when it says it equals the old.  A number by its
    type, dtype, shape and bits, so ``-0.0`` is not ``0.0`` and ``100.0`` is
    not ``100``.

    None when the value has no plain array form, so it is solved every
    time: numpy refuses it, or it is of object dtype, whose bytes are a
    pointer.
    """
    if callable(value):
        return _Identity(value)
    # numpy calls the value's own __array__, which may raise anything.
    try:
        array = np.asarray(value)
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    if array.dtype.hasobject:
        return None
    return type(value), array.dtype.str, array.shape, array.tobytes()

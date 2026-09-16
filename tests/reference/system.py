"""System-level closed forms: verifying through the Twin, not just a call.

Every benchmark elsewhere in this package checks one component against its
own closed form.  This module backs the benchmarks that instead run a
:class:`~dt_tools.core.twin.Twin` -- so what is being verified includes the
graph resolution, the coupled-group iteration and (for the thermal loop) the
acceleration, not only the physics underneath them.

Three things live here:

* :class:`Leg`, the affine component the two-leg loop is built from, plus
  builders that wire it into a twin with Anderson acceleration or a
  multi-rate schedule.
* The closed-loop thermal steady state, found by bisection on the fuel
  pin's own steady solve -- independent of the Twin entirely, so it is a
  benchmark for the coupled loop rather than a second copy of it.
* :func:`gauss_seidel_predicted_sweeps`, the plain-iteration sweep count a
  contraction of known rate implies, for comparison against Anderson.

Nothing here may import matplotlib or pytest.
"""

from __future__ import annotations

import math

from dt_tools import Component, Twin
from dt_tools.components import (
    FuelTemperature,
    KineticsParameters,
    PointKinetics,
    ReactivityFeedback,
    ReactivitySum,
    U235_THERMAL_6GROUP,
    triga_pin,
)

from tests.reference.affine import GAIN_A, GAIN_B, SHIFT_C, SHIFT_D
from tests.reference.kinetics import BETA, GENERATION

__all__ = [
    "Leg",
    "THERMAL_ALPHA",
    "THERMAL_POWER_REF",
    "THERMAL_REFERENCE_TEMP",
    "fuel_temperature_at",
    "gauss_seidel_predicted_sweeps",
    "multirate_two_leg_twin",
    "thermal_loop_twin",
    "thermal_steady_power",
    "two_leg_twin",
]


# -- The two-leg loop, as components rather than a closed-form recursion ---


class Leg(Component):
    """``out = gain * inp + shift``, one side of a two-component loop.

    Identical in behaviour to the ``Leg`` in ``test_verification.py``, with
    one addition: it counts its own calls in :attr:`calls`, which is how a
    test recovers the number of sweeps a coupled group actually took
    without the twin exposing an iteration count of its own.
    """

    def __init__(self, name: str, inp: str, out: str, gain: float,
                shift: float) -> None:
        self._name, self.inp, self.out = name, inp, out
        self.gain, self.shift = float(gain), float(shift)
        self.calls = 0

    @property
    def name(self) -> str:
        """Component name."""
        return self._name

    @property
    def requires(self) -> set:
        """The key it reads."""
        return {self.inp}

    @property
    def provides(self) -> set:
        """The key it writes."""
        return {self.out}

    def execute(self, ctx) -> None:
        """Apply the affine map, and count the call."""
        self.calls += 1
        ctx[self.out] = self.gain * ctx[self.inp] + self.shift


def two_leg_twin(gain_a: float = GAIN_A, gain_b: float = GAIN_B,
                 shift_c: float = SHIFT_C, shift_d: float = SHIFT_D,
                 **twin_kwargs) -> tuple[Twin, Leg, Leg]:
    """The two-leg loop ``x = a y + c``, ``y = b x + d``, as a twin.

    Args:
        gain_a: The upper leg's gain.
        gain_b: The lower leg's gain.
        shift_c: The upper leg's shift.
        shift_d: The lower leg's shift.
        **twin_kwargs: Passed to :class:`~dt_tools.core.twin.Twin`, e.g.
            ``acceleration``, ``acceleration_depth``, ``atol``, ``rtol``.

    Returns:
        ``(twin, upper, lower)`` -- both legs are handed back so a caller
        can read ``.calls`` for the sweep count.
    """
    upper = Leg("upper", "y", "x", gain_a, shift_c)
    lower = Leg("lower", "x", "y", gain_b, shift_d)
    twin = Twin(**twin_kwargs)
    twin.add(upper)
    twin.add(lower)
    return twin, upper, lower


def multirate_two_leg_twin(interval: float, gain_a: float = GAIN_A,
                           gain_b: float = GAIN_B, shift_c: float = SHIFT_C,
                           shift_d: float = SHIFT_D,
                           **twin_kwargs) -> tuple[Twin, Leg, Leg]:
    """The same loop, with the lower leg run only every *interval* seconds.

    Args:
        interval: Model seconds between runs of the lower leg.
        gain_a, gain_b, shift_c, shift_d: As :func:`two_leg_twin`.
        **twin_kwargs: Passed to :class:`~dt_tools.core.twin.Twin`.

    Returns:
        ``(twin, upper, lower)``, as :func:`two_leg_twin`.
    """
    upper = Leg("upper", "y", "x", gain_a, shift_c)
    lower = Leg("lower", "x", "y", gain_b, shift_d)
    twin = Twin(**twin_kwargs)
    twin.add(upper)
    twin.add(lower, interval=interval)
    return twin, upper, lower


def gauss_seidel_predicted_sweeps(tolerance: float, product: float) -> float:
    """Sweeps for a rate-``|product|`` contraction to reach *tolerance*.

    Plain Gauss-Seidel on the two-leg loop contracts the distance to the
    fixed point by exactly ``a b`` per sweep (asserted directly in
    ``test_verification.py``), so reaching a relative residual of
    *tolerance* from an order-one start takes
    ``log(tolerance) / log(|a b|)`` sweeps.

    Args:
        tolerance: Target relative residual.
        product: The per-sweep contraction rate, ``a b``.

    Returns:
        The predicted sweep count, generally not an integer.
    """
    return math.log(tolerance) / math.log(abs(product))


# -- The thermal feedback loop, kinetics closed through a fuel pin --------

#: TRIGA-like fuel temperature coefficient, Delta k/k per K.  Published UT
#: TRIGA values run about -1.2 cents/K at beta_eff = 0.007, i.e. about
#: -8e-5/K; this is a round number of the same order, chosen for the
#: benchmark rather than fitted to measured data -- the benchmark's
#: correctness does not depend on the value, only its sign and scale.
THERMAL_ALPHA = -1.0e-4
#: Reference power the loop is built around, W (100 kW).
THERMAL_POWER_REF = 1.0e5
#: The pin the closed-form reference solves against, independent of any
#: twin built from it.
_THERMAL_PIN = triga_pin()


def fuel_temperature_at(pin, power: float) -> float:
    """The pin's own steady-state average fuel temperature at *power*.

    Args:
        pin: A :class:`~dt_tools.components.thermal.FuelPin`.
        power: Total power, W.

    Returns:
        The heated-region average temperature, K -- the same reduction
        :class:`~dt_tools.components.thermal.FuelTemperature` publishes as
        ``fuel_temp``.
    """
    return float(pin.average(pin.solve(power), heated_only=True))


#: The fuel temperature at which the feedback is zero: the pin's own
#: steady solve at :data:`THERMAL_POWER_REF`.
THERMAL_REFERENCE_TEMP = fuel_temperature_at(_THERMAL_PIN, THERMAL_POWER_REF)


def thermal_steady_power(rho_ext: float, *, alpha: float = THERMAL_ALPHA,
                         reference_temp: float = THERMAL_REFERENCE_TEMP,
                         power_ref: float = THERMAL_POWER_REF,
                         bracket: tuple[float, float] | None = None,
                         iterations: int = 100) -> float:
    """The power solving ``alpha (T_fuel(P) - T_ref) = -rho_ext``, by bisection.

    ``T_fuel(P)`` is the pin's own steady conduction solve
    (:func:`fuel_temperature_at`), so this finds the closed loop's steady
    state without running a twin at all -- the kinetics parameters, the
    generation time, the delayed fractions, none of them appear.  That
    makes it a benchmark for the coupled loop rather than a second copy of
    it, the same reasoning as the linear feedback case in
    ``test_verification.py``.

    Args:
        rho_ext: External reactivity the loop is held at, absolute Delta
            k/k.
        alpha: Fuel temperature coefficient, Delta k/k per K.  Matches
            :func:`thermal_loop_twin`'s default so the two are directly
            comparable.
        reference_temp: Fuel temperature at which the feedback is zero, K.
        power_ref: Used only to anchor the default search bracket.
        bracket: ``(low, high)`` power search bracket, W.  Must contain a
            sign change of the reactivity balance, or the requested state
            has no steady solution to find.
        iterations: Bisection steps.  Each halves the bracket, so 100 is
            far beyond double precision for any physically sized bracket.

    Returns:
        The steady power, W.

    Raises:
        ValueError: If the bracket does not contain a root.
    """
    low, high = bracket or (power_ref * 0.1, power_ref * 8.0)

    def balance(power: float) -> float:
        temperature = fuel_temperature_at(_THERMAL_PIN, power)
        return alpha * (temperature - reference_temp) + rho_ext

    low_value, high_value = balance(low), balance(high)
    if low_value * high_value > 0.0:
        raise ValueError(
            f"no sign change on power in ({low!r}, {high!r}): rho_ext="
            f"{rho_ext!r} has no reachable steady state in this bracket"
        )
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        if balance(mid) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def thermal_loop_twin(*, alpha: float = THERMAL_ALPHA,
                      power_ref: float = THERMAL_POWER_REF,
                      reference_temp: float = THERMAL_REFERENCE_TEMP,
                      rho_ext_key: str = "rho_ext",
                      **twin_kwargs) -> Twin:
    """Point kinetics closed by a fuel-temperature feedback, as a twin.

    Four components in one coupled group: kinetics, the fuel pin's
    transient solve, the feedback reading its average temperature, and the
    sum that closes the loop.  The fuel model is always the transient
    (implicit-Euler) one -- a steady re-solve on every Gauss-Seidel sweep
    has no thermal inertia to damp the loop, and diverges at any dt large
    enough to be useful.

    Args:
        alpha: Fuel temperature coefficient, Delta k/k per K.
        power_ref: Initial/reference power, W.
        reference_temp: Fuel temperature at which the feedback is zero, K.
        rho_ext_key: Context key for the external reactivity input.
        **twin_kwargs: Passed to :class:`~dt_tools.core.twin.Twin`.

    Returns:
        The twin, with every component already initialised at
        (*power_ref*, *reference_temp*).  Still needs
        ``set_initial_data({"rho_fb": 0.0, "fuel_temp": reference_temp})``
        before it is stepped, to seed the coupled group's feedback keys.
    """
    twin = Twin(**twin_kwargs)
    twin.add(PointKinetics(
        KineticsParameters(U235_THERMAL_6GROUP, beta_eff=BETA,
                           generation_time=GENERATION),
        guard_prompt_critical=False,
    ).initialise(power=power_ref))
    twin.add(FuelTemperature(triga_pin()).initialise(power_ref))
    twin.add(ReactivityFeedback(
        value_key="fuel_temp", coefficient=alpha, reference=reference_temp,
        reactivity_key="rho_fb", name="fuel_feedback",
    ))
    twin.add(ReactivitySum([rho_ext_key, "rho_fb"]))
    return twin

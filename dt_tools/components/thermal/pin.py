"""The meshed pin and its steady/transient solver.

Cell-centred finite volume on a cylindrical mesh.  Every face is a series
resistance of two half-cells plus whatever sits between them, so a
conductivity jump or a gap is resolved rather than smeared, and the scheme is
second order in the mesh width.

The only nonlinearity is the temperature dependence of the properties,
handled by Picard iteration.  The system is tridiagonal, solved by the Thomas
algorithm, so a sweep is O(cells).

The steady and transient problems differ only by a capacitance on the
diagonal and the old profile on the right-hand side, so they share one
assembly.  The transient discretisation is implicit Euler: the fuel and clad
time constants differ by enough that an explicit scheme would be step-limited
by the clad.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Union

from dt_tools.components.thermal.materials import Gap, Layer, Material
from dt_tools.core.checkpoint import Checkpointable, _Fixed

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by install shape
    raise ImportError(
        "dt_tools.components requires numpy. Install it with:  "
        'pip install "reactor-dt-tools[physics]"'
    ) from exc


__all__ = [
    "CONVERGENCE_FAILED_MESSAGE",
    "FuelPin",
    "ThermalConvergenceError",
]


CONVERGENCE_FAILED_MESSAGE = (
    "the property iteration did not converge; the profile is still moving by "
    "{residual:.3g} K after {iterations} sweeps"
)


#: The types of a bool, which is not a number (rule 4).  ``bool`` is a
#: subclass of ``int``, so ``float(True)`` is 1.0: read as a number, a flag
#: would be one of whatever unit was asked for.
_BOOLS = (bool, np.bool_)


def _is_bool(value: object) -> bool:
    """Whether *value* is a bool, Python's or numpy's."""
    return isinstance(value, _BOOLS)


def _not_a_number(value: object, what: str, fix: str) -> TypeError:
    """The error refusing a bool, built only when one is refused.

    Args:
        value: The bool as it was given.
        what: What it was given as, to start the message.
        fix: What to give instead, to end it (rule 3).
    """
    return TypeError(f"{what} is {value!r}, a bool, not a number. {fix}")


def _refuse_bools(advice: Mapping[str, str], **arguments: object) -> None:
    """Refuse a bool given as any of *arguments*, each as it was given.

    Args:
        advice: What each argument is, by name, to end the message with.
        **arguments: The arguments to check, by name.

    Raises:
        TypeError: Naming the first argument given as a bool.
    """
    for name, value in arguments.items():
        if _is_bool(value):
            raise _not_a_number(value, name, f"Pass {advice[name]}.")


#: What each FuelPin setting is, for the advice when it is given a bool.
_SETTING_ADVICE = {
    "length": "the active length as a number, in m",
    "coolant_temperature": "the bulk coolant temperature as a number, in K",
    "surface_htc": (
        "the coefficient as a number, in W/m^2/K, or a callable of the total "
        "power"
    ),
    "pin_count": "the number of pins as a whole number",
    "atol": "the absolute tolerance as a number, in K",
    "rtol": "the relative tolerance as a number",
    "max_iterations": "the sweep limit as a whole number",
}

#: What each argument of a FuelPin method is, for the same advice.  A
#: *surface_htc* given to a method overrides the pin's own for that call, so
#: it is a number, never a callable.
_ARGUMENT_ADVICE = {
    "power": "the total power as a number, in W",
    "dt": "the step size as a number, in s",
    "surface_htc": "the coefficient as a number, in W/m^2/K",
}


class ThermalConvergenceError(RuntimeError):
    """Raised when the Picard iteration fails to converge.

    Attributes:
        iterations: Sweeps performed.
        residual: Largest temperature change on the final sweep, K.
    """

    def __init__(self, iterations: int, residual: float) -> None:
        self.iterations = iterations
        self.residual = residual
        super().__init__(
            CONVERGENCE_FAILED_MESSAGE.format(
                residual=residual, iterations=iterations
            )
        )


def _solve_tridiagonal(
    lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Solve a tridiagonal system by the Thomas algorithm.

    O(n) rather than the O(n^3) of a dense factorisation, so refining the
    mesh costs linearly.  The conduction matrix is an irreducibly
    diagonally dominant M-matrix whenever the conductances are positive, so
    no pivoting is needed.

    Args:
        lower: Sub-diagonal; ``lower[0]`` is ignored.
        diag: Diagonal.
        upper: Super-diagonal; ``upper[-1]`` is ignored.
        rhs: Right-hand side.

    Returns:
        The solution vector.

    Raises:
        FloatingPointError: If the elimination hits a zero pivot, which
            means the assembled system was singular.
    """
    n = diag.size
    c = np.zeros(n)
    d = np.zeros(n)

    if diag[0] == 0.0:
        raise FloatingPointError("zero pivot in row 0 of the thermal system")
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]

    for i in range(1, n):
        denominator = diag[i] - lower[i] * c[i - 1]
        if denominator == 0.0:
            raise FloatingPointError(
                f"zero pivot in row {i} of the thermal system"
            )
        if i < n - 1:
            c[i] = upper[i] / denominator
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / denominator

    x = np.zeros(n)
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


# A mesh is a bundle of parallel arrays -- radii, widths, volumes, face
# radii, face resistances -- and the constructor is all keyword-only
# configuration with defaults. Both counts are the shape of the problem.
class FuelPin(Checkpointable):  # pylint: disable=too-many-instance-attributes
    """A meshed radial stack, solvable at steady state or in time.

    Args:
        stack: Layers and gaps from the centre outward.  Must contain at
            least one :class:`Layer`, and at least one that generates heat
            if any power is to be deposited.
        length: Active length of the pin, m.
        coolant_temperature: Bulk coolant temperature, K.
        surface_htc: Clad-surface heat transfer coefficient, W/m^2/K.  A
            number, or a callable of the total power in watts.
        pin_count: Number of identical pins sharing the total power, so that
            ``power`` arguments are core totals rather than per pin.
        atol: Absolute convergence tolerance on the profile, K.
        rtol: Relative convergence tolerance on the profile.
        max_iterations: Sweep limit for the property iteration.

    Raises:
        TypeError: If a number is given as a bool, which ``float()`` would
            read as 1 or 0.
        ValueError: If the stack, geometry or solver settings are invalid.
    """

    # FuelTemperature's cache keys these too (_PIN_SETTINGS), since the
    # solve reads them.  A test checks that the two lists agree.
    configuration_attrs = ("surface_htc", "pin_count", "atol", "rtol", "max_iterations")

    stack = _Fixed("Layers and gaps from the centre outward.")
    length = _Fixed("Active length of the pin, m.")

    def __init__(  # pylint: disable=too-many-arguments
        self,
        stack: Sequence[Union[Layer, Gap]],
        *,
        length: float,
        coolant_temperature: float = 293.15,
        surface_htc: Union[float, Callable[[float], float]] = 1000.0,
        pin_count: int = 1,
        atol: float = 1e-6,
        rtol: float = 1e-10,
        max_iterations: int = 100,
    ) -> None:
        _refuse_bools(
            _SETTING_ADVICE,
            length=length,
            coolant_temperature=coolant_temperature,
            surface_htc=surface_htc,
            pin_count=pin_count,
            atol=atol,
            rtol=rtol,
            max_iterations=max_iterations,
        )
        self._stack = tuple(stack)
        self._length = float(length)
        self._coolant_temperature = float(coolant_temperature)
        self.surface_htc = surface_htc
        self.pin_count = int(pin_count)
        self.atol = float(atol)
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self._validate()
        self._build_mesh()

    def _validate(self) -> None:  # pylint: disable=too-many-branches
        """Reject a stack or settings that could not be solved.

        One branch per way the input can be wrong, which is the point: each
        raises naming the specific field rather than failing later in the
        solve with something opaque.
        """
        if not self.stack:
            raise ValueError("a fuel pin needs at least one layer")
        for item in self.stack:
            if not isinstance(item, (Layer, Gap)):
                raise TypeError(
                    f"a stack holds Layer and Gap objects, got "
                    f"{type(item).__name__}"
                )
        if not any(isinstance(item, Layer) for item in self.stack):
            raise ValueError("a fuel pin needs at least one Layer; a stack of "
                             "gaps has nothing to conduct through")
        for item in self.stack:
            if item.thickness <= 0:
                raise ValueError(
                    f"every thickness must be > 0, got {item.thickness}"
                )
            if isinstance(item, Layer) and item.cells < 1:
                raise ValueError(
                    f"{item.material.name!r}: cells must be >= 1, got "
                    f"{item.cells}"
                )
            if isinstance(item, Gap) and item.conductance <= 0:
                raise ValueError(
                    f"gap conductance must be > 0, got {item.conductance}"
                )
        if isinstance(self.stack[0], Gap) or isinstance(self.stack[-1], Gap):
            raise ValueError(
                "a gap must lie between two layers; it cannot start or end "
                "the stack"
            )
        for first, second in zip(self.stack, self.stack[1:]):
            if isinstance(first, Gap) and isinstance(second, Gap):
                raise ValueError("two gaps cannot be adjacent")
        if self.length <= 0:
            raise ValueError(f"length must be > 0, got {self.length}")
        if self.pin_count < 1:
            raise ValueError(f"pin_count must be >= 1, got {self.pin_count}")
        if self.atol <= 0:
            raise ValueError(f"atol must be > 0, got {self.atol}")
        if self.rtol < 0:
            raise ValueError(f"rtol must be >= 0, got {self.rtol}")
        if self.max_iterations < 1:
            raise ValueError(
                f"max_iterations must be >= 1, got {self.max_iterations}"
            )
        if not callable(self.surface_htc) and self.surface_htc <= 0:
            raise ValueError(
                f"surface_htc must be > 0, got {self.surface_htc}"
            )

    def _build_mesh(self) -> None:
        """Lay out cells, faces and per-layer property slices.

        Gaps advance the radius without creating cells, and record a contact
        conductance on the face that spans them.
        """
        r_in: list[float] = []
        r_out: list[float] = []
        heated: list[bool] = []
        slices: list[tuple[slice, Material]] = []
        # Extra thermal resistance on the face after each cell, m^2K/W.
        # Zero at a material contact; 1/conductance across a gap.
        face_resistance: list[float] = []
        face_is_gap: list[bool] = []

        radius = 0.0
        pending_gap: float | None = None
        for item in self.stack:
            if isinstance(item, Gap):
                pending_gap = item.conductance
                radius += item.thickness
                continue
            start = len(r_in)
            edges = np.linspace(radius, radius + item.thickness, item.cells + 1)
            for lower_edge, upper_edge in zip(edges, edges[1:]):
                if r_in:
                    face_resistance.append(
                        0.0 if pending_gap is None else 1.0 / pending_gap
                    )
                    face_is_gap.append(pending_gap is not None)
                    pending_gap = None
                r_in.append(float(lower_edge))
                r_out.append(float(upper_edge))
                heated.append(item.generates_heat)
            slices.append((slice(start, len(r_in)), item.material))
            radius += item.thickness

        self.r_in = np.array(r_in)
        self.r_out = np.array(r_out)
        self.width = self.r_out - self.r_in
        self.heated = np.array(heated, dtype=bool)
        self._slices = tuple(slices)
        self._band_lo, self._band_hi = self._property_band()
        self._face_resistance = np.array(face_resistance)
        self._face_is_gap = np.array(face_is_gap, dtype=bool)
        self.outer_radius = float(self.r_out[-1])

        # Volume per unit axial length, divided by 2*pi, so the cell balance
        # is written per radian.  The 2*pi cancels from every term.
        self.volume_factor = (self.r_out**2 - self.r_in**2) / 2.0

        # Face radius. A contact face is unambiguous; a gap face uses the
        # mean of its two radii so the heat leaving one side equals the heat
        # entering the other, which is what makes the energy balance close.
        self._face_radius = np.where(
            self._face_is_gap,
            (self.r_out[:-1] + self.r_in[1:]) / 2.0,
            self.r_out[:-1],
        )

        heated_volume = 2.0 * np.pi * self.length * float(
            self.volume_factor[self.heated].sum()
        )
        self.heated_volume = heated_volume

    # -- Properties ---------------------------------------------------

    @property
    def coolant_temperature(self) -> float:
        """Bulk coolant temperature, K.

        Setting a new value finds the property band again, as if the pin
        were built at it.  Setting the value it already has costs nothing,
        which matters to :class:`FuelTemperature`, which sets it on every
        sweep.

        Raises:
            TypeError: If the value set is a bool.  The pin is left as it
                was.
        """
        return self._coolant_temperature

    @coolant_temperature.setter
    def coolant_temperature(self, value: float) -> None:
        _refuse_bools(_SETTING_ADVICE, coolant_temperature=value)
        value = float(value)
        # By value, not by bits (rule 9), because the band reads the
        # coolant only through its nearest point on a 1 K grid: -0.0 and
        # 0.0 find the same band, and a NaN, never equal, scans each time.
        if value != self._coolant_temperature:
            self._coolant_temperature = value
            self._band_lo, self._band_hi = self._property_band()

    @property
    def cells(self) -> int:
        """Number of finite-volume cells."""
        return self.r_in.size

    @property
    def layer_names(self) -> tuple[str, ...]:
        """Material names of the meshed layers, from the centre outward.

        Gaps are not layers and do not appear.
        """
        return tuple(material.name for _, material in self._slices)

    @property
    def heated_layer_names(self) -> tuple[str, ...]:
        """Names of the layers that fission power is deposited in."""
        return tuple(
            material.name
            for cell_slice, material in self._slices
            if bool(self.heated[cell_slice].any())
        )

    def _property_band(self) -> tuple[np.ndarray, np.ndarray]:
        """Per cell, the temperature interval both correlations are positive on.

        A conductivity or heat-capacity fit is a polynomial over an operating
        range, and outside it the polynomial does what polynomials do: the
        TRIGA fuel conductivity has real roots at 78 K and 1474 K.  The
        Thomas solve in :func:`_solve_tridiagonal` needs every conductance
        positive to be an M-matrix, so one Picard iterate that strays past a
        root makes the next sweep's system indefinite and the iteration runs
        away -- throwing cells to thousands of kelvin and to 90 K in the same
        sweep, which is how a solve that was converging at 1400 K ends with a
        complaint about a negative temperature.

        The band is found by scanning each material's correlations on a
        1 K grid and keeping the contiguous positive run that contains the
        coolant temperature.  Where there is none -- the coolant itself is
        outside the fit -- the band is NaN and nothing is clipped, so the
        correlation's own error is raised exactly as before.

        Returns:
            ``(lo, hi)``, one per cell, K; NaN where undefined.
        """
        grid = np.arange(1.0, 6000.0, 1.0)
        lo = np.full(self.cells, np.nan)
        hi = np.full(self.cells, np.nan)
        anchor = int(np.argmin(np.abs(grid - self.coolant_temperature)))
        for cell_slice, material in self._slices:
            positive = (np.asarray(material.conductivity(grid)) > 0.0) & (
                np.asarray(material.heat_capacity(grid)) > 0.0
            )
            if not positive[anchor]:
                continue
            below = np.flatnonzero(~positive[:anchor])
            above = np.flatnonzero(~positive[anchor:])
            start = grid[below[-1] + 1] if below.size else grid[0]
            stop = grid[anchor + above[0] - 1] if above.size else grid[-1]
            lo[cell_slice] = start
            hi[cell_slice] = stop
        return lo, hi

    def _probe(self, temperature: np.ndarray) -> np.ndarray:
        """The temperature the properties are evaluated at during a sweep.

        The iterate itself is never altered -- only where the correlations
        are read.  This keeps every conductance positive between sweeps, so
        the system stays an M-matrix and Picard converges through a
        transient excursion instead of diverging on it.  The converged
        profile is then judged unclipped by :meth:`check_range`.
        """
        defined = ~np.isnan(self._band_lo)
        probe = temperature.copy()
        probe[defined] = np.clip(
            temperature[defined], self._band_lo[defined], self._band_hi[defined]
        )
        return probe

    def check_range(self, temperature: np.ndarray, transient: bool) -> None:
        """Raise if the profile is outside the correlations' valid range.

        This is the strict check, applied to a *converged* profile: an
        answer that only exists because the properties were read at the
        edge of their fit is not an answer.  It is the same check the
        property methods make, so the message is the same.

        Args:
            temperature: The converged profile, K.
            transient: Whether the heat capacity was used, and so is checked.

        Raises:
            ValueError: If a conductivity or, for a transient solve, a heat
                capacity is not positive at the converged temperature.
        """
        self.conductivity(temperature)
        if transient:
            self.heat_capacity(temperature)

    def _evaluate(self, temperature: np.ndarray, which: str) -> np.ndarray:
        """Evaluate one property over every cell, layer by layer."""
        values = np.zeros(self.cells)
        for cell_slice, material in self._slices:
            prop = getattr(material, which)
            values[cell_slice] = prop(temperature[cell_slice])
        return values

    def conductivity(self, temperature: np.ndarray) -> np.ndarray:
        """Cell conductivities at *temperature*, W/m/K.

        Args:
            temperature: Profile, K, one entry per cell.

        Returns:
            One conductivity per cell.

        Raises:
            ValueError: If any conductivity is not positive.  A correlation
                fitted over an operating range can go negative when
                evaluated far outside it, and a non-positive conductivity
                makes the conduction problem meaningless rather than merely
                inaccurate, so it is caught here.
        """
        k = self._evaluate(temperature, "conductivity")
        if np.any(k <= 0):
            bad = int(np.argmin(k))
            raise ValueError(
                f"conductivity is {k[bad]:.4g} W/m/K at "
                f"{temperature[bad]:.4g} K in cell {bad}; the correlation is "
                "being evaluated outside its valid range"
            )
        return k

    def heat_capacity(self, temperature: np.ndarray) -> np.ndarray:
        """Cell volumetric heat capacities at *temperature*, J/m^3/K.

        Args:
            temperature: Profile, K, one entry per cell.

        Returns:
            One heat capacity per cell.

        Raises:
            ValueError: If any heat capacity is not positive.
        """
        rho_cp = self._evaluate(temperature, "heat_capacity")
        if np.any(rho_cp <= 0):
            bad = int(np.argmin(rho_cp))
            raise ValueError(
                f"volumetric heat capacity is {rho_cp[bad]:.4g} J/m^3/K at "
                f"{temperature[bad]:.4g} K in cell {bad}; the correlation is "
                "being evaluated outside its valid range"
            )
        return rho_cp

    def _face_conductance(self, k: np.ndarray) -> np.ndarray:
        r"""Face coefficients between adjacent cells, W/m^2/K.

        Every face is the same series resistance: half of the inner cell,
        whatever sits on the face, half of the outer cell.

        .. math::

            \frac{1}{C} = \frac{w_1}{2 k_1} + R_{face} + \frac{w_2}{2 k_2}

        A material contact has ``R_face = 0``, which reduces to the familiar
        ``2 k_1 k_2 / (k_1 w_2 + k_2 w_1)``, so a conductivity jump between
        layers is resolved as a series resistance rather than averaged away.
        A gap contributes ``1/conductance``.

        Including the half-cell terms at a gap matters more than it looks.
        For a TRIGA pin at ten cells per layer the fuel half-cell is 14% of
        the gap resistance itself, and since it shrinks with the mesh,
        leaving it out makes the answer mesh-dependent at first order rather
        than second.
        """
        half_inner = self.width[:-1] / (2.0 * k[:-1])
        half_outer = self.width[1:] / (2.0 * k[1:])
        return 1.0 / (half_inner + self._face_resistance + half_outer)

    def _surface_coefficient(
        self, power: float | None = None, *, surface_htc: float | None = None
    ) -> float:
        """Clad-surface heat transfer coefficient, W/m^2/K.

        An explicit *surface_htc* is taken as given; that is how a coolant
        condition set by something other than this pin -- the core total
        driving natural circulation, say -- reaches the film.  Otherwise the
        pin's own ``surface_htc`` is resolved, a number as itself and a
        callable at *power*.

        Args:
            power: Power to evaluate a callable ``surface_htc`` at, W.
            surface_htc: The coefficient itself, W/m^2/K.

        Returns:
            The coefficient.

        Raises:
            ValueError: If the coefficient is not positive, or if the pin's
                own is a callable and no *power* is given to evaluate it at.
        """
        if surface_htc is not None:
            value = float(surface_htc)
            where = f"surface_htc={value}"
        elif callable(self.surface_htc):
            if power is None:
                raise ValueError(
                    "this pin's surface_htc is a callable, so it needs a "
                    "power to evaluate at; pass power, or pass the "
                    "coefficient itself as surface_htc"
                )
            value = float(self.surface_htc(power))
            where = f"surface_htc returned {value} W/m^2/K at {power} W"
        else:
            value = float(self.surface_htc)
            where = f"surface_htc={value}"

        if value <= 0:
            raise ValueError(f"{where}; it must be > 0")
        return value

    def _outer_conductance(self, k: np.ndarray, coefficient: float) -> float:
        """Clad-centre-to-coolant coefficient, W/m^2/K.

        The heat transfer coefficient in series with the outer half-cell,
        for the same reason the internal faces carry their half-cells: the
        cell value sits at the cell centre, not on the wall.

        Args:
            k: Conductivity per cell, W/m/K.
            coefficient: The resolved heat transfer coefficient, W/m^2/K.
        """
        half_cell = self.width[-1] / (2.0 * k[-1])
        return 1.0 / (1.0 / coefficient + half_cell)

    def volumetric_source(self, power: float) -> float:
        """Fission power density in the heat-generating layers, W/m^3.

        Args:
            power: Total power across all ``pin_count`` pins, W.

        Returns:
            The volumetric source, or 0.0 if no layer generates heat.

        Raises:
            TypeError: If *power* is a bool.
        """
        # isinstance in place of _is_bool: the check is most of this call.
        if isinstance(power, _BOOLS):
            raise _not_a_number(power, "power",
                                f"Pass {_ARGUMENT_ADVICE['power']}.")
        return self._source(power)

    def _source(self, power: float) -> float:
        """:meth:`volumetric_source` for a power already checked, W/m^3.

        Each Picard sweep reads it, at the power :meth:`solve` checked.
        """
        if self.heated_volume == 0.0:
            return 0.0
        return power / self.pin_count / self.heated_volume

    # -- Assembly and solve -------------------------------------------

    def _assemble(
        self,
        temperature: np.ndarray,
        power: float,
        previous: np.ndarray | None,
        dt: float | None,
        coefficient: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build the tridiagonal system for one Picard sweep.

        The steady and transient forms differ only by a capacitance on the
        diagonal and the old profile on the right-hand side, so they share
        this assembly.

        *power* drives the fission source and *coefficient* the film,
        resolved once by the caller: the two are independent, since a pin of
        an ensemble makes its own power but shares a coolant channel.
        """
        n = self.cells
        probe = self._probe(temperature)
        k = self.conductivity(probe)
        face = self._face_conductance(k) * self._face_radius
        outer = self._outer_conductance(k, coefficient) * self.outer_radius

        lower = np.zeros(n)
        upper = np.zeros(n)
        diag = np.zeros(n)
        rhs = self._source(power) * self.volume_factor * self.heated

        # Internal faces. The centre face of cell 0 is at r = 0, where the
        # area vanishes, so symmetry needs no explicit condition.
        lower[1:] = -face
        upper[:-1] = -face
        diag[:-1] += face
        diag[1:] += face

        # Clad surface: convection to the bulk coolant.
        diag[-1] += outer
        rhs[-1] += outer * self.coolant_temperature

        if previous is not None:
            capacitance = (
                self.heat_capacity(probe) * self.volume_factor / dt
            )
            diag += capacitance
            rhs = rhs + capacitance * previous

        return lower, diag, upper, rhs

    def solve(
        self,
        power: float,
        previous: np.ndarray | None = None,
        dt: float | None = None,
        *,
        guess: np.ndarray | None = None,
        surface_htc: float | None = None,
        strict: bool = True,
    ) -> np.ndarray:
        """Solve for the radial temperature profile.

        With *previous* and *dt* the solve is a single implicit-Euler step
        from that profile; without them it is the steady state.

        Args:
            power: Total power across all ``pin_count`` pins, W.
            previous: Profile at the start of the step, K.  Omit for steady
                state.
            dt: Step size, s.  Omit for steady state.
            guess: Starting profile for the iteration.  Defaults to
                *previous* if given, else a uniform coolant temperature.
                A good guess mostly determines the sweep count.
            surface_htc: Clad-surface heat transfer coefficient, W/m^2/K.
                Overrides the pin's own for this solve, which is how an
                ensemble gives every member the same coefficient: the pins
                share a coolant channel, so natural circulation is set by
                the core rather than by any one pin's power.
                :class:`~dt_tools.components.thermal.component.SurfaceHTC`
                publishes it as a context key.

            strict: Judge the result: raise if the iteration did not
                converge, and if the converged profile puts a correlation
                outside its valid range.  Within a Picard sweep the
                properties are read at a temperature clipped to that range,
                so a transient excursion past a root cannot make the system
                indefinite; this is the check on where the iteration
                actually landed.  False returns the last iterate either
                way: a caller sweeping a coupled group passes it for trial
                solves and judges the committed one with strict True or
                :meth:`check_range`.
        Returns:
            The profile, K, one entry per cell.

        Raises:
            TypeError: If *power*, *dt* or *surface_htc* is a bool.
            ValueError: If exactly one of *previous* and *dt* is given, if
                *dt* is not positive, or if a property leaves its valid
                range.
            ThermalConvergenceError: If the iteration does not converge.
            ValueError: If *strict* and the converged profile puts a
                correlation outside its valid range.
        """
        _refuse_bools(
            _ARGUMENT_ADVICE, power=power, dt=dt, surface_htc=surface_htc
        )
        transient = previous is not None or dt is not None
        if transient and (previous is None or dt is None):
            raise ValueError(
                "a transient step needs both previous and dt; give neither "
                "for the steady state"
            )
        if transient:
            previous = np.asarray(previous, dtype=float).ravel()
            if previous.size != self.cells:
                raise ValueError(
                    f"previous has {previous.size} entries but the mesh has "
                    f"{self.cells} cells"
                )
            if dt <= 0:
                raise ValueError(f"dt must be > 0, got {dt}")

        if guess is not None:
            temperature = np.asarray(guess, dtype=float).ravel().copy()
            if temperature.size != self.cells:
                raise ValueError(
                    f"guess has {temperature.size} entries but the mesh has "
                    f"{self.cells} cells"
                )
        elif transient:
            temperature = previous.copy()
        else:
            temperature = np.full(self.cells, self.coolant_temperature)

        # Resolved once rather than per sweep: the coefficient does not
        # depend on the profile, and re-deriving it each pass invites the two
        # call sites to disagree.
        coefficient = self._surface_coefficient(power, surface_htc=surface_htc)

        residual = np.inf
        for _ in range(self.max_iterations):
            lower, diag, upper, rhs = self._assemble(
                temperature, power, previous, dt, coefficient
            )
            updated = _solve_tridiagonal(lower, diag, upper, rhs)
            change = np.abs(updated - temperature)
            residual = float(change.max())
            temperature = updated
            if np.all(change <= self.atol + self.rtol * np.abs(updated)):
                if strict:
                    self.check_range(temperature, transient)
                return temperature

        if strict:
            raise ThermalConvergenceError(self.max_iterations, residual)
        # A trial sweep that has not settled hands back where it got to.
        # The caller is a coupled group hunting its own fixed point, and a
        # profile that is still moving under a power the group will retract
        # is not an answer it needs; the committed solve is the one judged.
        return temperature

    # -- Reductions ---------------------------------------------------

    def _layer_mask(self, name: str | None, heated_only: bool) -> np.ndarray:
        """Cell mask for one named layer, or for the heat-generating ones."""
        if name is None:
            if not heated_only:
                return np.ones(self.cells, dtype=bool)
            return self.heated
        mask = np.zeros(self.cells, dtype=bool)
        for cell_slice, material in self._slices:
            if material.name == name:
                mask[cell_slice] = True
        if not mask.any():
            available = sorted({m.name for _, m in self._slices})
            raise KeyError(
                f"no layer named {name!r} in this pin; it has {available}"
            )
        return mask

    def average(
        self,
        temperature: np.ndarray,
        layer: str | None = None,
        *,
        heated_only: bool = False,
    ) -> float:
        """Volume-weighted mean temperature, K.

        Volume weighting rather than a plain mean, because the outer cells
        of an annulus hold far more material than the inner ones.

        Args:
            temperature: Profile, K.
            layer: Restrict to the layer of this material name.  None for
                the whole pin.
            heated_only: With *layer* None, restrict to the
                heat-generating layers -- the usual definition of an
                average fuel temperature.

        Returns:
            The weighted mean.

        Raises:
            KeyError: If *layer* names no layer in this pin.
            ValueError: If the selection is empty.
        """
        temperature = np.asarray(temperature, dtype=float).ravel()
        mask = self._layer_mask(layer, heated_only)
        weights = self.volume_factor[mask]
        total = weights.sum()
        if total == 0.0:
            raise ValueError("the selected region has no volume")
        return float((temperature[mask] * weights).sum() / total)

    def surface_heat_flow(
        self,
        temperature: np.ndarray,
        power: float | None = None,
        *,
        surface_htc: float | None = None,
    ) -> float:
        """Heat leaving one pin's clad surface, W.

        At steady state this must equal the pin's share of the power, which
        is the cheapest check that an assembled mesh conserves energy.  That
        check only holds if the coefficient here matches the one the profile
        was solved with, so an ensemble member must be given the same
        *surface_htc* its solve used.

        Args:
            temperature: Profile, K.
            power: Power to evaluate a callable ``surface_htc`` at, W.
            surface_htc: The coefficient itself, W/m^2/K.

        Returns:
            The heat flow out of one pin, W.

        Raises:
            TypeError: If *power* or *surface_htc* is a bool.
        """
        _refuse_bools(_ARGUMENT_ADVICE, power=power, surface_htc=surface_htc)
        temperature = np.asarray(temperature, dtype=float).ravel()
        # Read where the solve read, so a reduction of a trial profile
        # cannot raise where the solve that produced it did not.  Whether
        # the profile is inside the fit is check_range's question, at commit.
        coefficient = self._outer_conductance(
            self.conductivity(self._probe(temperature)),
            self._surface_coefficient(power, surface_htc=surface_htc),
        )
        area = 2.0 * np.pi * self.outer_radius * self.length
        return coefficient * area * (temperature[-1] - self.coolant_temperature)

    def wall_temperature(
        self,
        temperature: np.ndarray,
        power: float | None = None,
        *,
        surface_htc: float | None = None,
    ) -> float:
        """Clad outer *surface* temperature, K.

        The outermost cell value sits at that cell's centre, so the wall is
        half a cell further out.  Recovered from the heat flow rather than
        by extrapolating the profile.

        Args:
            temperature: Profile, K.
            power: Power to evaluate a callable ``surface_htc`` at, W.
            surface_htc: The coefficient itself, W/m^2/K.  Must be the one
                the profile was solved with, or the film drop will not match
                the profile it is added to.

        Returns:
            The wall temperature.

        Raises:
            TypeError: If *power* or *surface_htc* is a bool.
        """
        _refuse_bools(_ARGUMENT_ADVICE, power=power, surface_htc=surface_htc)
        temperature = np.asarray(temperature, dtype=float).ravel()
        htc = self._surface_coefficient(power, surface_htc=surface_htc)
        flow = self.surface_heat_flow(temperature, surface_htc=htc)
        area = 2.0 * np.pi * self.outer_radius * self.length
        return self.coolant_temperature + flow / (area * htc)

    def stored_energy(self, temperature: np.ndarray, *, nodes: int = 8) -> float:
        r"""Thermal energy in one pin above the coolant temperature, J.

        The enthalpy integral, not a sample:

        .. math::

            E = \sum_i V_i \int_{T_{cool}}^{T_i} \rho c_p(T)\, dT

        Taking ``rho_cp(T_i) * (T_i - T_cool)`` instead would be wrong by
        however much the heat capacity varies over the range, which for UZrH
        fuel between 20 C and 300 C is about 12%.

        Args:
            temperature: Profile, K.
            nodes: Gauss-Legendre points per cell.  Eight is exact to
                machine precision for a polynomial capacity of degree
                fifteen or less.

        Returns:
            The stored energy, J.
        """
        temperature = np.asarray(temperature, dtype=float).ravel()
        volume = 2.0 * np.pi * self.length * self.volume_factor
        span = temperature - self.coolant_temperature

        abscissae, weights = np.polynomial.legendre.leggauss(nodes)
        integral = np.zeros(self.cells)
        for abscissa, weight in zip(abscissae, weights):
            sample = self.coolant_temperature + span * (abscissa + 1.0) / 2.0
            integral += weight * self._evaluate(sample, "heat_capacity")
        integral *= span / 2.0

        return float((integral * volume).sum())

    def __repr__(self) -> str:
        """Return a string representation of the pin."""
        names = [material.name for _, material in self._slices]
        return (
            f"FuelPin(layers={names!r}, cells={self.cells}, "
            f"outer_radius={self.outer_radius:.6g})"
        )

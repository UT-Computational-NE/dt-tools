"""06 -- the ROM's power block, unfolded onto every fuel element.

    INPUT_CSV --> NetlCsvSource --> twin --> run.h5 + plots

The feedback chain is 05's; what is new is that the reduced state is unfolded
onto the facility's surveyed lattice and a pin is solved for every element:

    rods -> reactivity -> kinetics -> power -> fuel temperature
      |          ^                      |            |
      |          +---- xenon <----------+            |
      |          +---------- doppler ----------------+
      +-> rod deviations -> reduced shape -> pin powers -> 114 pins -> peak

:class:`NetlCsvSource` reads NETL plant exports directly: it converts the
``Timestamp`` column to elapsed-seconds ``dt`` and maps the plant rod names
(``Tran``, ``Shim1``, ``Shim2``, ``Reg``) to the model's expected keys.

Run with::

    python run.py rods.csv
    ROM_CORRAL_NPZ=... PIN_CENTERS_CSV=... python run.py rods.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dt_tools import Derived, Twin  # noqa: E402
from dt_tools.components import ReactivityFeedback, ReactivitySum  # noqa: E402
from dt_tools.components.thermal import FuelTemperature, triga_pin  # noqa: E402
from dt_tools.io import (
    MemoryReporter,
    PanelSpec,
    PlotReporter,
    PlotSpec,
    Sampled,
    SeriesSpec,
    run,
)  # noqa: E402

import triga  # noqa: E402
from rom import PinPowers, RomFluxShape, load_rom  # noqa: E402
from netl_source import MEASURED_COL, MEAS_FLOOR, NetlCsvSource  # noqa: E402

HERE = Path(__file__).parent

# -- Configuration ----------------------------------------------------

#: Starting reactivity for kinetics initialisation, Delta-k/k.
START = -0.50 * triga.BETA_EFF
PIN_EVERY = 5.0                    # how often the 114-pin field is recomputed
ARCHIVE = HERE / "run.h5"

TRACE = (
    "dt", MEASURED_COL, "rho_total", "rho_rods", "rho_temp", "power", "fuel_temp",
    "peak_fuel_temp", "peak_pin", "pin_temp_spread",
    "radial_peaking", "axial_peaking", "pin_power",
    "rho_bias", "rho_offset",
)


# -- Model assembly ---------------------------------------------------

def build_gauge_twin() -> Twin:
    """Return the uniform-rod gauge used to solve for a critical position."""
    gauge = Twin().add(triga.rod_bank(name="critical_bank"))
    for rod in triga.ROD_WORTHS:
        gauge.add(Derived(f"rod_{rod}",
                          lambda ctx: float(ctx["critical_position"]),
                          requires={"critical_position"},
                          name=f"critical_{rod}"))
    return gauge


def build_twin(model) -> Twin:
    """Wire the full feedback chain plus the pin-field diagnostic."""
    gauge = build_gauge_twin()

    source_power = -triga.SOURCE * triga.GENERATION_TIME / START

    twin = Twin(acceleration="anderson")
    twin.add(triga.rod_bank())
    twin.add(ReactivitySum(["rho_rods", "rho_temp", "rho_xenon", "rho_bias"]))
    twin.add(triga.kinetics(START))
    twin.add(Derived("flux", lambda ctx: triga.FLUX_PER_WATT * ctx["power"],
                     requires={"power"}))
    twin.add(FuelTemperature(triga_pin(), dt_key="dt_thermal").initialise(source_power),
                                                interval=0.5,   dt_key="dt_thermal")
    # Doppler referenced to the measured pool temperature (WaterTemp in °C from the CSV)
    twin.add(Derived("rho_temp",
                     lambda ctx: triga.DOPPLER * (float(ctx["fuel_temp"])
                                                  - float(ctx.get("WaterTemp", 20.0))
                                                  - 273.15),
                     requires={"fuel_temp"}, name="doppler"))
    twin.add(triga.xenon(),                    interval=360.0, dt_key="dt_xenon")
    twin.add(ReactivityFeedback(value_key="n_xe135",
                                coefficient=triga.XENON_WORTH,
                                reactivity_key="rho_xenon", name="xenon_worth"))
    twin.add(triga.critical_search(gauge),          interval=3600.0)
    twin.add(triga.rod_deviations())
    twin.add(RomFluxShape(model))
    twin.add(PinPowers(model),                interval=PIN_EVERY)
    twin.add(triga.pin_ensemble(len(model.names), source_power),
                                                    interval=PIN_EVERY, dt_key="dt_pins")
    twin.add(triga.peak_pin(),                      interval=PIN_EVERY)
    twin.add(triga.reactivity_offset())
    twin.add(triga.bias_estimator())
    return twin



# -- Output -----------------------------------------------------------


def build_plotter() -> PlotReporter:
    """Build the power and temperature comparison report for the run."""
    power = PanelSpec(
        title="Power",
        ylabel="power (kW)",
        series=[
            SeriesSpec("power", "model", transform=lambda p: float(p) / 1e3),
            SeriesSpec(
                MEASURED_COL,
                "measured",
                transform=lambda p: float(p) / 1e3 if float(p) > MEAS_FLOOR else float("nan"),
                color="C3",
                linestyle="--",
                alpha=0.7,
                valid_if=lambda p: float(p) > MEAS_FLOOR,
            ),
        ],
    )
    temps = PanelSpec(
        title="Fuel temperature",
        ylabel="fuel temperature (K)",
        series=[
            SeriesSpec("peak_fuel_temp", "peak element", color="C1"),
            SeriesSpec("fuel_temp", "core average", color="C2", linestyle="--"),
        ],
        xlabel="time (min)",
    )
    return PlotReporter(PlotSpec(file=HERE / "rom_field.png", panels=[power, temps], figsize=(10, 7)))


def _hdf5_archive():
    """HDF5 archive sampled at 30 s; falls back silently if h5py is missing."""
    try:
        from dt_tools.io.hdf5 import Hdf5Reporter  # pylint: disable=C0415
    except ImportError:
        return MemoryReporter(keys=())
    return Sampled(Hdf5Reporter(ARCHIVE), interval=30.0)


# -- Entry point ------------------------------------------------------

def main(csv_path: Path) -> None:
    """Read *csv_path*, run the twin, write HDF5, and plot."""
    model  = load_rom()
    twin  = build_twin(model)
    twin.set_initial_data({"rho_temp": 0.0, "rho_bias": 0.0})

    plotter = build_plotter()
    with NetlCsvSource(csv_path) as source:
        taken = run(twin, source, [plotter, _hdf5_archive()])

    print(f"{taken} steps from {csv_path.name}")
    print(f"plot: {HERE / 'rom_field.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the pin-field twin from a rod CSV.")
    parser.add_argument("csv", type=Path, help="Rod-position CSV (t, rod_TR, rod_S1, ...)")
    args = parser.parse_args()
    main(args.csv)

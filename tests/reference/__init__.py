"""Closed-form reference solutions shared by the verification suites.

Not a test module.  The exact solutions, the component builders and the
march helpers live here so that ``test_verification.py``,
``test_transitions.py`` and the report generator all use the same code:
the report can then show only what a test asserted, and the two cannot
disagree about what the closed form is.

Nothing here may import matplotlib or pytest.
"""

from tests.reference.affine import (
    GAIN_A,
    GAIN_B,
    MATRIX,
    OFFSET,
    SHIFT_C,
    SHIFT_D,
    anderson_errors,
    apply,
    fixed_point,
    loop_fixed_point,
    picard_errors,
    spectral_radius,
    sweep_errors,
)
from tests.reference.chains import (
    LAMBDA_A,
    LAMBDA_B,
    PAIR_START,
    X_CAPTURE,
    X_DECAY,
    X_FISSION,
    X_YIELD,
    bateman_daughter,
    march_chain,
    pair_chain,
    pair_component,
    pure_decay,
    removal_rate,
    saturating_chain,
    saturating_component,
    saturation,
    saturation_equilibrium,
)
from tests.reference.checks import Check, read_checks, write_checks
from tests.reference.kinetics import (
    BETA,
    DECAY,
    FRACTIONS,
    GENERATION,
    SOURCE,
    critical_state,
    inhour,
    kinetics_exact,
    kinetics_matrix,
    march_kinetics,
    point_kinetics,
    precursor_balance,
    source_equilibrium,
    source_kinetics,
)
from tests.reference.marching import (
    crossing_time,
    decay_rate,
    error_ratios,
    log_slope,
    observed_order,
    rate_firing_steps,
    relaxation_time,
    staged_march,
)
from tests.reference.multigroup import (
    MG_ABSORPTION,
    MG_BUCKLING,
    MG_CRITICAL_NU_FISSION,
    MG_DIFFUSION,
    MG_NU_FISSION,
    MG_SCATTER,
    MG_SOURCE,
    MG_VELOCITY,
    driven_kinetics,
    driven_one_group,
    fixed_source_flux,
    march_flux,
    one_group_k,
    one_group_set,
    prompt_rate,
    solve_k,
)
from tests.reference.thermal import (
    PIN_COND,
    PIN_COOLANT,
    PIN_HEAT_RATE,
    PIN_HTC,
    PIN_LENGTH,
    PIN_POWER,
    PIN_RADIUS,
    cell_centers,
    exact_solid,
    march_pin,
    solid_pin,
    surface_rise,
)

__all__ = [
    "BETA", "Check", "DECAY", "FRACTIONS", "GAIN_A", "GAIN_B", "GENERATION",
    "LAMBDA_A", "LAMBDA_B", "MATRIX", "MG_ABSORPTION", "MG_BUCKLING",
    "MG_CRITICAL_NU_FISSION", "MG_DIFFUSION", "MG_NU_FISSION", "MG_SCATTER",
    "MG_SOURCE", "MG_VELOCITY", "OFFSET", "PAIR_START", "PIN_COND",
    "PIN_COOLANT", "PIN_HEAT_RATE", "PIN_HTC", "PIN_LENGTH", "PIN_POWER",
    "PIN_RADIUS", "SHIFT_C", "SHIFT_D", "SOURCE", "X_CAPTURE", "X_DECAY",
    "X_FISSION", "X_YIELD", "anderson_errors", "apply", "bateman_daughter",
    "cell_centers", "critical_state", "crossing_time", "decay_rate",
    "driven_kinetics", "driven_one_group", "error_ratios", "exact_solid",
    "fixed_point", "fixed_source_flux", "inhour", "kinetics_exact",
    "kinetics_matrix", "log_slope", "loop_fixed_point", "march_chain",
    "march_flux", "march_kinetics", "march_pin", "observed_order", "rate_firing_steps",
    "one_group_k", "one_group_set", "pair_chain", "pair_component",
    "picard_errors", "point_kinetics", "precursor_balance", "prompt_rate",
    "pure_decay", "read_checks", "relaxation_time", "removal_rate",
    "saturating_chain", "saturating_component", "saturation",
    "saturation_equilibrium", "solid_pin", "solve_k", "source_equilibrium",
    "source_kinetics", "spectral_radius", "staged_march", "surface_rise",
    "sweep_errors", "write_checks",
]

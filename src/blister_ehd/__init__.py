"""1D axisymmetric elastohydrodynamic lubrication (EHL) solver for active-substrate blisters."""

from .metrics import compute_diagnostics, fit_power_law
from .operators import RadialGrid, build_laplacian_matrix
from .params import (
    BlisterParams,
    PumpClosureModel,
    c_mn,
    chi_profile,
    dp_adh_dh,
    effective_g_rep,
    initial_profile,
    p_adh,
    phi_profile,
    solve_h_eq,
)
from .solver import SimulationResult, SolverConfig, solve_blister
from .stability import (
    ModeStabilityResult,
    StabilitySuiteResult,
    default_rim_perturbation,
    run_azimuthal_stability,
)

__all__ = [
    "BlisterParams",
    "ModeStabilityResult",
    "PumpClosureModel",
    "RadialGrid",
    "SimulationResult",
    "SolverConfig",
    "StabilitySuiteResult",
    "build_laplacian_matrix",
    "c_mn",
    "chi_profile",
    "compute_diagnostics",
    "default_rim_perturbation",
    "dp_adh_dh",
    "effective_g_rep",
    "fit_power_law",
    "initial_profile",
    "p_adh",
    "phi_profile",
    "run_azimuthal_stability",
    "solve_blister",
    "solve_h_eq",
]

"""Verification tests for mass conservation, equilibrium stability, and M0 passive limits."""

from __future__ import annotations

import numpy as np

from blister_ehd.operators import RadialGrid
from blister_ehd.params import BlisterParams, phi_profile, solve_h_eq
from blister_ehd.solver import SolverConfig, solve_blister


def test_equilibrium_stability_uniform_and_adhesive() -> None:
    """Flat precursor h = h_eq must remain stationary to near machine precision."""
    for params in [
        BlisterParams(A=0.0, P=1.0, G=0.0, eps=1e-2, R_max=4.0, N=150),
        BlisterParams(A=1.0, P=0.5, G=10.0, eps=1e-2, R_max=4.0, N=150),
    ]:
        grid = RadialGrid.uniform(params.R_max, params.N)
        h_eq = solve_h_eq(phi_profile(grid.r, params), params)
        cfg = SolverConfig(t_end=0.5, dt_init=1e-3, dt_max=5e-2)
        res = solve_blister(params, cfg, grid=grid, h0_override=h_eq)
        assert res.converged, res.status
        max_dev = float(np.max(np.abs(res.snap_h[-1] - h_eq)))
        assert max_dev < 1e-11, f"Equilibrium drifted by {max_dev:.3e}"
        assert res.max_mass_err_rel < 1e-11


def test_exact_mass_conservation_m0_and_m2() -> None:
    """Discrete mass balance error must stay below 1e-10 for M0 and stiff adhesive M2."""
    cases = [
        ("M0", BlisterParams(A=0.0, P=1.0, G=0.0, G_rep=1e-4, eps=1e-2, R_max=4.0, N=200), 0.2),
        ("M2", BlisterParams(A=1.0, P=1.0, G=10.0, eps=1e-2, R_max=4.0, N=200), 0.2),
    ]
    for name, params, t_end in cases:
        cfg = SolverConfig(t_end=t_end, dt_init=1e-6, dt_max=2e-2)
        res = solve_blister(params, cfg)
        assert res.converged, f"{name} failed: {res.status}"
        assert res.max_mass_err_rel < 1e-10, (
            f"{name} relative mass error {res.max_mass_err_rel:.3e} >= 1e-10"
        )
        # Blister apex height must decay substantially
        assert res.H[-1] < 0.25 * res.H[0]


def test_m0_passive_porous_limits() -> None:
    """M0 passive benchmark: P << 1 spreads slowly (bending); P >> 1 collapses rapidly (Darcy)."""
    p_low = BlisterParams(A=0.0, P=1e-2, G=0.0, G_rep=1e-4, T=0.0, eps=1e-2, R_max=5.0, N=250)
    res_low = solve_blister(p_low, SolverConfig(t_end=0.5, dt_init=1e-6, dt_max=2e-2))
    assert res_low.converged, res_low.status
    assert res_low.max_mass_err_rel < 1e-10
    # In bending-spreading dominated regime, radius expands significantly beyond initial R_eff
    assert res_low.R_eff[-1] > 1.5 * res_low.R_eff[0]

    p_high = BlisterParams(A=0.0, P=1e2, G=0.0, G_rep=1e-4, T=0.0, eps=1e-2, R_max=5.0, N=250)
    res_high = solve_blister(p_high, SolverConfig(t_end=0.05, dt_init=1e-6, dt_max=2e-3))
    assert res_high.converged, res_high.status
    assert res_high.max_mass_err_rel < 1e-10
    # In Darcy-drainage dominated regime, apex height collapses rapidly by > 90% in t=0.05
    assert res_high.H[-1] < 0.1 * res_high.H[0]

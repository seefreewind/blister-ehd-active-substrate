"""Gate 2 Part A verification tests: M5 linearized stability (m=0 FD check) and M4a mass balance."""

from __future__ import annotations

import numpy as np

from blister_ehd.operators import RadialGrid
from blister_ehd.params import BlisterParams, PumpClosureModel, initial_profile
from blister_ehd.solver import SolverConfig, solve_blister
from blister_ehd.stability import default_rim_perturbation, run_azimuthal_stability


def test_stability_m0_matches_nonlinear_fd_perturbation() -> None:
    """Verify stability.py at m=0 matches [h(h0 + delta*dh) - h(h0)] / delta to < 1e-5."""
    params = BlisterParams(
        A=1.0,
        P=0.05,
        T=2.0,
        G=15.0,
        eps=1e-2,
        R_max=4.0,
        N=120,
        phi_in=0.1,
        chi_in=0.2,
        pump_model=PumpClosureModel.WET_FILM_CUTOFF,
        gamma_wet=2.0,
    )
    grid = RadialGrid.uniform(params.R_max, params.N)
    h0, _ = initial_profile(grid.r, params)
    dh0 = default_rim_perturbation(grid, r_center=0.75, width=0.15, m=0)

    # Fixed timestep so base state and perturbed nonlinear runs share identical time discretization
    cfg = SolverConfig(
        t_end=0.01,
        dt_init=5e-4,
        dt_max=5e-4,
        growth_factor=1.0,
        use_bdf2=True,
    )

    stab = run_azimuthal_stability(params, modes=[0], cfg=cfg, grid=grid, pert_init={0: dh0})
    assert stab.converged, stab.status
    ht_lin = stab.modes[0].h_tilde_final

    delta = 1e-6
    res_p = solve_blister(params, cfg, grid=grid, h0_override=h0 + delta * dh0)
    res_m = solve_blister(params, cfg, grid=grid, h0_override=h0 - delta * dh0)
    assert res_p.converged and res_m.converged
    ht_fd = (res_p.snap_h[-1] - res_m.snap_h[-1]) / (2.0 * delta)

    rel_err = float(np.linalg.norm(ht_lin - ht_fd) / np.linalg.norm(ht_fd))
    assert rel_err < 1e-5, f"m=0 stability vs nonlinear FD mismatch: rel_err={rel_err:.3e}"


def test_m4a_sustained_inflow_mass_conservation() -> None:
    """Verify M4a localized Gaussian inflow conserves discrete mass balance to < 1e-11."""
    r_in = 0.2

    def psi_gauss(r: np.ndarray, _t: float) -> np.ndarray:
        raw = np.exp(-((r / r_in) ** 2)) / (np.pi * r_in * r_in)
        return raw

    params = BlisterParams(
        A=1.0,
        P=0.0,
        T=0.0,
        G=20.0,
        Q=2.0,
        eps=1e-2,
        R_max=4.0,
        N=250,
        pump_model=PumpClosureModel.WET_FILM_CUTOFF,
        gamma_wet=2.0,
        psi_fn=psi_gauss,
    )
    res = solve_blister(params, SolverConfig(t_end=2.0, dt_init=1e-6, dt_max=0.05))
    assert res.converged, res.status
    assert res.max_mass_err_rel < 1e-11, f"M4a mass_err={res.max_mass_err_rel:.3e} >= 1e-11"
    # Blister must remain sustained (non-zero steady excess volume)
    assert res.V_ex[-1] > 0.05

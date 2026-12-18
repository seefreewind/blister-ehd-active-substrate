"""Gate 1 Part A unit tests: generalized (m, n), Model B1/B2 closures, and M4b osmotic solver."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from blister_ehd.operators import (
    RadialGrid,
    compute_osmotic_residual_and_jacobian,
    compute_residual_and_jacobian,
)
from blister_ehd.params import (
    BlisterParams,
    PumpClosureModel,
    chi_profile,
    p_adh,
    phi_profile,
    solve_h_eq,
)
from blister_ehd.solver import SolverConfig, solve_blister


@pytest.mark.parametrize("m_adh,n_rep", [(2, 3), (3, 4), (3, 6)])
def test_generalized_adhesion_energy_integral(m_adh: int, n_rep: int) -> None:
    """Verify p_adh(eps) = 0 and int_eps^inf p_adh(h) dh = G for any n > m > 1."""
    G = 17.5
    eps = 1e-2
    params = BlisterParams(G=G, eps=eps, m_adh=m_adh, n_rep=n_rep)
    assert abs(float(p_adh(np.array([eps]), params)[0])) < 1e-12
    val, _ = quad(lambda h: float(p_adh(np.array([h]), params)[0]), eps, np.inf, limit=200)
    assert abs(val - G) / G < 1e-9


@pytest.mark.parametrize(
    "pump_model,m_adh,n_rep",
    [
        (PumpClosureModel.WET_FILM_CUTOFF, 3, 4),
        (PumpClosureModel.STALL_PRESSURE, 3, 4),
        (PumpClosureModel.UNBOUNDED_STARLING, 2, 3),
        (PumpClosureModel.UNBOUNDED_STARLING, 3, 6),
    ],
)
def test_analytical_jacobian_closures_and_exponents(
    pump_model: PumpClosureModel, m_adh: int, n_rep: int
) -> None:
    """Verify exact 3-variable analytical Jacobian against centered FD (< 1e-7)."""
    params = BlisterParams(
        A=3.0,
        P=0.25,
        T=2.0,
        G=12.0,
        Q=0.1,
        eps=0.02,
        R_max=3.0,
        N=28,
        phi_in=0.1,
        chi_in=0.2,
        m_adh=m_adh,
        n_rep=n_rep,
        pump_model=pump_model,
        gamma_wet=2.0,
        p_stall=15.0,
    )
    grid = RadialGrid.uniform(params.R_max, params.N)
    phi = phi_profile(grid.r, params)
    chi = chi_profile(grid.r, params)
    psi = np.exp(-grid.r**2)

    rng = np.random.default_rng(77)
    # Include cells both above and below eps to exercise wet-film cutoff branches
    h = 0.015 + 0.6 * np.exp(-1.5 * grid.r**2) + 0.004 * rng.random(grid.N)
    kappa = grid.L @ h + 0.05 * rng.standard_normal(grid.N)
    p = -14.0 + 20.0 * np.exp(-grid.r**2) + 0.1 * rng.standard_normal(grid.N)
    U = np.empty(3 * grid.N, dtype=np.float64)
    U[0::3] = h
    U[1::3] = kappa
    U[2::3] = p

    c0 = 1.5
    dt = 0.01
    hist = -c0 * (h + 0.001 * rng.standard_normal(grid.N))

    _, J_sp = compute_residual_and_jacobian(U, grid, params, phi, psi, c0, hist, dt, True, chi=chi)
    assert J_sp is not None
    J_ana = J_sp.toarray()

    J_fd = np.zeros_like(J_ana)
    delta = 1e-7
    for j in range(U.size):
        step = delta * max(1.0, abs(U[j]))
        U_p, U_m = U.copy(), U.copy()
        U_p[j] += step
        U_m[j] -= step
        F_p, _ = compute_residual_and_jacobian(
            U_p, grid, params, phi, psi, c0, hist, dt, False, chi=chi
        )
        F_m, _ = compute_residual_and_jacobian(
            U_m, grid, params, phi, psi, c0, hist, dt, False, chi=chi
        )
        J_fd[:, j] = (F_p - F_m) / (2.0 * step)

    rel_err = float(np.linalg.norm(J_ana - J_fd) / np.linalg.norm(J_fd))
    assert rel_err < 1e-7, f"{pump_model} ({m_adh},{n_rep}) Jacobian rel_err={rel_err:.3e}"


def test_analytical_jacobian_4var_osmotic() -> None:
    """Verify exact 4-variable osmotic analytical Jacobian against centered FD (< 1e-7)."""
    params = BlisterParams(
        A=2.0,
        P=0.15,
        T=1.5,
        G=10.0,
        eps=0.02,
        R_max=3.0,
        N=24,
        phi_in=0.2,
        chi_in=0.3,
        osmotic=True,
        O_osm=0.25,
        O_p=0.5,
        Pe=15.0,
    )
    grid = RadialGrid.uniform(params.R_max, params.N)
    phi = phi_profile(grid.r, params)
    chi = chi_profile(grid.r, params)
    psi = np.zeros(grid.N)

    rng = np.random.default_rng(99)
    h = 0.018 + 0.7 * np.exp(-grid.r**2) + 0.005 * rng.random(grid.N)
    kappa = grid.L @ h + 0.02 * rng.standard_normal(grid.N)
    p = grid.L @ kappa + 0.05 * rng.standard_normal(grid.N)
    s = np.maximum(h - 0.015, 0.001) * (0.8 + 0.4 * rng.random(grid.N))

    U = np.empty(4 * grid.N, dtype=np.float64)
    U[0::4] = h
    U[1::4] = kappa
    U[2::4] = p
    U[3::4] = s

    c0 = 1.4
    dt = 0.008
    hist_h = -c0 * (h + 0.001 * rng.standard_normal(grid.N))
    hist_s = -c0 * (s + 0.001 * rng.standard_normal(grid.N))

    _, J_sp = compute_osmotic_residual_and_jacobian(
        U, grid, params, phi, chi, psi, c0, hist_h, hist_s, dt, True
    )
    assert J_sp is not None
    J_ana = J_sp.toarray()

    J_fd = np.zeros_like(J_ana)
    delta = 1e-7
    for j in range(U.size):
        step = delta * max(1.0, abs(U[j]))
        U_p, U_m = U.copy(), U.copy()
        U_p[j] += step
        U_m[j] -= step
        F_p, _ = compute_osmotic_residual_and_jacobian(
            U_p, grid, params, phi, chi, psi, c0, hist_h, hist_s, dt, False
        )
        F_m, _ = compute_osmotic_residual_and_jacobian(
            U_m, grid, params, phi, chi, psi, c0, hist_h, hist_s, dt, False
        )
        J_fd[:, j] = (F_p - F_m) / (2.0 * step)

    rel_err = float(np.linalg.norm(J_ana - J_fd) / np.linalg.norm(J_fd))
    assert rel_err < 1e-7, f"4-var osmotic Jacobian mismatch: rel_err={rel_err:.3e}"


def test_osmotic_solute_and_fluid_conservation_and_arrest() -> None:
    """Verify M4b solute mass conservation (< 1e-11), fluid conservation (< 1e-10), and arrest."""
    O_val = 0.25
    params = BlisterParams(
        A=1.0,
        P=0.0,
        T=0.0,
        G=20.0,
        eps=1e-2,
        R_max=4.0,
        N=250,
        osmotic=True,
        O_osm=O_val,
        O_p=0.0,
        Pe=10.0,
    )
    res = solve_blister(params, SolverConfig(t_end=5.0, dt_init=1e-6, dt_max=0.1))
    assert res.converged, res.status
    assert res.max_mass_err_rel < 1e-10
    assert res.max_solute_err_rel is not None and res.max_solute_err_rel < 1e-11
    # Residual excess volume arrests at O * V_ex(0) up to O(eps) precursor solute capacity
    v_frac = res.V_ex[-1] / res.V_ex[0]
    assert abs(v_frac - O_val) < 0.07, f"Expected V_ex/V0 ~ {O_val}, got {v_frac:.4f}"
    # Verify arrest (volume nearly stationary over the final 20% of integration time)
    idx_80 = int(np.searchsorted(res.t, 0.8 * res.t[-1]))
    assert abs(res.V_ex[-1] - res.V_ex[idx_80]) / res.V_ex[0] < 0.02


def test_model_b1_b2_equilibrium_and_eps_gamma_sensitivity() -> None:
    """Verify Model B1/B2 equilibrium stability and Model B1 eps/gamma insensitivity."""
    # Equilibrium stability
    for p in [
        BlisterParams(
            A=10.0, P=0.0, G=20.0, eps=1e-2, R_max=4.0, N=150,
            pump_model=PumpClosureModel.WET_FILM_CUTOFF,
        ),
        BlisterParams(
            A=10.0, P=0.05, G=20.0, eps=1e-2, R_max=4.0, N=150,
            pump_model=PumpClosureModel.STALL_PRESSURE, p_stall=20.0,
        ),
    ]:
        grid = RadialGrid.uniform(p.R_max, p.N)
        h_eq = solve_h_eq(phi_profile(grid.r, p), p, chi_profile(grid.r, p))
        res = solve_blister(p, SolverConfig(t_end=0.2, dt_init=1e-3, dt_max=5e-2), grid, h_eq)
        assert res.converged, res.status
        assert float(np.max(np.abs(res.snap_h[-1] - h_eq))) < 1e-11

    # Model B1 eps-sensitivity (1e-2, 5e-3, 2e-3) on uniform active adhesive blister
    t90_eps = []
    for eps, n in [(1e-2, 300), (5e-3, 450), (2e-3, 600)]:
        p = BlisterParams(
            A=1.0, P=0.0, G=20.0, eps=eps, R_max=4.0, N=n,
            pump_model=PumpClosureModel.WET_FILM_CUTOFF, gamma_wet=2.0,
        )
        res = solve_blister(p, SolverConfig(t_end=5.0, dt_init=1e-6, dt_max=0.05, stop_V_frac=0.05))
        assert res.converged and res.diagnostics["t90"] is not None
        t90_eps.append(res.diagnostics["t90"])
    assert abs(t90_eps[0] - t90_eps[2]) / t90_eps[2] < 0.15

    # Model B1 gamma-sensitivity (1.0, 2.0, 4.0)
    t90_gam = []
    for gam in [1.0, 2.0, 4.0]:
        p = BlisterParams(
            A=1.0, P=0.0, G=20.0, eps=1e-2, R_max=4.0, N=300,
            pump_model=PumpClosureModel.WET_FILM_CUTOFF, gamma_wet=gam,
        )
        res = solve_blister(p, SolverConfig(t_end=5.0, dt_init=1e-6, dt_max=0.05, stop_V_frac=0.05))
        assert res.converged and res.diagnostics["t90"] is not None
        t90_gam.append(res.diagnostics["t90"])
    assert abs(t90_gam[0] - t90_gam[2]) / t90_gam[1] < 0.25

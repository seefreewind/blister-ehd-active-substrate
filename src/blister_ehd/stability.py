"""Azimuthal linear stability analysis (M5) around evolving 1D axisymmetric base states.

Linearizes the 2D axisymmetric EHL PDE for perturbations of the form:
    h(r, theta, t) = h_0(r, t) + delta * h_tilde_m(r, t) * cos(m * theta)
for integer azimuthal wavenumber m >= 0, marching the coupled 3-variable linear system
(h_tilde_m, kappa_tilde_m, p_tilde_m) concurrently with the nonlinear base state on the
exact same adaptive BDF1/BDF2 time steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .operators import (
    RadialGrid,
    compute_residual_and_jacobian,
)
from .params import (
    BlisterParams,
    absorption_flux_and_derivs,
    chi_profile,
    initial_profile,
    p_adh,
    phi_profile,
)
from .solver import SolverConfig, _newton_solve


@dataclass
class ModeStabilityResult:
    """Time-resolved linear stability diagnostics for a single azimuthal mode m."""

    m: int
    t: np.ndarray
    amp_L2: np.ndarray  # G_m(t) = ||h_tilde(t)||_2 / ||h_tilde(0)||_2
    sigma: np.ndarray  # instantaneous growth rate d/dt ln ||h_tilde(t)||_2
    rel_amp: np.ndarray  # max|h_tilde(t)| / max(H_0(t), eps)
    G_max: float
    sigma_max: float
    rel_amp_max: float
    h_tilde_init: np.ndarray
    h_tilde_peak: np.ndarray
    t_peak: float
    h_tilde_final: np.ndarray


@dataclass
class StabilitySuiteResult:
    """Base-state trajectory plus concurrent azimuthal stability results for all requested modes."""

    converged: bool
    status: str
    grid: RadialGrid
    params: BlisterParams
    t: np.ndarray
    H0: np.ndarray
    V_ex0: np.ndarray
    modes: dict[int, ModeStabilityResult]


def _l2_norm(f: np.ndarray, grid: RadialGrid) -> float:
    """Axisymmetric area-weighted L2 norm sqrt(sum f_i^2 A_i)."""
    return float(np.sqrt(np.sum((f * f) * grid.area)))


def default_rim_perturbation(
    grid: RadialGrid, r_center: float = 0.85, width: float = 0.15, m: int = 2
) -> np.ndarray:
    """Construct a smooth unit-L2 radial bump localized near the rim, vanishing as r^m at r=0."""
    r = grid.r
    env = np.exp(-0.5 * ((r - r_center) / width) ** 2)
    if m >= 1:
        env = env * np.power(np.minimum(r / max(r_center, 0.2), 1.0), min(m, 4))
    # Smoothly vanish near R_max
    env = env * np.where(r < grid.R_max - 0.2, 1.0, 0.0)
    norm = _l2_norm(env, grid)
    if norm <= 0.0:
        raise ValueError("Initial perturbation has zero norm")
    return env / norm


def _assemble_linearized_matrix(
    U0_3var: np.ndarray,
    grid: RadialGrid,
    params: BlisterParams,
    phi: np.ndarray,
    chi: np.ndarray,
    psi: np.ndarray,
    c0: float,
    dt: float,
    m: int,
    s0: np.ndarray | None = None,
) -> sparse.csc_matrix:
    """Assemble exact 3N x 3N sparse linearized operator A_m for azimuthal mode m."""
    n = grid.N
    h0 = U0_3var[0::3]
    p0 = U0_3var[2::3]

    if params.osmotic and s0 is not None:
        # Build base 3-var Jacobian using osmotic dJ_dh, dJ_dp frozen at (h0, p0, s0)
        base_params = BlisterParams(
            A=0.0,
            P=0.0,
            T=params.T,
            G=params.G,
            G_rep=params.G_rep,
            Q=0.0,
            eps=params.eps,
            R_max=params.R_max,
            N=params.N,
            m_adh=params.m_adh,
            n_rep=params.n_rep,
        )
        _, J = compute_residual_and_jacobian(
            U0_3var, grid, base_params, phi, psi, c0, -c0 * h0, dt, True, chi=chi
        )
        assert J is not None
        _, dJ_dh, dJ_dp, _ = absorption_flux_and_derivs(h0, p0, phi, chi, params, s=s0)
        idx = np.arange(n, dtype=np.int32)
        extra = sparse.coo_matrix(
            (
                np.concatenate([dt * dJ_dh, dt * dJ_dp]),
                (
                    np.concatenate([3 * idx + 2, 3 * idx + 2]),
                    np.concatenate([3 * idx, 3 * idx + 2]),
                ),
            ),
            shape=(3 * n, 3 * n),
        ).tocsc()
        J = (J + extra).tocsc()
    else:
        _, J = compute_residual_and_jacobian(
            U0_3var, grid, params, phi, psi, c0, -c0 * h0, dt, True, chi=chi
        )
        assert J is not None

    if m == 0:
        return J

    # Add azimuthal -m^2/r^2 terms:
    # F1: kappa - (L_r - m^2/r^2) h  -> +m^2/r^2 on (3i, 3i)
    # F2: p - (L_r - m^2/r^2) kappa  -> +m^2/r^2 on (3i+1, 3i+1)
    # F3: ... + dt * (m^2/r^2) * h0^3 * p -> +dt*(m^2/r^2)*h0^3 on (3i+2, 3i+2)
    m2_inv_r2 = (float(m * m)) / (grid.r * grid.r)
    idx = np.arange(n, dtype=np.int32)
    rows = np.concatenate([3 * idx, 3 * idx + 1, 3 * idx + 2])
    cols = np.concatenate([3 * idx, 3 * idx + 1, 3 * idx + 2])
    vals = np.concatenate([m2_inv_r2, m2_inv_r2, dt * m2_inv_r2 * (h0**3)])
    dJ = sparse.coo_matrix((vals, (rows, cols)), shape=(3 * n, 3 * n)).tocsc()
    return (J + dJ).tocsc()


def run_azimuthal_stability(
    params: BlisterParams,
    modes: list[int],
    cfg: SolverConfig | None = None,
    grid: RadialGrid | None = None,
    pert_init: dict[int, np.ndarray] | None = None,
    r_pert: float = 0.85,
    w_pert: float = 0.15,
    h0_override: np.ndarray | None = None,
) -> StabilitySuiteResult:
    """March axisymmetric base state and linearized azimuthal modes m concurrently."""
    if cfg is None:
        cfg = SolverConfig()
    if grid is None:
        grid = RadialGrid.uniform(params.R_max, params.N)

    stride = 4 if params.osmotic else 3
    phi = phi_profile(grid.r, params)
    chi = chi_profile(grid.r, params)
    h0, h_eq = initial_profile(grid.r, params)
    if h0_override is not None:
        h0 = np.asarray(h0_override, dtype=np.float64).copy()

    kappa0 = grid.L @ h0
    p0 = grid.L @ kappa0 - params.T * kappa0 + p_adh(h0, params)

    U_curr = np.empty(stride * grid.N, dtype=np.float64)
    U_curr[0::stride] = h0
    U_curr[1::stride] = kappa0
    U_curr[2::stride] = p0
    if params.osmotic:
        s0 = np.maximum(h0 - params.eps, 0.0)
        U_curr[3::4] = s0

    def eval_psi(t_val: float) -> np.ndarray:
        if params.Q == 0.0 or params.psi_fn is None:
            return np.zeros(grid.N, dtype=np.float64)
        return np.asarray(params.psi_fn(grid.r, t_val), dtype=np.float64)

    V_ex_0 = float(np.sum(np.maximum(h0 - h_eq, 0.0) * grid.area))

    # Initialize perturbation states for each mode m
    h_tilde_curr: dict[int, np.ndarray] = {}
    h_tilde_prev: dict[int, np.ndarray | None] = {}
    h_tilde_init_map: dict[int, np.ndarray] = {}
    norm0_map: dict[int, float] = {}
    amp_lists: dict[int, list[float]] = {}
    sigma_lists: dict[int, list[float]] = {}
    rel_lists: dict[int, list[float]] = {}
    peak_amp: dict[int, float] = {}
    peak_t: dict[int, float] = {}
    peak_prof: dict[int, np.ndarray] = {}

    H0_init = max(float(h0[0] - h_eq[0]), params.eps)
    for m in modes:
        if pert_init is not None and m in pert_init:
            ht = np.asarray(pert_init[m], dtype=np.float64).copy()
        else:
            ht = default_rim_perturbation(grid, r_center=r_pert, width=w_pert, m=m)
        n0 = _l2_norm(ht, grid)
        h_tilde_curr[m] = ht
        h_tilde_prev[m] = None
        h_tilde_init_map[m] = ht.copy()
        norm0_map[m] = n0
        amp_lists[m] = [1.0]
        sigma_lists[m] = [0.0]
        rel_lists[m] = [float(np.max(np.abs(ht))) / H0_init]
        peak_amp[m] = 1.0
        peak_t[m] = 0.0
        peak_prof[m] = ht.copy()

    t_list = [0.0]
    H0_list = [float(h0[0] - h_eq[0])]
    V_ex_list = [V_ex_0]

    t = 0.0
    dt = min(cfg.dt_init, cfg.dt_max, cfg.t_end)
    dt_prev: float | None = None
    h_prev: np.ndarray | None = None
    s_prev: np.ndarray | None = None
    U_prev: np.ndarray | None = None

    n_steps = 0
    converged = True
    status = "OK"

    while t < cfg.t_end - 1e-14 and n_steps < cfg.max_steps:
        dt_step = min(dt, cfg.t_end - t)
        t_next = t + dt_step
        psi_next = eval_psi(t_next)
        h_curr = U_curr[0::stride]
        s_curr = U_curr[3::4] if params.osmotic else None

        use_bdf2_now = cfg.use_bdf2 and (h_prev is not None) and (dt_prev is not None)
        if use_bdf2_now:
            rho = dt_step / dt_prev
            c0 = (1.0 + 2.0 * rho) / (1.0 + rho)
            hist_h = -(1.0 + rho) * h_curr + (rho * rho / (1.0 + rho)) * h_prev
            if params.osmotic:
                assert s_curr is not None and s_prev is not None
                hist_s = -(1.0 + rho) * s_curr + (rho * rho / (1.0 + rho)) * s_prev
            else:
                hist_s = None
            U_guess = U_curr + rho * (U_curr - U_prev)
            if np.min(U_guess[0::stride]) <= 2.0 * cfg.min_h_factor * params.eps:
                U_guess = U_curr.copy()
        else:
            rho = 0.0
            c0 = 1.0
            hist_h = -h_curr
            hist_s = -s_curr if s_curr is not None else None
            U_guess = U_curr.copy()

        ok, U_next, n_iter, _ = _newton_solve(
            U_guess, grid, params, phi, chi, psi_next, c0, hist_h, hist_s, dt_step, cfg
        )
        if not ok and use_bdf2_now:
            use_bdf2_now = False
            c0 = 1.0
            hist_h = -h_curr
            hist_s = -s_curr if s_curr is not None else None
            ok, U_next, n_iter, _ = _newton_solve(
                U_curr, grid, params, phi, chi, psi_next, c0, hist_h, hist_s, dt_step, cfg
            )

        if not ok:
            dt = dt_step * cfg.shrink_factor
            if dt < cfg.dt_min:
                converged = False
                status = f"CONVERGENCE_FAILURE at t={t:.4e}"
                break
            continue

        # Base state accepted: extract 3-var state (h, kappa, p) at t_next
        h_next = U_next[0::stride]
        k_next = U_next[1::stride]
        p_next = U_next[2::stride]
        s_next = U_next[3::4] if params.osmotic else None
        U0_3var = np.empty(3 * grid.N, dtype=np.float64)
        U0_3var[0::3] = h_next
        U0_3var[1::3] = k_next
        U0_3var[2::3] = p_next

        H0_next = max(float(h_next[0] - h_eq[0]), params.eps)

        # Advance each azimuthal mode m with the exact same BDF coefficients (c0, rho)
        for m in modes:
            A_m = _assemble_linearized_matrix(
                U0_3var, grid, params, phi, chi, psi_next, c0, dt_step, m, s0=s_next
            )
            rhs = np.zeros(3 * grid.N, dtype=np.float64)
            ht_c = h_tilde_curr[m]
            ht_p = h_tilde_prev[m]
            if use_bdf2_now and ht_p is not None:
                rhs[2::3] = (1.0 + rho) * ht_c - (rho * rho / (1.0 + rho)) * ht_p
            else:
                rhs[2::3] = ht_c
            Ut_next = spsolve(A_m, rhs)
            ht_next = Ut_next[0::3]

            norm_prev = _l2_norm(ht_c, grid)
            norm_next = _l2_norm(ht_next, grid)
            amp = norm_next / norm0_map[m]
            sig = (
                float(np.log(max(norm_next, 1e-300) / max(norm_prev, 1e-300)) / dt_step)
                if norm_prev > 1e-300
                else 0.0
            )
            rel = float(np.max(np.abs(ht_next))) / H0_next

            h_tilde_prev[m] = ht_c
            h_tilde_curr[m] = ht_next
            amp_lists[m].append(amp)
            sigma_lists[m].append(sig)
            rel_lists[m].append(rel)
            if amp > peak_amp[m]:
                peak_amp[m] = amp
                peak_t[m] = t_next
                peak_prof[m] = ht_next.copy()

        # Advance base state history
        h_prev = h_curr.copy()
        if s_curr is not None:
            s_prev = s_curr.copy()
        U_prev = U_curr.copy()
        U_curr = U_next
        dt_prev = dt_step
        t = t_next
        n_steps += 1

        V_ex_next = float(np.sum(np.maximum(h_next - h_eq, 0.0) * grid.area))
        t_list.append(t)
        H0_list.append(float(h_next[0] - h_eq[0]))
        V_ex_list.append(V_ex_next)

        if cfg.stop_V_frac is not None and V_ex_0 > 0.0 and (V_ex_next / V_ex_0) <= cfg.stop_V_frac:
            status = "STOPPED_V_FRAC"
            break

        if n_iter <= 4:
            dt = min(dt_step * cfg.growth_factor, cfg.dt_max)
        elif n_iter >= 8:
            dt = max(dt_step * 0.8, cfg.dt_min)
        else:
            dt = min(dt_step, cfg.dt_max)

    t_arr = np.array(t_list, dtype=np.float64)
    mode_results: dict[int, ModeStabilityResult] = {}
    for m in modes:
        amp_a = np.array(amp_lists[m], dtype=np.float64)
        sig_a = np.array(sigma_lists[m], dtype=np.float64)
        rel_a = np.array(rel_lists[m], dtype=np.float64)
        mode_results[m] = ModeStabilityResult(
            m=m,
            t=t_arr,
            amp_L2=amp_a,
            sigma=sig_a,
            rel_amp=rel_a,
            G_max=float(np.max(amp_a)),
            sigma_max=float(np.max(sig_a[1:])) if sig_a.size > 1 else 0.0,
            rel_amp_max=float(np.max(rel_a)),
            h_tilde_init=h_tilde_init_map[m],
            h_tilde_peak=peak_prof[m],
            t_peak=peak_t[m],
            h_tilde_final=h_tilde_curr[m].copy(),
        )

    return StabilitySuiteResult(
        converged=converged,
        status=status,
        grid=grid,
        params=params,
        t=t_arr,
        H0=np.array(H0_list, dtype=np.float64),
        V_ex0=np.array(V_ex_list, dtype=np.float64),
        modes=mode_results,
    )

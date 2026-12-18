"""Coupled 3- or 4-variable sparse implicit Newton-BDF2 adaptive solver for blister EHL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import spsolve

from .metrics import (
    compute_diagnostics,
    effective_radius,
    excess_volume,
    minimum_neck_thickness,
    total_volume,
)
from .operators import (
    RadialGrid,
    compute_osmotic_residual_and_jacobian,
    compute_residual_and_jacobian,
    radial_flux,
)
from .params import (
    BlisterParams,
    absorption_flux_and_derivs,
    chi_profile,
    initial_profile,
    p_adh,
    phi_profile,
)


@dataclass
class SolverConfig:
    """Configuration for the adaptive variable-step BDF2 + damped Newton solver."""

    t_end: float = 10.0
    dt_init: float = 1e-6
    dt_min: float = 1e-12
    dt_max: float = 1e-1
    newton_tol: float = 1e-10
    newton_max_iter: int = 12
    max_steps: int = 20000
    growth_factor: float = 1.25
    shrink_factor: float = 0.5
    min_h_factor: float = 0.1  # strict positivity safeguard: h_i > min_h_factor * eps
    stop_V_frac: float | None = None  # optional early stop once V_ex / V_ex(0) <= stop_V_frac
    save_times: list[float] | None = None
    max_snapshots: int = 40
    use_bdf2: bool = True
    neck_r_min: float = 0.1


@dataclass
class SimulationResult:
    """Container for time series, snapshots, mass-conservation audit, and convergence status."""

    converged: bool
    status: str
    params: BlisterParams
    grid: RadialGrid
    h_eq: np.ndarray
    t: np.ndarray
    H: np.ndarray
    R_eff: np.ndarray
    R_fixed: np.ndarray
    V_ex: np.ndarray
    V_tot: np.ndarray
    h_min: np.ndarray
    r_min: np.ndarray
    mass_err_abs: np.ndarray
    mass_err_rel: np.ndarray
    mass_err_trap_rel: np.ndarray
    max_mass_err_rel: float
    snap_t: np.ndarray
    snap_h: np.ndarray
    snap_p: np.ndarray
    snap_q: np.ndarray
    n_steps: int
    n_rejected: int
    diagnostics: dict[str, Any]
    # Optional solute/osmotic fields (populated when params.osmotic=True)
    M_sol: np.ndarray | None = None
    max_solute_err_rel: float | None = None
    snap_s: np.ndarray | None = None
    snap_c: np.ndarray | None = None


def _scaled_residual_vec(F: np.ndarray, s1: float, s2: float, stride: int) -> np.ndarray:
    """Return block-scaled residual vector for DAE-consistent line search."""
    Fs = F.copy()
    Fs[0::stride] /= s1
    Fs[1::stride] /= s2
    return Fs


def _scaled_residual_norm(F: np.ndarray, U: np.ndarray, stride: int) -> float:
    """Compute component-scaled infinity norm of the coupled residual."""
    r1 = float(np.max(np.abs(F[0::stride]))) / max(1.0, float(np.max(np.abs(U[1::stride]))))
    r2 = float(np.max(np.abs(F[1::stride]))) / max(1.0, float(np.max(np.abs(U[2::stride]))))
    r3 = float(np.max(np.abs(F[2::stride])))
    if stride == 4:
        r4 = float(np.max(np.abs(F[3::stride])))
        return max(r1, r2, r3, r4)
    return max(r1, r2, r3)


def _newton_solve(
    U_init: np.ndarray,
    grid: RadialGrid,
    params: BlisterParams,
    phi: np.ndarray,
    chi: np.ndarray,
    psi: np.ndarray,
    c0: float,
    hist_h: np.ndarray,
    hist_s: np.ndarray | None,
    dt: float,
    cfg: SolverConfig,
) -> tuple[bool, np.ndarray, int, float]:
    """Solve F(U) = 0 with damped Newton-Raphson and DAE-scaled Armijo backtracking."""
    stride = 4 if params.osmotic else 3
    h_floor = cfg.min_h_factor * params.eps
    U = U_init.copy()

    def eval_system(U_vec: np.ndarray, need_jac: bool):
        if params.osmotic:
            assert hist_s is not None
            return compute_osmotic_residual_and_jacobian(
                U_vec, grid, params, phi, chi, psi, c0, hist_h, hist_s, dt, need_jac
            )
        return compute_residual_and_jacobian(
            U_vec, grid, params, phi, psi, c0, hist_h, dt, need_jac, chi=chi
        )

    F, J = eval_system(U, True)
    res_norm = _scaled_residual_norm(F, U, stride)
    if not np.isfinite(res_norm):
        return False, U, 0, res_norm

    for it in range(1, cfg.newton_max_iter + 1):
        if res_norm < cfg.newton_tol:
            return True, U, it - 1, res_norm

        try:
            dU = spsolve(J, -F)
        except Exception:
            return False, U, it, res_norm

        if not np.all(np.isfinite(dU)):
            return False, U, it, res_norm

        # Enforce positivity safeguard h + lam * dh > h_floor
        h = U[0::stride]
        dh = dU[0::stride]
        lam = 1.0
        neg_mask = dh < 0.0
        if np.any(neg_mask):
            max_lam = np.min((h[neg_mask] - h_floor) / (-dh[neg_mask]))
            if max_lam <= 0.0:
                return False, U, it, res_norm
            if max_lam < 1.0:
                lam = 0.95 * float(max_lam)

        s1 = max(1.0, float(np.max(np.abs(U[1::stride]))))
        s2 = max(1.0, float(np.max(np.abs(U[2::stride]))))
        Fs = _scaled_residual_vec(F, s1, s2, stride)
        f2 = float(np.dot(Fs, Fs))

        accepted = False
        U_new = U
        F_new = F
        for ls_it in range(12):
            U_try = U + lam * dU
            if np.min(U_try[0::stride]) <= h_floor:
                lam *= 0.5
                continue
            F_try, _ = eval_system(U_try, False)
            Fs_try = _scaled_residual_vec(F_try, s1, s2, stride)
            f2_try = float(np.dot(Fs_try, Fs_try))
            r_try = _scaled_residual_norm(F_try, U_try, stride)
            allow_first = it == 1 and ls_it == 0 and np.isfinite(r_try) and r_try < 1e-1
            if np.isfinite(f2_try) and (
                f2_try <= (1.0 - 1e-4 * lam) * f2 or r_try < cfg.newton_tol or allow_first
            ):
                U_new = U_try
                F_new = F_try
                accepted = True
                break
            lam *= 0.5

        if not accepted:
            return False, U, it, res_norm

        U = U_new
        res_norm = _scaled_residual_norm(F_new, U, stride)
        if res_norm < cfg.newton_tol:
            return True, U, it, res_norm

        _, J = eval_system(U, True)
        F = F_new

    return res_norm < cfg.newton_tol, U, cfg.newton_max_iter, res_norm


def solve_blister(
    params: BlisterParams,
    cfg: SolverConfig | None = None,
    grid: RadialGrid | None = None,
    h0_override: np.ndarray | None = None,
    s0_override: np.ndarray | None = None,
) -> SimulationResult:
    """Integrate the 1D axisymmetric blister EHL PDE using adaptive sparse BDF2."""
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
        if s0_override is not None:
            s0 = np.asarray(s0_override, dtype=np.float64).copy()
        else:
            s0 = np.maximum(h0 - params.eps, 0.0)
        U_curr[3::4] = s0
    else:
        s0 = None

    def eval_psi(t_val: float) -> np.ndarray:
        if params.Q == 0.0 or params.psi_fn is None:
            return np.zeros(grid.N, dtype=np.float64)
        return np.asarray(params.psi_fn(grid.r, t_val), dtype=np.float64)

    def eval_sink(
        h_vec: np.ndarray, p_vec: np.ndarray, psi_vec: np.ndarray, s_vec: np.ndarray | None
    ) -> float:
        J_abs, _, _, _ = absorption_flux_and_derivs(h_vec, p_vec, phi, chi, params, s=s_vec)
        return float(np.sum((J_abs - params.Q * psi_vec) * grid.area))

    psi0 = eval_psi(0.0)
    S_curr = eval_sink(h0, p0, psi0, s0)
    V_tot_0 = total_volume(h0, grid)
    V_ex_0 = excess_volume(h0, h_eq, grid)
    V_ref = max(V_tot_0, 1e-12)

    M_sol_0 = float(np.sum(s0 * grid.area)) if s0 is not None else 0.0
    M_ref = max(M_sol_0, 1e-12)

    # Time series buffers
    t_list = [0.0]
    H_list = [float(h0[0] - h_eq[0])]
    R_eff_0 = effective_radius(h0, h_eq, grid.r, params.eps, mode="relative")
    R_fix_0 = effective_radius(h0, h_eq, grid.r, params.eps, mode="fixed")
    hmin_0, rmin_0 = minimum_neck_thickness(h0, h_eq, grid.r, R_eff_0, cfg.neck_r_min)
    R_eff_list = [R_eff_0]
    R_fix_list = [R_fix_0]
    V_ex_list = [V_ex_0]
    V_tot_list = [V_tot_0]
    h_min_list = [hmin_0]
    r_min_list = [rmin_0]
    mass_err_abs_list = [0.0]
    mass_err_rel_list = [0.0]
    mass_err_trap_rel_list = [0.0]
    M_sol_list: list[float] = [M_sol_0] if params.osmotic else []
    sol_err_rel_list: list[float] = [0.0] if params.osmotic else []

    # Snapshot schedule
    snap_t_list = [0.0]
    snap_h_list = [h0.copy()]
    snap_p_list = [p0.copy()]
    snap_q_list = [radial_flux(h0, p0, grid)]
    snap_s_list: list[np.ndarray] = [s0.copy()] if s0 is not None else []
    snap_c_list: list[np.ndarray] = [(s0 / h0).copy()] if s0 is not None else []

    if cfg.save_times is not None:
        save_targets = sorted(t_val for t_val in cfg.save_times if 0.0 < t_val <= cfg.t_end)
    else:
        log_pts = np.geomspace(
            max(cfg.dt_init * 10.0, 1e-5), cfg.t_end, max(cfg.max_snapshots - 1, 2)
        )
        save_targets = [float(x) for x in log_pts]
    next_snap_idx = 0

    t = 0.0
    dt = min(cfg.dt_init, cfg.dt_max, cfg.t_end)
    dt_prev: float | None = None
    h_prev: np.ndarray | None = None
    s_prev: np.ndarray | None = None
    U_prev: np.ndarray | None = None

    I_bdf = 0.0
    I_bdf_prev = 0.0
    I_trap = 0.0

    n_steps = 0
    n_rejected = 0
    converged = True
    status = "OK"

    while t < cfg.t_end - 1e-14 and n_steps < cfg.max_steps:
        dt_step = min(dt, cfg.t_end - t)
        hit_save = False
        if cfg.save_times is not None and next_snap_idx < len(save_targets):
            target_t = save_targets[next_snap_idx]
            if t + dt_step >= target_t - 1e-13:
                dt_step = max(target_t - t, cfg.dt_min)
                hit_save = True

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
            n_rejected += 1
            dt = dt_step * cfg.shrink_factor
            if dt < cfg.dt_min:
                converged = False
                status = f"CONVERGENCE_FAILURE: dt < dt_min ({cfg.dt_min:.2e}) at t={t:.4e}"
                break
            continue

        # Accept step
        h_next = U_next[0::stride]
        p_next = U_next[2::stride]
        s_next = U_next[3::4] if params.osmotic else None
        S_next = eval_sink(h_next, p_next, psi_next, s_next)

        if use_bdf2_now:
            I_bdf_new = (
                I_bdf
                + ((1.0 + rho) / (1.0 + 2.0 * rho)) * dt_step * S_next
                + ((rho * rho) / (1.0 + 2.0 * rho)) * (I_bdf - I_bdf_prev)
            )
        else:
            I_bdf_new = I_bdf + dt_step * S_next

        I_trap_new = I_trap + 0.5 * dt_step * (S_curr + S_next)

        V_tot_next = total_volume(h_next, grid)
        V_ex_next = excess_volume(h_next, h_eq, grid)
        m_err_abs = abs((V_tot_next - V_tot_0) + I_bdf_new)
        m_err_rel = m_err_abs / V_ref
        m_err_trap_rel = abs((V_tot_next - V_tot_0) + I_trap_new) / V_ref

        h_prev = h_curr.copy()
        if s_curr is not None:
            s_prev = s_curr.copy()
        U_prev = U_curr.copy()
        U_curr = U_next
        I_bdf_prev = I_bdf
        I_bdf = I_bdf_new
        I_trap = I_trap_new
        S_curr = S_next
        dt_prev = dt_step
        t = t_next
        n_steps += 1

        R_eff_next = effective_radius(h_next, h_eq, grid.r, params.eps, mode="relative")
        R_fix_next = effective_radius(h_next, h_eq, grid.r, params.eps, mode="fixed")
        hmin_next, rmin_next = minimum_neck_thickness(
            h_next, h_eq, grid.r, R_eff_next, cfg.neck_r_min
        )

        t_list.append(t)
        H_list.append(float(h_next[0] - h_eq[0]))
        R_eff_list.append(R_eff_next)
        R_fix_list.append(R_fix_next)
        V_ex_list.append(V_ex_next)
        V_tot_list.append(V_tot_next)
        h_min_list.append(hmin_next)
        r_min_list.append(rmin_next)
        mass_err_abs_list.append(m_err_abs)
        mass_err_rel_list.append(m_err_rel)
        mass_err_trap_rel_list.append(m_err_trap_rel)

        if s_next is not None:
            M_sol_next = float(np.sum(s_next * grid.area))
            M_sol_list.append(M_sol_next)
            sol_err_rel_list.append(abs(M_sol_next - M_sol_0) / M_ref)

        if next_snap_idx < len(save_targets) and (
            hit_save or t >= save_targets[next_snap_idx] - 1e-13
        ):
            snap_t_list.append(t)
            snap_h_list.append(h_next.copy())
            snap_p_list.append(p_next.copy())
            snap_q_list.append(radial_flux(h_next, p_next, grid))
            if s_next is not None:
                snap_s_list.append(s_next.copy())
                snap_c_list.append((s_next / h_next).copy())
            while next_snap_idx < len(save_targets) and t >= save_targets[next_snap_idx] - 1e-13:
                next_snap_idx += 1

        if cfg.stop_V_frac is not None and V_ex_0 > 0.0 and (V_ex_next / V_ex_0) <= cfg.stop_V_frac:
            if snap_t_list[-1] < t - 1e-14:
                snap_t_list.append(t)
                snap_h_list.append(h_next.copy())
                snap_p_list.append(p_next.copy())
                snap_q_list.append(radial_flux(h_next, p_next, grid))
                if s_next is not None:
                    snap_s_list.append(s_next.copy())
                    snap_c_list.append((s_next / h_next).copy())
            status = "STOPPED_V_FRAC"
            break

        if not hit_save:
            if n_iter <= 4:
                dt = min(dt_step * cfg.growth_factor, cfg.dt_max)
            elif n_iter >= 8:
                dt = max(dt_step * 0.8, cfg.dt_min)
            else:
                dt = min(dt_step, cfg.dt_max)

    if converged and t < cfg.t_end - 1e-12 and status == "OK":
        converged = False
        status = f"MAX_STEPS_EXCEEDED: reached t={t:.4e} < t_end={cfg.t_end:.4e} in {n_steps} steps"

    if snap_t_list[-1] < t - 1e-14:
        h_fin = U_curr[0::stride]
        p_fin = U_curr[2::stride]
        snap_t_list.append(t)
        snap_h_list.append(h_fin.copy())
        snap_p_list.append(p_fin.copy())
        snap_q_list.append(radial_flux(h_fin, p_fin, grid))
        if params.osmotic:
            s_fin = U_curr[3::4]
            snap_s_list.append(s_fin.copy())
            snap_c_list.append((s_fin / h_fin).copy())

    t_arr = np.array(t_list, dtype=np.float64)
    H_arr = np.array(H_list, dtype=np.float64)
    R_eff_arr = np.array(R_eff_list, dtype=np.float64)
    R_fix_arr = np.array(R_fix_list, dtype=np.float64)
    V_ex_arr = np.array(V_ex_list, dtype=np.float64)
    V_tot_arr = np.array(V_tot_list, dtype=np.float64)
    h_min_arr = np.array(h_min_list, dtype=np.float64)
    r_min_arr = np.array(r_min_list, dtype=np.float64)
    m_abs_arr = np.array(mass_err_abs_list, dtype=np.float64)
    m_rel_arr = np.array(mass_err_rel_list, dtype=np.float64)
    m_trap_arr = np.array(mass_err_trap_rel_list, dtype=np.float64)

    diags = compute_diagnostics(t_arr, V_ex_arr, H_arr, R_eff_arr, h_min_arr, params.eps)
    diags["max_mass_err_rel"] = float(np.max(m_rel_arr))
    diags["max_mass_err_trap_rel"] = float(np.max(m_trap_arr))
    diags["n_steps"] = n_steps
    diags["n_rejected"] = n_rejected
    diags["t_final"] = float(t)

    max_sol_err: float | None = None
    if params.osmotic:
        max_sol_err = float(np.max(sol_err_rel_list))
        diags["max_solute_err_rel"] = max_sol_err
        diags["M_sol_0"] = M_sol_0
        diags["M_sol_end"] = M_sol_list[-1]

    return SimulationResult(
        converged=converged,
        status=status,
        params=params,
        grid=grid,
        h_eq=h_eq,
        t=t_arr,
        H=H_arr,
        R_eff=R_eff_arr,
        R_fixed=R_fix_arr,
        V_ex=V_ex_arr,
        V_tot=V_tot_arr,
        h_min=h_min_arr,
        r_min=r_min_arr,
        mass_err_abs=m_abs_arr,
        mass_err_rel=m_rel_arr,
        mass_err_trap_rel=m_trap_arr,
        max_mass_err_rel=float(np.max(m_rel_arr)),
        snap_t=np.array(snap_t_list, dtype=np.float64),
        snap_h=np.array(snap_h_list, dtype=np.float64),
        snap_p=np.array(snap_p_list, dtype=np.float64),
        snap_q=np.array(snap_q_list, dtype=np.float64),
        n_steps=n_steps,
        n_rejected=n_rejected,
        diagnostics=diags,
        M_sol=np.array(M_sol_list, dtype=np.float64) if params.osmotic else None,
        max_solute_err_rel=max_sol_err,
        snap_s=np.array(snap_s_list, dtype=np.float64) if params.osmotic else None,
        snap_c=np.array(snap_c_list, dtype=np.float64) if params.osmotic else None,
    )

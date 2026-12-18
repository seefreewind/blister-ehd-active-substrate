"""Dimensionless parameters, disjoining pressure, active-pumping closures, and equilibrium."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np


class PumpClosureModel(str, Enum):
    """Active-pumping closure models for thin-film absorption."""

    UNBOUNDED_STARLING = "unbounded_starling"
    WET_FILM_CUTOFF = "wet_film_cutoff"
    STALL_PRESSURE = "stall_pressure"


@dataclass(frozen=True)
class BlisterParams:
    """Dimensionless physical and domain parameters for the axisymmetric blister EHL PDE.

    Governing PDE:
        dh/dt = (1/r) d/dr (r h^3 dp/dr) - J_abs(h, p, c) + Q * psi(r, t)
        p = nabla^4 h - T * nabla^2 h + p_adh(h)
        p_adh(h) = (C_mn / eps) * [G * (eps / h)^m - G_rep * (eps / h)^n]
        C_mn = (m - 1) * (n - 1) / (n - m)
    """

    A: float = 0.0
    P: float = 1.0
    T: float = 0.0
    G: float = 0.0
    G_rep: float | None = None
    Q: float = 0.0
    eps: float = 1e-2
    R_max: float = 4.0
    N: int = 400
    # Spatial heterogeneity profiles phi(r) (active pump) and chi(r) (passive permeability)
    phi_in: float = 1.0
    chi_in: float = 1.0
    r_d: float = 0.5
    w_d: float = 0.05
    # Disjoining potential exponents (n > m > 1); Gate 0 default is (m=3, n=4) -> C_34 = 6
    m_adh: int = 3
    n_rep: int = 4
    # Active-pumping closure model and parameters
    pump_model: PumpClosureModel = PumpClosureModel.UNBOUNDED_STARLING
    gamma_wet: float = 2.0  # Model B1 wet-film cutoff transition width in units of eps
    p_stall: float = 20.0  # Model B2 thermodynamic pump stall pressure
    w_p: float | None = None  # Model B2 transition width (defaults to 0.1 * p_stall)
    # Optional coupled solute / osmotic arrest parameters (M4b)
    osmotic: bool = False
    O_osm: float = 0.0  # active-pump osmotic feedback O
    O_p: float = 0.0  # passive Starling osmotic feedback O_p
    Pe: float = 10.0  # solute Peclet number
    psi_fn: Callable[[np.ndarray, float], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if self.eps <= 0.0:
            raise ValueError(f"eps must be positive, got {self.eps}")
        if self.R_max <= 1.0:
            raise ValueError(f"R_max must be > 1.0, got {self.R_max}")
        if self.N < 16:
            raise ValueError(f"N must be >= 16, got {self.N}")
        if self.P < 0.0 or self.A < 0.0 or self.G < 0.0:
            raise ValueError("A, P, and G must be non-negative")
        if self.w_d <= 0.0:
            raise ValueError(f"w_d must be positive, got {self.w_d}")
        if not (self.n_rep > self.m_adh > 1):
            raise ValueError(
                f"Disjoining exponents must satisfy n_rep > m_adh > 1, "
                f"got ({self.m_adh}, {self.n_rep})"
            )
        if self.gamma_wet <= 0.0:
            raise ValueError(f"gamma_wet must be positive, got {self.gamma_wet}")
        if self.p_stall <= 0.0:
            raise ValueError(f"p_stall must be positive, got {self.p_stall}")
        if self.osmotic and self.Pe <= 0.0:
            raise ValueError(f"Pe must be positive when osmotic=True, got {self.Pe}")


def c_mn(params: BlisterParams) -> float:
    """Return disjoining prefactor C_mn = (m - 1)(n - 1) / (n - m)."""
    m, n = params.m_adh, params.n_rep
    return float((m - 1) * (n - 1)) / float(n - m)


def effective_w_p(params: BlisterParams) -> float:
    """Return effective transition width w_p for STALL_PRESSURE closure."""
    if params.w_p is not None:
        return float(params.w_p)
    return 0.1 * float(params.p_stall)


def effective_g_rep(params: BlisterParams) -> float:
    """Return the effective steric repulsion coefficient G_rep."""
    if params.G_rep is not None:
        return float(params.G_rep)
    if params.G > 0.0:
        return float(params.G)
    cmn = c_mn(params)
    if params.pump_model == PumpClosureModel.WET_FILM_CUTOFF:
        # Wet-film cutoff vanishes identically at h <= eps; no steric floor needed unless P > 0
        # causes a biharmonic trough, where a tiny floor keeps h > 0 without swelling.
        return 0.0 if params.P == 0.0 else 1e-4
    if params.pump_model == PumpClosureModel.STALL_PRESSURE:
        if params.A > 0.0 and params.P > 0.0:
            p_scale = min(params.p_stall, params.A / params.P)
            return float(params.eps * p_scale / cmn)
        return 1e-4 if params.P > 0.0 else 0.0
    # UNBOUNDED_STARLING
    if params.A > 0.0 and params.P > 0.0:
        return float(params.eps * params.A / (cmn * params.P))
    return 0.0


def phi_profile(r: np.ndarray, params: BlisterParams) -> np.ndarray:
    """Evaluate spatial active-pumping activity profile phi(r)."""
    r_arr = np.asarray(r, dtype=np.float64)
    if params.phi_in == 1.0:
        return np.ones_like(r_arr)
    arg = (r_arr - params.r_d) / params.w_d
    return params.phi_in + (1.0 - params.phi_in) * 0.5 * (1.0 + np.tanh(arg))


def chi_profile(r: np.ndarray, params: BlisterParams) -> np.ndarray:
    """Evaluate spatial passive-permeability profile chi(r)."""
    r_arr = np.asarray(r, dtype=np.float64)
    if params.chi_in == 1.0:
        return np.ones_like(r_arr)
    arg = (r_arr - params.r_d) / params.w_d
    return params.chi_in + (1.0 - params.chi_in) * 0.5 * (1.0 + np.tanh(arg))


def p_adh(h: np.ndarray, params: BlisterParams) -> np.ndarray:
    """Evaluate generalized disjoining/adhesion pressure p_adh(h)."""
    g_rep = effective_g_rep(params)
    if params.G == 0.0 and g_rep == 0.0:
        return np.zeros_like(h, dtype=np.float64)
    inv = params.eps / h
    cmn = c_mn(params)
    return (cmn / params.eps) * (
        params.G * np.power(inv, params.m_adh) - g_rep * np.power(inv, params.n_rep)
    )


def dp_adh_dh(h: np.ndarray, params: BlisterParams) -> np.ndarray:
    """Evaluate exact derivative d(p_adh)/dh."""
    g_rep = effective_g_rep(params)
    if params.G == 0.0 and g_rep == 0.0:
        return np.zeros_like(h, dtype=np.float64)
    inv = params.eps / h
    cmn = c_mn(params)
    return (cmn / (params.eps * h)) * (
        -params.m_adh * params.G * np.power(inv, params.m_adh)
        + params.n_rep * g_rep * np.power(inv, params.n_rep)
    )


def wet_film_gate(h: np.ndarray, params: BlisterParams) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate C^1 wet-film cutoff g(h) and dg/dh, strictly zero for h <= eps."""
    h_arr = np.asarray(h, dtype=np.float64)
    g = np.zeros_like(h_arr)
    dg = np.zeros_like(h_arr)
    mask = h_arr > params.eps
    if np.any(mask):
        d = h_arr[mask] - params.eps
        w2 = (params.gamma_wet * params.eps) ** 2
        d2 = d * d
        denom = d2 + w2
        g[mask] = d2 / denom
        dg[mask] = (2.0 * d * w2) / (denom * denom)
    return g, dg


def stall_gate(p: np.ndarray, params: BlisterParams) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth thermodynamic stall-pressure cutoff S(p) and dS/dp."""
    p_arr = np.asarray(p, dtype=np.float64)
    wp = effective_w_p(params)
    z = np.clip((p_arr + params.p_stall) / wp, -40.0, 40.0)
    th = np.tanh(z)
    S = 0.5 * (1.0 + th)
    dS = (0.5 / wp) * (1.0 - th * th)
    return S, dS


def absorption_flux_and_derivs(
    h: np.ndarray,
    p: np.ndarray,
    phi: np.ndarray,
    chi: np.ndarray,
    params: BlisterParams,
    s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute J_abs and exact derivatives (dJ/dh, dJ/dp, dJ/ds)."""
    if params.osmotic:
        if s is None:
            raise ValueError("s must be provided when params.osmotic=True")
        conc = s / h
        g, dg = wet_film_gate(h, params)
        active_factor = 1.0 - params.O_osm * conc
        J = params.A * phi * g * active_factor + params.P * chi * (p - params.O_p * conc)
        dJ_dh = (
            params.A * phi * dg * active_factor
            + params.A * phi * g * (params.O_osm * conc / h)
            + params.P * chi * (params.O_p * conc / h)
        )
        dJ_dp = params.P * chi
        dJ_ds = -params.A * phi * g * (params.O_osm / h) - params.P * chi * (params.O_p / h)
        return J, dJ_dh, dJ_dp, dJ_ds

    if params.pump_model == PumpClosureModel.WET_FILM_CUTOFF:
        g, dg = wet_film_gate(h, params)
        J = params.A * phi * g + params.P * chi * p
        dJ_dh = params.A * phi * dg
        dJ_dp = params.P * chi
        return J, dJ_dh, dJ_dp, None

    if params.pump_model == PumpClosureModel.STALL_PRESSURE:
        S, dS = stall_gate(p, params)
        J = params.A * phi * S + params.P * chi * p
        dJ_dh = np.zeros_like(h)
        dJ_dp = params.A * phi * dS + params.P * chi
        return J, dJ_dh, dJ_dp, None

    # UNBOUNDED_STARLING
    J = params.A * phi + params.P * chi * p
    dJ_dh = np.zeros_like(h)
    dJ_dp = params.P * chi
    return J, dJ_dh, dJ_dp, None


def _solve_h_from_p_adh(p_target: np.ndarray, params: BlisterParams) -> np.ndarray:
    """Solve p_adh(h) = p_target <= 0 for h <= eps."""
    g_rep = effective_g_rep(params)
    if params.G == 0.0 and g_rep == 0.0:
        return np.full_like(p_target, params.eps, dtype=np.float64)

    cmn = c_mn(params)
    c = np.maximum(-params.eps * p_target / cmn, 0.0)
    m, n = params.m_adh, params.n_rep

    if params.G == 0.0:
        h_eq = np.full_like(p_target, params.eps, dtype=np.float64)
        mask = c > 0.0
        if np.any(mask):
            x = np.power(c[mask] / g_rep, 1.0 / n)
            h_eq[mask] = np.minimum(params.eps / x, params.eps)
        return h_eq

    x_min = float(np.power(params.G / g_rep, 1.0 / (n - m)))
    x = np.maximum(x_min, x_min + np.power(c / g_rep, 1.0 / n))
    for _ in range(40):
        xm = np.power(x, m)
        xn = np.power(x, n)
        f = g_rep * xn - params.G * xm - c
        df = n * g_rep * (xn / x) - m * params.G * (xm / x)
        step = f / df
        x = np.maximum(x_min, x - step)
        if np.max(np.abs(step)) < 1e-14:
            break
    return params.eps / x


def solve_h_eq(
    phi: np.ndarray, params: BlisterParams, chi: np.ndarray | None = None
) -> np.ndarray:
    """Solve flat-film equilibrium J_abs(h_eq, p_adh(h_eq)) = 0 for h_eq(r)."""
    phi_arr = np.asarray(phi, dtype=np.float64)
    chi_arr = np.ones_like(phi_arr) if chi is None else np.asarray(chi, dtype=np.float64)

    # Model B1 (and M4b osmotic which uses g(h)): g(eps) = 0 and p_adh(eps) = 0 -> exact h_eq = eps
    if params.osmotic or params.pump_model == PumpClosureModel.WET_FILM_CUTOFF:
        return np.full_like(phi_arr, params.eps, dtype=np.float64)

    g_rep = effective_g_rep(params)
    if params.G == 0.0 and g_rep == 0.0:
        return np.full_like(phi_arr, params.eps, dtype=np.float64)

    if params.P == 0.0:
        if params.G > 0.0 and g_rep > 0.0:
            x0 = np.power(params.G / g_rep, 1.0 / (params.n_rep - params.m_adh))
            return np.full_like(phi_arr, params.eps / x0, dtype=np.float64)
        return np.full_like(phi_arr, params.eps, dtype=np.float64)

    p_eq = np.zeros_like(phi_arr)
    active_mask = (phi_arr > 0.0) & (chi_arr > 0.0) & (params.A > 0.0)
    if not np.any(active_mask):
        return np.full_like(phi_arr, params.eps, dtype=np.float64)

    if params.pump_model == PumpClosureModel.UNBOUNDED_STARLING:
        p_eq[active_mask] = -(params.A * phi_arr[active_mask]) / (params.P * chi_arr[active_mask])
    elif params.pump_model == PumpClosureModel.STALL_PRESSURE:
        # Solve A*phi*S(p) + P*chi*p = 0 via monotone damped Newton on p <= 0
        a_phi = params.A * phi_arr[active_mask]
        p_chi = params.P * chi_arr[active_mask]
        p_val = -np.minimum(a_phi / p_chi, params.p_stall)
        for _ in range(40):
            S, dS = stall_gate(p_val, params)
            f = a_phi * S + p_chi * p_val
            df = a_phi * dS + p_chi
            step = f / df
            p_val = np.minimum(0.0, p_val - step)
            if np.max(np.abs(step)) < 1e-13:
                break
        p_eq[active_mask] = p_val

    return _solve_h_from_p_adh(p_eq, params)


def initial_profile(r: np.ndarray, params: BlisterParams) -> tuple[np.ndarray, np.ndarray]:
    """Construct smooth clamped-like initial blister profile h(r, 0) and equilibrium h_eq(r)."""
    r_arr = np.asarray(r, dtype=np.float64)
    phi = phi_profile(r_arr, params)
    chi = chi_profile(r_arr, params)
    h_eq = solve_h_eq(phi, params, chi)
    blister = np.where(r_arr < 1.0, (1.0 - r_arr * r_arr) ** 2, 0.0)
    h0 = h_eq + (1.0 - h_eq[0]) * blister
    return h0, h_eq

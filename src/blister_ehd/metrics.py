"""Diagnostics, drainage times, pinch-off detection, and power-law scaling fits."""

from __future__ import annotations

from typing import Any

import numpy as np

from .operators import RadialGrid


def excess_volume(h: np.ndarray, h_eq: np.ndarray, grid: RadialGrid) -> float:
    """Compute excess fluid volume V_ex = sum_i max(h_i - h_eq_i, 0) * A_i."""
    return float(np.sum(np.maximum(h - h_eq, 0.0) * grid.area))


def total_volume(h: np.ndarray, grid: RadialGrid) -> float:
    """Compute exact discrete total fluid volume V_tot = sum_i h_i * A_i."""
    return float(np.sum(h * grid.area))


def effective_radius(
    h: np.ndarray,
    h_eq: np.ndarray,
    r: np.ndarray,
    eps: float,
    rel_threshold: float = 0.05,
    mode: str = "relative",
) -> float:
    """Compute effective blister radius R(t).

    - mode == "relative": outermost radius where (h - h_eq) >= max(rel_threshold * H, 0.5 * eps).
    - mode == "fixed": outermost radius where (h - h_eq) >= 2.0 * eps.
    Uses linear interpolation at the outermost crossing for smooth R(t).
    """
    dh = h - h_eq
    if mode == "fixed":
        thresh = 2.0 * eps
    else:
        H = max(float(dh[0]), float(np.max(dh)), 0.0)
        thresh = max(rel_threshold * H, 0.5 * eps)

    above = np.where(dh >= thresh)[0]
    if above.size == 0:
        return 0.0
    idx = int(above[-1])
    if idx >= r.size - 1:
        return float(r[-1])
    # Linear interpolation between idx (above) and idx + 1 (below)
    y0 = float(dh[idx] - thresh)
    y1 = float(dh[idx + 1] - thresh)
    if y0 > y1:
        frac = y0 / (y0 - y1)
        return float(r[idx] + frac * (r[idx + 1] - r[idx]))
    return float(r[idx])


def minimum_neck_thickness(
    h: np.ndarray,
    h_eq: np.ndarray,
    r: np.ndarray,
    R_eff: float,
    r_min_search: float = 0.1,
) -> tuple[float, float]:
    """Find minimum film thickness h_min and its radial location r_min within (r_min_search, R_eff).

    Returns (h_min, r_min). If no cells fall in the interior search range, returns (h[0], r[0]).
    """
    upper = max(R_eff, r_min_search + 0.1)
    mask = (r >= r_min_search) & (r <= upper)
    if not np.any(mask):
        return float(h[0]), float(r[0])
    idxs = np.where(mask)[0]
    sub = h[idxs]
    k = int(np.argmin(sub))
    best = int(idxs[k])
    return float(h[best]), float(r[best])


def interpolate_crossing_time(t: np.ndarray, y: np.ndarray, target: float) -> float | None:
    """Return first time t* where decreasing signal y(t) crosses below target (linear interp)."""
    if y.size == 0 or y[0] < target:
        return 0.0 if (y.size > 0 and y[0] <= target) else None
    below = np.where(y <= target)[0]
    if below.size == 0:
        return None
    idx = int(below[0])
    if idx == 0:
        return float(t[0])
    t0, t1 = float(t[idx - 1]), float(t[idx])
    y0, y1 = float(y[idx - 1]), float(y[idx])
    if y0 == y1:
        return t1
    frac = (y0 - target) / (y0 - y1)
    return t0 + frac * (t1 - t0)


def fit_power_law(
    t: np.ndarray, y: np.ndarray, t_min: float | None = None, t_max: float | None = None
) -> dict[str, float]:
    """Fit y ~ C * t^alpha in log-log space over [t_min, t_max]."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = (t > 0.0) & (y > 0.0)
    if t_min is not None:
        mask &= t >= t_min
    if t_max is not None:
        mask &= t <= t_max
    if np.sum(mask) < 3:
        return {"exponent": float("nan"), "prefactor": float("nan"), "r2": float("nan"), "n": 0}
    lx = np.log(t[mask])
    ly = np.log(y[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return {
        "exponent": float(slope),
        "prefactor": float(np.exp(intercept)),
        "r2": float(r2),
        "n": int(np.sum(mask)),
    }


def compute_diagnostics(
    t: np.ndarray,
    V_ex: np.ndarray,
    H: np.ndarray,
    R_eff: np.ndarray,
    h_min: np.ndarray,
    eps: float,
) -> dict[str, Any]:
    """Summarize scalar drainage times and pinch-off indicators from time-series diagnostics."""
    V0 = float(V_ex[0])
    t50 = interpolate_crossing_time(t, V_ex, 0.5 * V0)
    t90 = interpolate_crossing_time(t, V_ex, 0.1 * V0)
    h_min_overall = float(np.min(h_min)) if h_min.size > 0 else float("nan")
    pinched = bool(h_min_overall <= 2.0 * eps)
    return {
        "V_ex_0": V0,
        "V_ex_end": float(V_ex[-1]),
        "V_ex_frac_end": float(V_ex[-1] / V0) if V0 > 0 else float("nan"),
        "H_end": float(H[-1]),
        "R_end": float(R_eff[-1]),
        "t50": t50,
        "t90": t90,
        "h_min_overall": h_min_overall,
        "h_min_over_eps": h_min_overall / eps,
        "pinched": pinched,
    }

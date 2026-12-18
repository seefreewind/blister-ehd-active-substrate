"""Gate 1 — Part B: M2 Adhesion Turnover & 4-Limit Finite-Time Closure Laws.

1. Non-monotonic t90(G) turnover (T=0, A=1.0, Model B1 gamma=2):
   P in {0.0, 1e-2, 1e-1} across G in {0, 1, 3, 10, 30, 60, 100, 200, 500, 1000}.
   Compare G_peak against theoretical G_* = (1/8) * (A / P)^(4/3).
2. Tension sweep T in {0, 20, 200} on t90(G) at P = 1e-2, A = 1.0.
3. Exact finite-time closure exponents (V, R, H) ~ (t_c - t)^alpha across 4 regimes:
   (1) Bending + Darcy:  T=0,   A=0, P=0.5, G=100 -> (1, 1/4, 1/2)
   (2) Bending + Active: T=0,   A=1, P=0.0, G=100 -> (2, 1/2, 1)
   (3) Tension + Darcy:  T=200, A=0, P=0.5, G=200 -> (3/2, 1/2, 1/2)
   (4) Tension + Active: T=200, A=1, P=0.0, G=200 -> (3, 1, 1)

Saves:
  - artifacts/gate1/m2_turnover.csv / .json
  - artifacts/gate1/m2_closure_exponents.csv / .json
  - artifacts/gate1/fig1_m2_turnover_and_scaling.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.optimize import minimize_scalar

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blister_ehd import (
    BlisterParams,
    PumpClosureModel,
    SimulationResult,
    SolverConfig,
    solve_blister,
)

OUT_DIR = Path("artifacts/gate1")


def run_with_retry(params: BlisterParams, cfg: SolverConfig) -> SimulationResult:
    """Run solver, retrying once with finer mesh and smaller dt if needed."""
    res = solve_blister(params, cfg)
    if res.converged:
        return res
    retry_p = BlisterParams(
        A=params.A,
        P=params.P,
        T=params.T,
        G=params.G,
        G_rep=params.G_rep,
        Q=params.Q,
        eps=params.eps,
        R_max=params.R_max,
        N=min(max(params.N + 200, 700), 900),
        phi_in=params.phi_in,
        chi_in=params.chi_in,
        r_d=params.r_d,
        w_d=params.w_d,
        m_adh=params.m_adh,
        n_rep=params.n_rep,
        pump_model=params.pump_model,
        gamma_wet=params.gamma_wet,
        p_stall=params.p_stall,
        w_p=params.w_p,
    )
    retry_cfg = SolverConfig(
        t_end=cfg.t_end,
        dt_init=min(cfg.dt_init * 0.1, 1e-7),
        dt_min=1e-13,
        dt_max=min(cfg.dt_max * 0.5, 0.05),
        newton_tol=cfg.newton_tol,
        newton_max_iter=15,
        max_steps=max(cfg.max_steps, 25000),
        stop_V_frac=cfg.stop_V_frac,
        max_snapshots=cfg.max_snapshots,
    )
    return solve_blister(retry_p, retry_cfg)


def fit_finite_time_closure(
    t: np.ndarray,
    V: np.ndarray,
    R: np.ndarray,
    H: np.ndarray,
    v_lo: float = 0.03,
    v_hi: float = 0.45,
) -> dict[str, Any]:
    """Unbiased log-log fit of (V, R, H) ~ (t_c - t)^alpha in V/V0 in [v_lo, v_hi]."""
    v_frac = V / V[0]
    mask = (v_frac >= v_lo) & (v_frac <= v_hi) & (R > 0.0) & (H > 0.0)
    if np.sum(mask) < 6:
        return {"ok": False}

    t_m = t[mask]
    V_m = V[mask]
    R_m = R[mask]
    H_m = H[mask]
    t_last = float(t[-1])

    # Estimate upper bound for t_c by linear extrapolation from the last two masked points
    slope_v = (V_m[-1] - V_m[0]) / max(t_m[-1] - t_m[0], 1e-12)
    dt_est = max(-V_m[-1] / min(slope_v, -1e-12), 1e-4)
    tc_lo = float(t_m[-1]) + 1e-6 * max(t_last, 1e-3)
    tc_hi = float(t_m[-1]) + 5.0 * dt_est

    def loss(tc: float) -> float:
        tau = tc - t_m
        if np.any(tau <= 0.0):
            return 1e9
        lx = np.log(tau)
        ly = np.log(V_m)
        s, b = np.polyfit(lx, ly, 1)
        return float(np.sum((ly - (s * lx + b)) ** 2))

    opt = minimize_scalar(loss, bounds=(tc_lo, tc_hi), method="bounded")
    tc = float(opt.x)
    tau = tc - t_m
    lx = np.log(tau)

    def fit_one(y: np.ndarray) -> tuple[float, float, float]:
        ly = np.log(y)
        s, b = np.polyfit(lx, ly, 1)
        pred = s * lx + b
        ss_res = float(np.sum((ly - pred) ** 2))
        ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        return float(s), float(np.exp(b)), float(r2)

    aV, cV, r2V = fit_one(V_m)
    aR, cR, r2R = fit_one(R_m)
    aH, cH, r2H = fit_one(H_m)
    return {
        "ok": True,
        "t_c": tc,
        "n_pts": int(np.sum(mask)),
        "alpha_V": aV,
        "r2_V": r2V,
        "alpha_R": aR,
        "r2_R": r2R,
        "alpha_H": aH,
        "r2_H": r2H,
        "tau": tau,
        "V_m": V_m,
        "R_m": R_m,
        "H_m": H_m,
    }


def run_m2_turnover() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run M2 adhesion turnover (P in {0, 1e-2, 1e-1}) and tension sweep (T in {0, 20, 200})."""
    print("=== Gate 1 Part B.1: M2 Adhesion Turnover Sweep ===")
    G_vals = [0.0, 1.0, 3.0, 10.0, 30.0, 60.0, 100.0, 200.0, 500.0, 1000.0]
    P_vals = [0.0, 1e-2, 1e-1]
    rows: list[dict[str, Any]] = []

    for P in P_vals:
        for G in G_vals:
            n_grid = 400 if G <= 100.0 else 600
            p = BlisterParams(
                A=1.0,
                P=P,
                T=0.0,
                G=G,
                eps=1e-2,
                R_max=4.0,
                N=n_grid,
                phi_in=1.0,
                chi_in=1.0,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            )
            cfg = SolverConfig(
                t_end=20.0, dt_init=1e-6, dt_max=0.05, stop_V_frac=0.05, max_steps=15000
            )
            res = run_with_retry(p, cfg)
            t50 = res.diagnostics["t50"]
            t90 = res.diagnostics["t90"]
            rows.append(
                {
                    "sweep": "P_turnover",
                    "T": 0.0,
                    "A": 1.0,
                    "P": P,
                    "G": G,
                    "N": res.grid.N,
                    "converged": res.converged,
                    "status": res.status,
                    "t50": t50,
                    "t90": t90,
                    "max_mass_err_rel": res.max_mass_err_rel,
                    "n_steps": res.n_steps,
                }
            )
            print(
                f"  T=0 P={P:4.2f} G={G:6.1f}: {res.status:<14s} "
                f"t50={f'{t50:.5f}' if t50 else 'None':>9s} "
                f"t90={f'{t90:.5f}' if t90 else 'None':>9s} mass_err={res.max_mass_err_rel:.1e}"
            )

    print("\n=== Gate 1 Part B.2: Tension Effect on t90(G) (P=1e-2, A=1.0) ===")
    T_rows: list[dict[str, Any]] = []
    for T_val in [20.0, 200.0]:
        for G in [0.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]:
            n_grid = 450 if G <= 100.0 else 600
            p = BlisterParams(
                A=1.0,
                P=1e-2,
                T=T_val,
                G=G,
                eps=1e-2,
                R_max=4.0,
                N=n_grid,
                phi_in=1.0,
                chi_in=1.0,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            )
            cfg = SolverConfig(
                t_end=20.0, dt_init=1e-6, dt_max=0.05, stop_V_frac=0.05, max_steps=15000
            )
            res = run_with_retry(p, cfg)
            t50 = res.diagnostics["t50"]
            t90 = res.diagnostics["t90"]
            T_rows.append(
                {
                    "sweep": "T_sweep",
                    "T": T_val,
                    "A": 1.0,
                    "P": 1e-2,
                    "G": G,
                    "N": res.grid.N,
                    "converged": res.converged,
                    "status": res.status,
                    "t50": t50,
                    "t90": t90,
                    "max_mass_err_rel": res.max_mass_err_rel,
                    "n_steps": res.n_steps,
                }
            )
            print(
                f"  T={T_val:5.1f} P=0.01 G={G:6.1f}: {res.status:<14s} "
                f"t90={f'{t90:.5f}' if t90 else 'None':>9s} mass_err={res.max_mass_err_rel:.1e}"
            )
    return rows, T_rows


def run_four_closure_regimes() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Verify exact finite-time closure exponents (V, R, H) ~ (t_c - t)^alpha across 4 regimes."""
    print("\n=== Gate 1 Part B.3: Four-Regime Finite-Time Closure Exponents ===")
    regimes = [
        (
            "1_Bending_Darcy",
            BlisterParams(
                A=0.0,
                P=0.5,
                T=0.0,
                G=100.0,
                eps=5e-3,
                R_max=4.0,
                N=600,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            (1.0, 0.25, 0.5),
            0.2,
            2e-4,
        ),
        (
            "2_Bending_Active",
            BlisterParams(
                A=1.0,
                P=0.0,
                T=0.0,
                G=100.0,
                eps=5e-3,
                R_max=4.0,
                N=600,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            (2.0, 0.5, 1.0),
            5.0,
            5e-3,
        ),
        (
            "3_Tension_Darcy",
            BlisterParams(
                A=0.0,
                P=0.5,
                T=200.0,
                G=200.0,
                eps=5e-3,
                R_max=4.0,
                N=600,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            (1.5, 0.5, 0.5),
            0.2,
            2e-4,
        ),
        (
            "4_Tension_Active",
            BlisterParams(
                A=1.0,
                P=0.0,
                T=200.0,
                G=200.0,
                eps=5e-3,
                R_max=4.0,
                N=600,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            (3.0, 1.0, 1.0),
            10.0,
            5e-3,
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    fit_data: dict[str, dict[str, Any]] = {}

    for name, params, th, t_end, dt_max in regimes:
        cfg = SolverConfig(
            t_end=t_end,
            dt_init=1e-7,
            dt_max=dt_max,
            stop_V_frac=0.005,
            max_steps=20000,
        )
        res = run_with_retry(params, cfg)
        fit = fit_finite_time_closure(res.t, res.V_ex, res.R_eff, res.H, v_lo=0.02, v_hi=0.45)
        fit_data[name] = {"fit": fit, "th": th, "res": res}
        row = {
            "regime": name,
            "T": params.T,
            "A": params.A,
            "P": params.P,
            "G": params.G,
            "eps": params.eps,
            "converged": res.converged,
            "status": res.status,
            "t_c": fit.get("t_c"),
            "alpha_V_fit": fit.get("alpha_V"),
            "alpha_V_th": th[0],
            "alpha_R_fit": fit.get("alpha_R"),
            "alpha_R_th": th[1],
            "alpha_H_fit": fit.get("alpha_H"),
            "alpha_H_th": th[2],
            "r2_V": fit.get("r2_V"),
            "r2_R": fit.get("r2_R"),
            "r2_H": fit.get("r2_H"),
            "max_mass_err_rel": res.max_mass_err_rel,
        }
        summary_rows.append(row)
        print(
            f"  {name:<18s}: {res.status:<14s} "
            f"aV={fit.get('alpha_V', float('nan')):.3f} (th {th[0]:.2f}) | "
            f"aR={fit.get('alpha_R', float('nan')):.3f} (th {th[1]:.2f}) | "
            f"aH={fit.get('alpha_H', float('nan')):.3f} (th {th[2]:.2f}) | "
            f"R2_V={fit.get('r2_V', float('nan')):.5f}"
        )
    return summary_rows, fit_data


def plot_fig1(
    p_rows: list[dict[str, Any]],
    t_rows: list[dict[str, Any]],
    fit_data: dict[str, dict[str, Any]],
) -> None:
    """Generate publication-quality fig1_m2_turnover_and_scaling.png."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)

    # (a) Non-monotonic t90(G) turnover + theoretical G_* markers
    ax = axes[0]
    p_styles = [
        (0.0, "C0", "o-", r"$\mathcal{P}=0$ (pure active)"),
        (1e-2, "C3", "s-", r"$\mathcal{P}=10^{-2}$ ($\mathcal{G}_* \approx 58$)"),
        (1e-1, "C2", "^-", r"$\mathcal{P}=10^{-1}$ ($\mathcal{G}_* \approx 2.7$)"),
    ]
    for P_val, col, fmt, lbl in p_styles:
        sub = [r for r in p_rows if r["P"] == P_val and r["G"] > 0 and r["t90"] is not None]
        gs = np.array([r["G"] for r in sub])
        t90s = np.array([r["t90"] for r in sub])
        ax.loglog(gs, t90s, fmt, color=col, lw=2.0, ms=5.5, label=lbl)
        if P_val > 0:
            g_star = (1.0 / 8.0) * (1.0 / P_val) ** (4.0 / 3.0)
            ax.axvline(g_star, color=col, ls=":", lw=1.3, alpha=0.8)

    # Also plot T=200 curve at P=1e-2 for comparison
    sub_t = [r for r in t_rows if r["T"] == 200.0 and r["G"] > 0 and r["t90"] is not None]
    if sub_t:
        ax.loglog(
            [r["G"] for r in sub_t],
            [r["t90"] for r in sub_t],
            "D--",
            color="0.35",
            lw=1.5,
            ms=4.5,
            label=r"$\mathcal{P}=10^{-2}, \mathcal{T}=200$",
        )

    # Reference slopes G^{+1/4} and G^{-1/2}
    g_lo = np.geomspace(10.0, 400.0, 20)
    ax.loglog(
        g_lo, 0.42 * (g_lo / 10.0) ** 0.25, "k--", lw=1.1, label=r"$\propto \mathcal{G}^{+1/4}$"
    )
    g_hi = np.geomspace(50.0, 900.0, 20)
    ax.loglog(
        g_hi, 0.08 * (g_hi / 50.0) ** (-0.5), "k-.", lw=1.1, label=r"$\propto \mathcal{G}^{-1/2}$"
    )

    ax.set_xlabel(r"Adhesion number $\mathcal{G}$")
    ax.set_ylabel(r"Drainage time $t_{90}$")
    ax.set_title(r"(a) M2 Adhesion Turnover ($\mathcal{A}=1$, Model B1)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, loc="lower left", fontsize=7.8)

    # (b) Finite-time closure V(t) ~ (t_c - t)^{alpha_V} across all 4 regimes
    ax = axes[1]
    reg_styles = [
        ("1_Bending_Darcy", "C0", "o", r"Bend+Darcy: $\alpha_V$"),
        ("2_Bending_Active", "C3", "s", r"Bend+Active: $\alpha_V$"),
        ("3_Tension_Darcy", "C2", "^", r"Tens+Darcy: $\alpha_V$"),
        ("4_Tension_Active", "C4", "D", r"Tens+Active: $\alpha_V$"),
    ]
    for key, col, mk, lbl in reg_styles:
        fd = fit_data[key]["fit"]
        th = fit_data[key]["th"]
        if not fd.get("ok"):
            continue
        tau = fd["tau"]
        tau_norm = tau / tau[0]
        v_norm = fd["V_m"] / fd["V_m"][0]
        ax.loglog(
            tau_norm,
            v_norm,
            color=col,
            lw=2.0,
            label=f"{lbl}={fd['alpha_V']:.2f} (th {th[0]:.2f})",
        )
        # Overlay exact theoretical slope
        ax.loglog(tau_norm, tau_norm ** th[0], color=col, ls=":", lw=1.2, alpha=0.75)

    ax.set_xlabel(r"Normalized time to closure $(t_c - t) / \tau_0$")
    ax.set_ylabel(r"Normalized excess volume $V_{\mathrm{ex}} / V_{\mathrm{ex},0}$")
    ax.set_title(r"(b) Finite-Time Volume Closure Across 4 Regimes")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    # (c) Finite-time closure R(t) and H(t) collapse for Bending+Active & Tension+Active
    ax = axes[2]
    for key, col, name_s in [
        ("1_Bending_Darcy", "C0", "Bend+Darcy"),
        ("2_Bending_Active", "C3", "Bend+Active"),
        ("3_Tension_Darcy", "C2", "Tens+Darcy"),
        ("4_Tension_Active", "C4", "Tens+Active"),
    ]:
        fd = fit_data[key]["fit"]
        th = fit_data[key]["th"]
        if not fd.get("ok"):
            continue
        tau_n = fd["tau"] / fd["tau"][0]
        r_n = fd["R_m"] / fd["R_m"][0]
        h_n = fd["H_m"] / fd["H_m"][0]
        ax.loglog(
            tau_n,
            r_n,
            color=col,
            ls="-",
            lw=1.8,
            label=rf"{name_s} $R$: {fd['alpha_R']:.2f} ({th[1]:.2f})",
        )
        ax.loglog(
            tau_n,
            h_n,
            color=col,
            ls="--",
            lw=1.5,
            label=rf"{name_s} $H$: {fd['alpha_H']:.2f} ({th[2]:.2f})",
        )

    ax.set_xlabel(r"Normalized time to closure $(t_c - t) / \tau_0$")
    ax.set_ylabel(r"Normalized $R / R_0$ (solid), $H / H_0$ (dashed)")
    ax.set_title(r"(c) Radius $R(t)$ & Height $H(t)$ Closure Exponents")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, loc="lower right", fontsize=7.2, ncol=1)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_m2_turnover_and_scaling.png", dpi=220)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_rows, t_rows = run_m2_turnover()
    all_turnover = p_rows + t_rows
    write_csv(OUT_DIR / "m2_turnover.csv", all_turnover)
    (OUT_DIR / "m2_turnover.json").write_text(json.dumps(all_turnover, indent=2), encoding="utf-8")

    closure_rows, fit_data = run_four_closure_regimes()
    write_csv(OUT_DIR / "m2_closure_exponents.csv", closure_rows)
    (OUT_DIR / "m2_closure_exponents.json").write_text(
        json.dumps(closure_rows, indent=2), encoding="utf-8"
    )

    plot_fig1(p_rows, t_rows, fit_data)
    n_fail = sum(1 for r in all_turnover + closure_rows if not r["converged"])
    print(f"\nCompleted Part B (M2): failures={n_fail}/{len(all_turnover) + len(closure_rows)}")


if __name__ == "__main__":
    main()

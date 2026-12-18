"""Gate 2 — Part C: M4a Sustained Local Inflow Steady-State Branches & Hysteresis Check.

Localized Gaussian inflow psi(r) = (1 / (pi * r_in^2)) * exp(-r^2 / r_in^2), r_in = 0.2
(discretely normalized so sum_i psi_i A_i = 1).
Fix A = 1.0, Model B1 (WET_FILM_CUTOFF, gamma=2).
Sweep Q in {0.1, 0.3, 1.0, 3.0, 10.0} across P in {0, 0.05}, G in {0, 10, 50},
T in {0, 50}, and heterogeneous core phi_in = 0.
Hysteresis check at Q = 1.0, G = 20 from small (R0=0.3) vs large (R0=1.5) IC.

Saves:
  - artifacts/gate2/m4a_steady_states.csv / .json
  - artifacts/gate2/fig2_m4a_inflow_steady_states.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blister_ehd import (
    BlisterParams,
    PumpClosureModel,
    RadialGrid,
    SolverConfig,
    fit_power_law,
    solve_blister,
)

OUT_DIR = Path("artifacts/gate2")


def make_gaussian_psi(grid: RadialGrid, r_in: float = 0.2):
    """Return discretely unit-flux Gaussian inflow callable psi(r, t)."""
    raw = np.exp(-((grid.r / r_in) ** 2))
    norm = float(np.sum(raw * grid.area))
    psi_vec = raw / norm

    def psi_fn(_r: np.ndarray, _t: float) -> np.ndarray:
        return psi_vec

    return psi_fn


def run_m4a_sweeps() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run M4a steady-state branch sweeps and hysteresis test."""
    print("=== Gate 2 Part C: M4a Sustained Local Inflow Steady States ===")
    Q_vals = [0.1, 0.3, 1.0, 3.0, 10.0]
    grid = RadialGrid.uniform(5.0, 350)
    psi_fn = make_gaussian_psi(grid, r_in=0.2)

    series_specs = [
        ("P0_G0_T0", 0.0, 0.0, 0.0, 1.0),
        ("P0_G10_T0", 0.0, 10.0, 0.0, 1.0),
        ("P0_G50_T0", 0.0, 50.0, 0.0, 1.0),
        ("P005_G0_T0", 0.05, 0.0, 0.0, 1.0),
        ("P005_G10_T0", 0.05, 10.0, 0.0, 1.0),
        ("P005_G50_T0", 0.05, 50.0, 0.0, 1.0),
        ("P0_G10_T50", 0.0, 10.0, 50.0, 1.0),
        ("P0_G50_T50", 0.0, 50.0, 50.0, 1.0),
        ("P0_G10_phi0", 0.0, 10.0, 0.0, 0.0),
    ]

    rows: list[dict[str, Any]] = []
    for label, P, G, T_val, phi_in in series_specs:
        for Q in Q_vals:
            p = BlisterParams(
                A=1.0,
                P=P,
                T=T_val,
                G=G,
                G_rep=1e-4 if G == 0.0 else None,
                Q=Q,
                eps=1e-2,
                R_max=grid.R_max,
                N=grid.N,
                phi_in=phi_in,
                chi_in=1.0,
                r_d=0.5,
                w_d=0.05,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
                psi_fn=psi_fn,
            )
            cfg = SolverConfig(
                t_end=25.0, dt_init=1e-6, dt_max=0.5, max_steps=6000, max_snapshots=20
            )
            res = solve_blister(p, cfg, grid=grid)

            # Estimate ||dh/dt||_inf at final snapshot
            if len(res.snap_t) >= 2:
                dt_last = max(float(res.snap_t[-1] - res.snap_t[-2]), 1e-12)
                dhdt_inf = float(np.max(np.abs(res.snap_h[-1] - res.snap_h[-2])) / dt_last)
            else:
                dhdt_inf = float("nan")

            R_inf = float(res.R_eff[-1])
            H_inf = float(res.H[-1])
            V_inf = float(res.V_ex[-1])
            R_th = float(np.sqrt(Q / np.pi))
            H_th = float((np.sqrt(G) / (4.0 * np.sqrt(2.0))) * (R_th**2)) if G > 0 else float("nan")
            V_th = float((np.pi / 3.0) * H_th * (R_th**2)) if G > 0 else float("nan")

            rows.append(
                {
                    "series": label,
                    "P": P,
                    "G": G,
                    "T": T_val,
                    "phi_in": phi_in,
                    "A": 1.0,
                    "Q": Q,
                    "converged": res.converged,
                    "status": res.status,
                    "R_inf": R_inf,
                    "H_inf": H_inf,
                    "V_inf": V_inf,
                    "R_th": R_th,
                    "H_th": H_th,
                    "V_th": V_th,
                    "dhdt_inf": dhdt_inf,
                    "max_mass_err_rel": res.max_mass_err_rel,
                }
            )
        sub = [r for r in rows if r["series"] == label]
        print(
            f"  {label:<14s}: Q=1 -> R={sub[2]['R_inf']:.3f} (th {sub[2]['R_th']:.3f}), "
            f"H={sub[2]['H_inf']:.3f}, V={sub[2]['V_inf']:.4f} | "
            f"Q=10 -> R={sub[4]['R_inf']:.3f} (th {sub[4]['R_th']:.3f}), "
            f"H={sub[4]['H_inf']:.3f}, dhdt={sub[4]['dhdt_inf']:.1e}"
        )

    # Fit scaling exponents on P0_G10_T0 and P0_G50_T0
    fits: dict[str, Any] = {}
    for lbl in ["P0_G10_T0", "P0_G50_T0", "P0_G10_T50"]:
        sub = [r for r in rows if r["series"] == lbl and r["V_inf"] > 1e-4]
        Qs = np.array([r["Q"] for r in sub])
        fits[lbl] = {
            "R_exp": fit_power_law(Qs, np.array([r["R_inf"] for r in sub]))["exponent"],
            "H_exp": fit_power_law(Qs, np.array([r["H_inf"] for r in sub]))["exponent"],
            "V_exp": fit_power_law(Qs, np.array([r["V_inf"] for r in sub]))["exponent"],
        }
        print(
            f"  [Scaling {lbl}] R~Q^({fits[lbl]['R_exp']:.3f}) [th 0.50], "
            f"H~Q^({fits[lbl]['H_exp']:.3f}) [th 1.00], "
            f"V~Q^({fits[lbl]['V_exp']:.3f}) [th 2.00]"
        )

    # Hysteresis check at Q=1.0, G=20, A=1.0, P=0.0 (small R0=0.3 vs large R0=1.5)
    print("\n=== Hysteresis / Uniqueness Check (Q=1.0, G=20, A=1.0, P=0) ===")
    hyst: dict[str, Any] = {}
    p_h = BlisterParams(
        A=1.0,
        P=0.0,
        T=0.0,
        G=20.0,
        Q=1.0,
        eps=1e-2,
        R_max=grid.R_max,
        N=grid.N,
        pump_model=PumpClosureModel.WET_FILM_CUTOFF,
        gamma_wet=2.0,
        psi_fn=psi_fn,
    )
    for tag, R0_ic, H0_ic in [("small_IC", 0.3, 0.2), ("large_IC", 1.5, 1.5)]:
        blister = np.where(grid.r < R0_ic, (1.0 - (grid.r / R0_ic) ** 2) ** 2, 0.0)
        h0_custom = p_h.eps + H0_ic * blister
        res_h = solve_blister(
            p_h,
            SolverConfig(t_end=40.0, dt_init=1e-6, dt_max=0.5, max_steps=15000),
            grid=grid,
            h0_override=h0_custom,
        )
        hyst[tag] = {
            "R0": R0_ic,
            "H0": H0_ic,
            "t": res_h.t.tolist(),
            "V_ex": res_h.V_ex.tolist(),
            "R_inf": float(res_h.R_eff[-1]),
            "H_inf": float(res_h.H[-1]),
            "V_inf": float(res_h.V_ex[-1]),
            "h_final": res_h.snap_h[-1].tolist(),
        }
        print(
            f"  {tag} (R0={R0_ic}, H0={H0_ic}): R_inf={res_h.R_eff[-1]:.5f}, "
            f"H_inf={res_h.H[-1]:.5f}, V_inf={res_h.V_ex[-1]:.5f}"
        )
    rel_diff_V = abs(hyst["small_IC"]["V_inf"] - hyst["large_IC"]["V_inf"]) / max(
        hyst["large_IC"]["V_inf"], 1e-12
    )
    hyst["rel_diff_V_inf"] = float(rel_diff_V)
    hyst["unique_steady_state"] = bool(rel_diff_V < 1e-3)
    print(
        f"  Relative diff |V_small - V_large|/V_large = {rel_diff_V:.3e} "
        f"-> unique={hyst['unique_steady_state']}"
    )

    return rows, {"fits": fits, "hysteresis": hyst}


def plot_fig2(rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    """Generate fig2_m4a_inflow_steady_states.png."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)

    def get_s(lbl: str):
        sub = [r for r in rows if r["series"] == lbl]
        return (
            np.array([r["Q"] for r in sub]),
            np.array([r["R_inf"] for r in sub]),
            np.array([r["H_inf"] for r in sub]),
            np.array([r["V_inf"] for r in sub]),
        )

    # (a) Steady radius R_inf vs Q/A
    ax = axes[0]
    for lbl, col, mk, name in [
        ("P0_G10_T0", "C0", "o-", r"$\mathcal{P}=0, \mathcal{G}=10$"),
        ("P0_G50_T0", "C3", "s-", r"$\mathcal{P}=0, \mathcal{G}=50$"),
        ("P0_G10_T50", "C4", "^--", r"$\mathcal{P}=0, \mathcal{G}=10, \mathcal{T}=50$"),
        ("P0_G10_phi0", "C2", "D:", r"$\mathcal{P}=0, \mathcal{G}=10, \phi_{\mathrm{in}}=0$"),
        ("P005_G10_T0", "C1", "v-.", r"$\mathcal{P}=0.05, \mathcal{G}=10$"),
    ]:
        Q, R, _, _ = get_s(lbl)
        mask = R > 0.05
        if np.any(mask):
            ax.loglog(Q[mask], R[mask], mk, color=col, lw=1.8, ms=5, label=name)
    q_ref = np.geomspace(0.1, 10.0, 30)
    ax.loglog(
        q_ref,
        np.sqrt(q_ref / np.pi),
        "k--",
        lw=1.4,
        label=r"$R_\infty = \sqrt{\mathcal{Q}/(\pi\mathcal{A})}$",
    )
    ax.set_xlabel(r"Sustained inflow ratio $\mathcal{Q}/\mathcal{A}$")
    ax.set_ylabel(r"Steady blister radius $R_\infty$")
    ax.set_title(r"(a) Steady Footprint $R_\infty$ vs. Analytical Mass Balance")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.6)

    # (b) Steady height H_inf and volume V_inf vs Q/A
    ax = axes[1]
    for lbl, col, G in [("P0_G10_T0", "C0", 10.0), ("P0_G50_T0", "C3", 50.0)]:
        Q, _, H, V = get_s(lbl)
        ax.loglog(Q, H, "o-", color=col, lw=2.0, ms=5, label=rf"$H_\infty$ ($\mathcal{{G}}={G:g}$)")
        ax.loglog(
            Q,
            V,
            "s--",
            color=col,
            lw=1.6,
            ms=4.5,
            alpha=0.8,
            label=rf"$V_\infty$ ($\mathcal{{G}}={G:g}$)",
        )
        H_th = (np.sqrt(G) / (4.0 * np.sqrt(2.0))) * (q_ref / np.pi)
        ax.loglog(q_ref, H_th, ":", color=col, lw=1.3, alpha=0.85)
    ax.set_xlabel(r"Sustained inflow ratio $\mathcal{Q}/\mathcal{A}$")
    ax.set_ylabel(r"Steady $H_\infty$ (solid), $V_\infty$ (dashed)")
    ax.set_title(
        r"(b) Griffith Equilibrium $H_\infty \propto \mathcal{G}^{1/2}\mathcal{Q}/\mathcal{A}$, "
        r"$V_\infty \propto (\mathcal{Q}/\mathcal{A})^2$"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.8)

    # (c) Hysteresis / Uniqueness check
    ax = axes[2]
    hyst = meta["hysteresis"]
    ax.plot(
        hyst["small_IC"]["t"],
        hyst["small_IC"]["V_ex"],
        "C0-",
        lw=2.0,
        label=r"Small IC ($R_0=0.3, H_0=0.2$)",
    )
    ax.plot(
        hyst["large_IC"]["t"],
        hyst["large_IC"]["V_ex"],
        "C3--",
        lw=2.0,
        label=r"Large IC ($R_0=1.5, H_0=1.5$)",
    )
    ax.axhline(
        hyst["large_IC"]["V_inf"],
        color="0.3",
        ls=":",
        lw=1.2,
        label=rf"Unique $V_\infty = {hyst['large_IC']['V_inf']:.3f}$",
    )
    ax.set_xlim(0.0, 12.0)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Excess volume $V_{\mathrm{ex}}(t)$")
    ax.set_title(r"(c) Global Uniqueness Check ($\mathcal{Q}=1, \mathcal{G}=20, \mathcal{P}=0$)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_m4a_inflow_steady_states.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, meta = run_m4a_sweeps()
    with (OUT_DIR / "m4a_steady_states.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # Save compact JSON without huge time series
    hyst_compact = {
        k: (
            {kk: vv for kk, vv in v.items() if kk not in ("t", "V_ex", "h_final")}
            if isinstance(v, dict)
            else v
        )
        for k, v in meta["hysteresis"].items()
    }
    (OUT_DIR / "m4a_steady_states.json").write_text(
        json.dumps({"fits": meta["fits"], "hysteresis": hyst_compact, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    plot_fig2(rows, meta)
    n_fail = sum(1 for r in rows if not r["converged"])
    print(f"Completed Part C (M4a): failures={n_fail}/{len(rows)}")


if __name__ == "__main__":
    main()

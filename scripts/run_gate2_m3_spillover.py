"""Gate 2 — Part B: M3 Active-Foot Spillover Boundary-Layer Verification.

Model B1 (WET_FILM_CUTOFF, gamma=2, P=0, G in {0, 20}, phi_in=0, r_d=0.5, w_d=0.05):
  Sweep A in {1, 3, 10, 30, 100, 300, 1000} and stop at V_ex = 0.5 * V_0.
  Measure active foot width l(A), radial spillover flux Q_spill = 2*pi*r_d*(-h^3 p_r)|_{r_d},
  neck thickness h_f = h(r_d), and core pressure p_core = p(0).

Saves:
  - artifacts/gate2/m3_spillover_bl.csv / .json
  - artifacts/gate2/fig1_m3_spillover_boundary_layer.png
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
    SolverConfig,
    fit_power_law,
    phi_profile,
    solve_blister,
)
from blister_ehd.params import wet_film_gate

OUT_DIR = Path("artifacts/gate2")


def measure_active_foot_width(r: np.ndarray, J_act: np.ndarray, r_d: float) -> float:
    """Distance outside r_d where J_act(r) >= 0.05 * max_{r >= r_d} J_act(r)."""
    mask = r >= r_d
    r_out = r[mask]
    J_out = J_act[mask]
    j_max = float(np.max(J_out))
    if j_max <= 0.0:
        return 0.0
    thresh = 0.05 * j_max
    above = np.where(J_out >= thresh)[0]
    if above.size == 0:
        return 0.0
    idx = int(above[-1])
    if idx >= r_out.size - 1:
        return float(r_out[-1] - r_d)
    y0 = float(J_out[idx] - thresh)
    y1 = float(J_out[idx + 1] - thresh)
    r_edge = (
        r_out[idx] + (y0 / (y0 - y1)) * (r_out[idx + 1] - r_out[idx]) if y0 > y1 else r_out[idx]
    )
    return float(max(r_edge - r_d, 0.0))


def run_spillover_study() -> tuple[
    list[dict[str, Any]], dict[str, Any], dict[tuple[float, float], Any]
]:
    """Run spillover boundary-layer sweep for G in {0, 20} and A in [1, 1000]."""
    print("=== Gate 2 Part B: M3 Active-Foot Spillover Boundary-Layer Verification ===")
    A_vals = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    G_vals = [0.0, 20.0]
    rows: list[dict[str, Any]] = []
    profiles: dict[tuple[float, float], Any] = {}
    fits: dict[str, Any] = {}

    for G in G_vals:
        g_rows = []
        for A in A_vals:
            p = BlisterParams(
                A=A,
                P=0.0,
                T=0.0,
                G=G,
                eps=1e-2,
                R_max=4.0,
                N=600,
                phi_in=0.0,
                chi_in=0.0,
                r_d=0.5,
                w_d=0.05,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            )
            cfg = SolverConfig(
                t_end=50.0,
                dt_init=1e-7,
                dt_max=5e-3,
                stop_V_frac=0.5,
                max_steps=20000,
                max_snapshots=20,
            )
            res = solve_blister(p, cfg)
            h_fin = res.snap_h[-1]
            p_fin = res.snap_p[-1]
            q_fin = res.snap_q[-1]
            r = res.grid.r
            phi = phi_profile(r, p)
            g_wet, _ = wet_film_gate(h_fin, p)
            J_act = A * phi * g_wet

            ell = measure_active_foot_width(r, J_act, p.r_d)
            Q_spill = float(2.0 * np.pi * np.interp(p.r_d, res.grid.r_int, q_fin))
            h_f = float(np.interp(p.r_d, r, h_fin))
            p_core = float(p_fin[0])
            # Theoretical scaling proxy: 2*pi*r_d * A^(1/2) * h_f^(3/2) * p_core^(1/2)
            Q_proxy = float(
                2.0 * np.pi * p.r_d * np.sqrt(A) * (h_f**1.5) * np.sqrt(max(p_core, 1e-12))
            )
            Q_ratio = Q_spill / max(Q_proxy, 1e-12)

            row = {
                "G": G,
                "A": A,
                "converged": res.converged,
                "status": res.status,
                "t_at_50": float(res.t[-1]),
                "ell": ell,
                "Q_spill": Q_spill,
                "h_f": h_f,
                "p_core": p_core,
                "Q_proxy": Q_proxy,
                "Q_over_proxy": Q_ratio,
                "max_mass_err_rel": res.max_mass_err_rel,
            }
            rows.append(row)
            g_rows.append(row)
            if A in (3.0, 30.0, 300.0, 1000.0):
                profiles[(G, A)] = {
                    "r": r,
                    "r_int": res.grid.r_int,
                    "h": h_fin,
                    "J_act": J_act,
                    "q": q_fin,
                }
            print(
                f"  G={G:4.1f} A={A:6.1f}: ell={ell:.4f} Q_spill={Q_spill:7.3f} "
                f"h_f={h_f:.4f} p_core={p_core:6.1f} Q/proxy={Q_ratio:.3f}"
            )

        # Fit power laws over high-A spillover regime A >= 10
        hi = [r for r in g_rows if r["A"] >= 10.0]
        As_h = np.array([r["A"] for r in hi])
        ell_h = np.array([r["ell"] for r in hi])
        Q_h = np.array([r["Q_spill"] for r in hi])
        Qp_h = np.array([r["Q_proxy"] for r in hi])
        fit_ell = fit_power_law(As_h, ell_h)
        fit_Q = fit_power_law(As_h, Q_h)
        fit_Qp = fit_power_law(As_h, Qp_h)
        fits[f"G={G:g}"] = {
            "ell_exp": fit_ell["exponent"],
            "ell_r2": fit_ell["r2"],
            "Q_spill_exp": fit_Q["exponent"],
            "Q_spill_r2": fit_Q["r2"],
            "Q_proxy_exp": fit_Qp["exponent"],
            "Q_over_proxy_mean": float(np.mean([r["Q_over_proxy"] for r in hi])),
            "Q_over_proxy_std": float(np.std([r["Q_over_proxy"] for r in hi])),
        }
        mean_r = fits[f"G={G:g}"]["Q_over_proxy_mean"]
        std_r = fits[f"G={G:g}"]["Q_over_proxy_std"]
        print(
            f"  [Fit A>=10, G={G:g}] ell~A^({fit_ell['exponent']:.3f}) "
            f"(R2={fit_ell['r2']:.4f}) | Q_spill~A^({fit_Q['exponent']:.3f}) "
            f"vs proxy A^({fit_Qp['exponent']:.3f}) | Q/proxy={mean_r:.3f}+/-{std_r:.3f}"
        )

    return rows, fits, profiles


def plot_fig1(
    rows: list[dict[str, Any]], fits: dict[str, Any], profiles: dict[tuple[float, float], Any]
) -> None:
    """Generate fig1_m3_spillover_boundary_layer.png."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=220)

    # (a) Active foot width ell(A) vs A^(-1/2)
    ax = axes[0]
    for G, col, mk in [(0.0, "C0", "o"), (20.0, "C3", "s")]:
        sub = [r for r in rows if r["G"] == G]
        As = np.array([r["A"] for r in sub])
        ells = np.array([r["ell"] for r in sub])
        exp_val = fits[f"G={G:g}"]["ell_exp"]
        ax.loglog(
            As,
            ells,
            f"{mk}-",
            color=col,
            lw=2.0,
            ms=5.5,
            label=rf"$\mathcal{{G}}={G:g}$ (fit: $\mathcal{{A}}^{{{exp_val:.2f}}}$)",
        )
    a_ref = np.geomspace(10.0, 1000.0, 20)
    ax.loglog(
        a_ref, 0.45 * (a_ref / 10.0) ** (-0.5), "k--", lw=1.2, label=r"$\propto \mathcal{A}^{-1/2}$"
    )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Active foot width $\ell(\mathcal{A})$")
    ax.set_title(r"(a) Active-Foot Narrowing $\ell(\mathcal{A})$ at $V_{\mathrm{ex}}=0.5 V_0$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)

    # (b) Radial spillover flux Q_spill(A) vs boundary-layer proxy
    ax = axes[1]
    for G, col, mk in [(0.0, "C0", "o"), (20.0, "C3", "s")]:
        sub = [r for r in rows if r["G"] == G]
        As = np.array([r["A"] for r in sub])
        Qs = np.array([r["Q_spill"] for r in sub])
        Qp = np.array([r["Q_proxy"] for r in sub])
        q_exp = fits[f"G={G:g}"]["Q_spill_exp"]
        ax.loglog(
            As,
            Qs,
            f"{mk}-",
            color=col,
            lw=2.0,
            ms=5.5,
            label=(
                rf"$Q_{{\mathrm{{spill}}}}$ "
                rf"($\mathcal{{G}}={G:g}$, $\mathcal{{A}}^{{{q_exp:.2f}}}$)"
            ),
        )
        scale = fits[f"G={G:g}"]["Q_over_proxy_mean"]
        ax.loglog(
            As,
            scale * Qp,
            "--",
            color=col,
            lw=1.4,
            alpha=0.8,
            label=r"BL proxy $\propto \mathcal{A}^{1/2} h_f^{3/2} p_{\mathrm{core}}^{1/2}$",
        )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Spillover flux $Q_{\mathrm{spill}} = 2\pi r_d (-h^3 p_r)|_{r_d}$")
    ax.set_title(r"(b) Spillover Flux Scaling vs. Boundary-Layer Theory")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.6)

    # (c) Normalized active absorption foot J_act(r)/max(J_act) outside r_d = 0.5 (G=20)
    ax = axes[2]
    cmap = plt.cm.viridis(np.linspace(0.15, 0.9, 4))
    for col, A in zip(cmap, [3.0, 30.0, 300.0, 1000.0]):
        pr = profiles[(20.0, A)]
        j_norm = pr["J_act"] / max(float(np.max(pr["J_act"])), 1e-12)
        ax.plot(pr["r"], j_norm, color=col, lw=2.0, label=rf"$\mathcal{{A}}={A:g}$")
    ax.axvline(0.5, color="0.3", ls=":", lw=1.3, label=r"$r_d = 0.5$")
    ax.set_xlim(0.35, 1.15)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Normalized absorption $J_{\mathrm{act}}(r) / \max J_{\mathrm{act}}$")
    ax.set_title(r"(c) Spatial Compression of Active Foot ($\mathcal{G}=20$)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_m3_spillover_boundary_layer.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, fits, profiles = run_spillover_study()
    with (OUT_DIR / "m3_spillover_bl.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "m3_spillover_bl.json").write_text(
        json.dumps({"fits": fits, "rows": rows}, indent=2), encoding="utf-8"
    )
    plot_fig1(rows, fits, profiles)
    n_fail = sum(1 for r in rows if not r["converged"])
    print(f"Completed Part B (Spillover BL): failures={n_fail}/{len(rows)}")


if __name__ == "__main__":
    main()

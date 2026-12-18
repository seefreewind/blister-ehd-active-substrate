"""Gate 1 — Part D: M4b Solute-Concentration Osmotic Stall Arrest (Zero Inflow).

Uniform substrate (phi=1, P=0, T=0, A=1.0, G in {0, 20}):
  Sweep O_osm in {0.0, 0.1, 0.25, 0.5} and Pe in {1, 10, 100}.
  Also run a small-eps verification (eps=2e-3, Pe=100, G=20) to confirm exact
  continuum limit V_ex(inf) / V_ex(0) -> O_osm as precursor solute capacity -> 0.

Saves:
  - artifacts/gate1/m4b_osmotic_arrest.csv / .json
  - artifacts/gate1/fig3_m4b_osmotic_arrest.png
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

from blister_ehd import BlisterParams, SimulationResult, SolverConfig, solve_blister

OUT_DIR = Path("artifacts/gate1")


def run_osmotic_sweep() -> tuple[
    list[dict[str, Any]], dict[tuple[float, float, float, float], SimulationResult]
]:
    """Run M4b osmotic arrest sweeps across G, O_osm, and Pe."""
    print("=== Gate 1 Part D: M4b Osmotic Stall Arrest ===")
    G_vals = [0.0, 20.0]
    O_vals = [0.0, 0.1, 0.25, 0.5]
    Pe_vals = [1.0, 10.0, 100.0]

    rows: list[dict[str, Any]] = []
    results: dict[tuple[float, float, float, float], SimulationResult] = {}

    for G in G_vals:
        for O_osm in O_vals:
            for Pe in Pe_vals:
                eps = 1e-2
                p = BlisterParams(
                    A=1.0,
                    P=0.0,
                    T=0.0,
                    G=G,
                    eps=eps,
                    R_max=4.0,
                    N=350,
                    phi_in=1.0,
                    chi_in=1.0,
                    osmotic=True,
                    O_osm=O_osm,
                    O_p=0.0,
                    Pe=Pe,
                    gamma_wet=2.0,
                )
                cfg = SolverConfig(
                    t_end=8.0,
                    dt_init=1e-6,
                    dt_max=0.1,
                    stop_V_frac=0.01 if O_osm == 0.0 else None,
                    max_steps=15000,
                    max_snapshots=35,
                )
                res = solve_blister(p, cfg)
                results[(G, O_osm, Pe, eps)] = res

                v_frac_end = res.diagnostics["V_ex_frac_end"]
                # Solute fraction remaining inside blister (h > 2*eps)
                assert res.snap_s is not None and res.snap_c is not None
                h_fin = res.snap_h[-1]
                s_fin = res.snap_s[-1]
                c_fin = res.snap_c[-1]
                in_blister = h_fin > 2.0 * eps
                M_blister_frac = float(np.sum(s_fin[in_blister] * res.grid.area[in_blister])) / max(
                    res.diagnostics["M_sol_0"], 1e-12
                )
                c_center = float(c_fin[0])
                c_max_blister = float(np.max(c_fin[in_blister])) if np.any(in_blister) else 0.0
                # Transient max rim-to-center concentration gradient across snapshots
                max_grad_ratio = 1.0
                for k_s in range(len(res.snap_t)):
                    hk = res.snap_h[k_s]
                    ck = res.snap_c[k_s]
                    m_b = hk > 5.0 * eps
                    if np.sum(m_b) > 5 and ck[0] > 1e-6:
                        max_grad_ratio = max(max_grad_ratio, float(np.max(ck[m_b]) / ck[0]))

                row = {
                    "G": G,
                    "O_osm": O_osm,
                    "Pe": Pe,
                    "eps": eps,
                    "N": res.grid.N,
                    "converged": res.converged,
                    "status": res.status,
                    "V_ex_frac_end": v_frac_end,
                    "abs_err_vs_O": abs(v_frac_end - O_osm),
                    "M_blister_frac": M_blister_frac,
                    "c_center_end": c_center,
                    "c_target": (1.0 / O_osm) if O_osm > 0 else float("inf"),
                    "c_max_blister_end": c_max_blister,
                    "max_transient_c_rim_over_center": max_grad_ratio,
                    "H_end": res.diagnostics["H_end"],
                    "R_end": res.diagnostics["R_end"],
                    "max_mass_err_rel": res.max_mass_err_rel,
                    "max_solute_err_rel": res.max_solute_err_rel,
                    "n_steps": res.n_steps,
                }
                rows.append(row)
                print(
                    f"  G={G:4.1f} O={O_osm:4.2f} Pe={Pe:5.1f}: {res.status:<14s} "
                    f"V_end/V0={v_frac_end:.4f} (|err|={abs(v_frac_end - O_osm):.4f}) "
                    f"c(0)={c_center:.3f} rim/ctr={max_grad_ratio:.2f} "
                    f"sol_err={res.max_solute_err_rel:.1e}"
                )

    # Small-eps continuum limit check: eps=2e-3, G=20, Pe=100, O in {0.1, 0.25, 0.5}
    print("\n=== Continuum Limit Check (eps=2e-3, G=20, Pe=100) ===")
    for O_osm in [0.1, 0.25, 0.5]:
        eps = 2e-3
        p = BlisterParams(
            A=1.0,
            P=0.0,
            T=0.0,
            G=20.0,
            eps=eps,
            R_max=4.0,
            N=500,
            phi_in=1.0,
            chi_in=1.0,
            osmotic=True,
            O_osm=O_osm,
            O_p=0.0,
            Pe=100.0,
            gamma_wet=2.0,
        )
        res = solve_blister(p, SolverConfig(t_end=8.0, dt_init=1e-6, dt_max=0.1, max_steps=15000))
        results[(20.0, O_osm, 100.0, eps)] = res
        v_frac_end = res.diagnostics["V_ex_frac_end"]
        assert res.snap_c is not None and res.snap_s is not None
        in_b = res.snap_h[-1] > 2.0 * eps
        M_b = float(np.sum(res.snap_s[-1][in_b] * res.grid.area[in_b])) / max(
            res.diagnostics["M_sol_0"], 1e-12
        )
        row = {
            "G": 20.0,
            "O_osm": O_osm,
            "Pe": 100.0,
            "eps": eps,
            "N": res.grid.N,
            "converged": res.converged,
            "status": res.status,
            "V_ex_frac_end": v_frac_end,
            "abs_err_vs_O": abs(v_frac_end - O_osm),
            "M_blister_frac": M_b,
            "c_center_end": float(res.snap_c[-1][0]),
            "c_target": 1.0 / O_osm,
            "c_max_blister_end": float(np.max(res.snap_c[-1][in_b])) if np.any(in_b) else 0.0,
            "max_transient_c_rim_over_center": float("nan"),
            "H_end": res.diagnostics["H_end"],
            "R_end": res.diagnostics["R_end"],
            "max_mass_err_rel": res.max_mass_err_rel,
            "max_solute_err_rel": res.max_solute_err_rel,
            "n_steps": res.n_steps,
        }
        rows.append(row)
        print(
            f"  eps=2e-3 G=20 O={O_osm:4.2f} Pe=100: {res.status:<14s} "
            f"V_end/V0={v_frac_end:.4f} (|err|={abs(v_frac_end - O_osm):.4f}) "
            f"c(0)={res.snap_c[-1][0]:.3f} (th {1.0 / O_osm:.2f}) "
            f"sol_err={res.max_solute_err_rel:.1e}"
        )

    return rows, results


def plot_fig3(
    results: dict[tuple[float, float, float, float], SimulationResult],
) -> None:
    """Generate publication-quality fig3_m4b_osmotic_arrest.png."""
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
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=220)

    # (a) V_ex(t)/V_0 arresting cleanly at O in {0.0, 0.1, 0.25, 0.5} (G=20, Pe=100)
    ax = axes[0]
    o_styles = [(0.0, "0.35"), (0.1, "C0"), (0.25, "C1"), (0.5, "C3")]
    for O_osm, col in o_styles:
        res_1e2 = results[(20.0, O_osm, 100.0, 1e-2)]
        ax.plot(
            res_1e2.t,
            res_1e2.V_ex / res_1e2.V_ex[0],
            color=col,
            ls="-",
            lw=2.0,
            label=rf"$\mathcal{{O}}={O_osm:g}$ ($\epsilon=10^{{-2}}$)",
        )
        if O_osm > 0.0:
            res_2e3 = results[(20.0, O_osm, 100.0, 2e-3)]
            ax.plot(
                res_2e3.t,
                res_2e3.V_ex / res_2e3.V_ex[0],
                color=col,
                ls="--",
                lw=1.6,
                label=rf"$\mathcal{{O}}={O_osm:g}$ ($\epsilon=2\times 10^{{-3}}$)",
            )
            ax.axhline(O_osm, color=col, ls=":", lw=1.1, alpha=0.8)

    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Normalized excess volume $V_{\mathrm{ex}}(t) / V_{\mathrm{ex}}(0)$")
    ax.set_title(
        r"(a) Thermodynamic Osmotic Arrest ($\mathcal{G}=20, \mathrm{Pe}=100, \mathcal{P}=0$)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=7.6)

    # (b) Spatial concentration c(r, t) and blister shape h(r, t) at Pe=1 vs Pe=100 (O=0.25, G=20)
    ax = axes[1]
    r_pe1 = results[(20.0, 0.25, 1.0, 1e-2)]
    r_pe100 = results[(20.0, 0.25, 100.0, 1e-2)]
    assert r_pe1.snap_c is not None and r_pe100.snap_c is not None

    # Pick mid-drainage snapshot (~t=0.2) and arrested final snapshot
    idx_mid_1 = int(np.argmin(np.abs(r_pe1.snap_t - 0.25)))
    idx_mid_100 = int(np.argmin(np.abs(r_pe100.snap_t - 0.25)))

    l1 = ax.plot(
        r_pe1.grid.r,
        r_pe1.snap_c[idx_mid_1],
        "C0--",
        lw=1.6,
        label=rf"$c(r)$, $\mathrm{{Pe}}=1$ ($t={r_pe1.snap_t[idx_mid_1]:.2f}$)",
    )
    l2 = ax.plot(
        r_pe100.grid.r,
        r_pe100.snap_c[idx_mid_100],
        "C3-",
        lw=2.0,
        label=rf"$c(r)$, $\mathrm{{Pe}}=100$ ($t={r_pe100.snap_t[idx_mid_100]:.2f}$)",
    )
    l3 = ax.plot(
        r_pe100.grid.r,
        r_pe100.snap_c[-1],
        "C3:",
        lw=1.8,
        label=r"$c(r)$, $\mathrm{Pe}=100$ (arrested)",
    )
    ax.axhline(4.0, color="0.4", ls="-.", lw=1.0, label=r"$c_{\mathrm{eq}} = 1/\mathcal{O} = 4$")
    ax.set_xlim(0.0, 1.2)
    ax.set_ylim(0.0, 5.2)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Solute concentration $c(r, t) = s/h$", color="C3")
    ax.tick_params(axis="y", labelcolor="C3")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    l4 = ax2.plot(
        r_pe1.grid.r,
        r_pe1.snap_h[-1],
        "k--",
        lw=1.5,
        alpha=0.75,
        label=r"Arrested $h(r)$ ($\mathrm{Pe}=1$)",
    )
    l5 = ax2.plot(
        r_pe100.grid.r,
        r_pe100.snap_h[-1],
        "k-",
        lw=1.8,
        alpha=0.75,
        label=r"Arrested $h(r)$ ($\mathrm{Pe}=100$)",
    )
    ax2.set_ylabel(r"Arrested blister height $h(r)$", color="k")
    ax2.set_ylim(0.0, 0.75)

    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(
        lines, [ln.get_label() for ln in lines], frameon=False, loc="upper right", fontsize=7.5
    )
    ax.set_title(
        r"(b) Transient Rim Concentration & Arrested Dome ($\mathcal{O}=0.25, \mathcal{G}=20$)"
    )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_m4b_osmotic_arrest.png", dpi=220)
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
    rows, results = run_osmotic_sweep()
    write_csv(OUT_DIR / "m4b_osmotic_arrest.csv", rows)
    (OUT_DIR / "m4b_osmotic_arrest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_fig3(results)
    n_fail = sum(1 for r in rows if not r["converged"])
    print(f"\nCompleted Part D (M4b): failures={n_fail}/{len(rows)}")


if __name__ == "__main__":
    main()

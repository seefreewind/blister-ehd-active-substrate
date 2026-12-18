"""Gate 2 — Part D: M5 Azimuthal Linear Stability Sweep (m in {2, 3, 4, 6, 8}).

Tests 4 representative evolving axisymmetric base states:
  1. M2 Adhesive Receding Front:       A=1, P=0, G=50, T=0
  2. M2 High-Adhesion Darcy Squeezing: A=0, P=0.5, G=100, T=0
  3. M3 Heterogeneous Pinched Rim:     A=100, P=0, G=20, r_d=0.5, phi_in=0
  4. M4b High-Pe Osmotic Arrest:       A=1, P=0, G=20, O=0.25, Pe=100

Saves:
  - artifacts/gate2/m5_azimuthal_stability.csv / .json
  - artifacts/gate2/fig3_m5_azimuthal_stability.png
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
    StabilitySuiteResult,
    run_azimuthal_stability,
)

OUT_DIR = Path("artifacts/gate2")


def run_m5_stability_sweep() -> tuple[list[dict[str, Any]], dict[str, StabilitySuiteResult]]:
    """Run concurrent azimuthal linear stability sweeps across all 4 regimes."""
    print("=== Gate 2 Part D: M5 Azimuthal Linear Stability Analysis ===")
    modes = [2, 3, 4, 6, 8]

    cases = [
        (
            "1_M2_Adhesive_Receding",
            BlisterParams(
                A=1.0,
                P=0.0,
                T=0.0,
                G=50.0,
                eps=1e-2,
                R_max=4.0,
                N=350,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            SolverConfig(t_end=2.0, dt_init=1e-6, dt_max=5e-3, stop_V_frac=0.05),
            0.85,
        ),
        (
            "2_M2_Darcy_Squeezing",
            BlisterParams(
                A=0.0,
                P=0.5,
                T=0.0,
                G=100.0,
                eps=1e-2,
                R_max=4.0,
                N=350,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            SolverConfig(t_end=0.1, dt_init=1e-7, dt_max=2e-4, stop_V_frac=0.05),
            0.85,
        ),
        (
            "3_M3_Pinched_Rim",
            BlisterParams(
                A=100.0,
                P=0.0,
                T=0.0,
                G=20.0,
                eps=1e-2,
                R_max=4.0,
                N=350,
                phi_in=0.0,
                chi_in=0.0,
                r_d=0.5,
                w_d=0.05,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            SolverConfig(t_end=0.2, dt_init=1e-7, dt_max=5e-4, stop_V_frac=0.05),
            0.55,
        ),
        (
            "4_M4b_Osmotic_Arrest",
            BlisterParams(
                A=1.0,
                P=0.0,
                T=0.0,
                G=20.0,
                eps=1e-2,
                R_max=4.0,
                N=300,
                osmotic=True,
                O_osm=0.25,
                O_p=0.0,
                Pe=100.0,
                gamma_wet=2.0,
            ),
            SolverConfig(t_end=3.0, dt_init=1e-6, dt_max=2e-2),
            0.85,
        ),
    ]

    rows: list[dict[str, Any]] = []
    suite_map: dict[str, StabilitySuiteResult] = {}

    for name, params, cfg, r_pert in cases:
        stab = run_azimuthal_stability(params, modes=modes, cfg=cfg, r_pert=r_pert, w_pert=0.12)
        suite_map[name] = stab
        print(f"  [{name}] status={stab.status} t_final={stab.t[-1]:.4f}")
        for m in modes:
            mr = stab.modes[m]
            # Check whether positive growth is sustained over > 5% of simulation duration
            pos_frac = float(np.mean(mr.sigma[1:] > 0.0)) if mr.sigma.size > 1 else 0.0
            unstable = bool(mr.G_max > 1.05 and pos_frac > 0.05)
            row = {
                "regime": name,
                "m": m,
                "converged": stab.converged,
                "status": stab.status,
                "t_final": float(stab.t[-1]),
                "G_max": mr.G_max,
                "G_final": float(mr.amp_L2[-1]),
                "t_peak": mr.t_peak,
                "sigma_max": mr.sigma_max,
                "sigma_final": float(mr.sigma[-1]),
                "rel_amp_init": float(mr.rel_amp[0]),
                "rel_amp_max": mr.rel_amp_max,
                "pos_sigma_frac": pos_frac,
                "linearly_unstable": unstable,
            }
            rows.append(row)
            print(
                f"    m={m}: G_max={mr.G_max:.4f} (at t={mr.t_peak:.4g}), "
                f"G_end={mr.amp_L2[-1]:.2e}, sigma_max={mr.sigma_max:+.2f}, "
                f"rel_max={mr.rel_amp_max:.3f}, unstable={unstable}"
            )
    return rows, suite_map


def plot_fig3(suite_map: dict[str, StabilitySuiteResult]) -> None:
    """Generate publication-quality fig3_m5_azimuthal_stability.png."""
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
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=220)
    modes = [2, 3, 4, 6, 8]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(modes)))

    titles = {
        "1_M2_Adhesive_Receding": (
            r"(a) M2 Adhesive Receding Front ($\mathcal{A}=1, \mathcal{G}=50$)"
        ),
        "2_M2_Darcy_Squeezing": r"(b) M2 Darcy Squeezing ($\mathcal{P}=0.5, \mathcal{G}=100$)",
        "3_M3_Pinched_Rim": r"(c) M3 Pinched Heterogeneous Rim ($\mathcal{A}=100, r_d=0.5$)",
        "4_M4b_Osmotic_Arrest": r"(d) M4b Osmotic Arrest ($\mathcal{O}=0.25, \mathrm{Pe}=100$)",
    }

    for ax, (key, title) in zip(axes.flat, titles.items()):
        stab = suite_map[key]
        t_norm = stab.t / max(float(stab.t[-1]), 1e-12)
        for col, m in zip(colors, modes):
            mr = stab.modes[m]
            ax.semilogy(
                t_norm,
                np.maximum(mr.amp_L2, 1e-12),
                color=col,
                lw=1.9,
                label=rf"$m={m}$ ($G_{{\max}}={mr.G_max:.2f}$)",
            )
        ax.axhline(1.0, color="0.4", ls="--", lw=1.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(1e-6, max(5.0, 2.0 * max(stab.modes[m].G_max for m in modes)))
        ax.set_xlabel(
            rf"Normalized time $t / t_{{\mathrm{{end}}}}$ ($t_{{\mathrm{{end}}}}={stab.t[-1]:.3g}$)"
        )
        ax.set_ylabel(r"Mode amplification $G_m(t) = \|\tilde{h}_m(t)\|_2 / \|\tilde{h}_m(0)\|_2$")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, loc="lower left", fontsize=7.8)

        # Inset showing normalized radial eigenmode shape for m=2 at t_peak vs t=0
        ins = ax.inset_axes([0.56, 0.56, 0.40, 0.38])
        mr2 = stab.modes[2]
        ins.plot(
            stab.grid.r,
            mr2.h_tilde_init / np.max(np.abs(mr2.h_tilde_init)),
            "0.6",
            ls="--",
            lw=1.1,
            label="t=0",
        )
        fin_norm = mr2.h_tilde_final / max(float(np.max(np.abs(mr2.h_tilde_final))), 1e-30)
        ins.plot(stab.grid.r, fin_norm, "C3-", lw=1.4, label=r"$m=2$ end")
        ins.set_xlim(0.0, 1.2)
        ins.set_ylim(-0.4, 1.1)
        ins.set_xticks([0.0, 0.5, 1.0])
        ins.set_yticks([0.0, 1.0])
        ins.tick_params(labelsize=7)
        ins.set_title(r"$\tilde{h}_2(r)$", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_m5_azimuthal_stability.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, suite_map = run_m5_stability_sweep()
    with (OUT_DIR / "m5_azimuthal_stability.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "m5_azimuthal_stability.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    plot_fig3(suite_map)
    n_fail = sum(1 for r in rows if not r["converged"])
    print(f"Completed Part D (M5): failures={n_fail}/{len(rows)}")


if __name__ == "__main__":
    main()

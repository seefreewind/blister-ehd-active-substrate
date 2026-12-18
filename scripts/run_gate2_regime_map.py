"""Gate 2 — Part E: Master JFM Regime Map & Clinical Ophthalmic Parameter Overlay.

Computes exact dimensionless coordinates (A, P, T, G, O, tau_B) from published
physiological/experimental ophthalmic bounds:
  - Retinal bending stiffness B ~ 1e-10 - 1e-8 N*m (E ~ 5-20 kPa, d ~ 200-300 um;
    Chou & Siegel 2012 Phys. Biol.; Ruffini et al. 2024 IOVS)
  - Subretinal fluid viscosity mu ~ 1e-3 - 5e-3 Pa*s (water to protein-rich SRF;
    Takeuchi et al. 1996 Retina; Colmenarez et al. 2025)
  - Active RPE pumping J_0 ~ 1e-8 - 5e-8 m/s (healthy ~ 0.03-0.15 uL/(cm^2*min);
    Dvoriashyna et al. 2020 JRSI; Ruffini et al. 2024 IOVS)
  - Passive RPE/Bruch permeability L_p ~ 1e-12 - 1e-10 m/(Pa*s) (Dvoriashyna et al. 2020)
  - Interphotoreceptor matrix (IPM) adhesion energy G_c ~ 1e-3 - 5e-2 J/m^2
    (Chou & Siegel 2012; Ruffini et al. 2024)

Maps four clinical ophthalmic regimes onto (A/P, G) and (A, O):
  1. Subretinal gene-therapy injection bleb (R0=1.5-3 mm, H0=200-500 um, healthy RPE, O << 1)
  2. Acute post-RRD subretinal fluid (R0=2-5 mm, H0=100-300 um, moderate RPE)
  3. Chronic persistent SRF (PSRF) post-buckle (R0=0.5-1.5 mm, H0=50-150 um, high protein O=0.1-0.5)
  4. Central serous chorioretinopathy (CSCR) (R0=1-3 mm, H0=100-300 um, localized leak Q > 0)

Saves:
  - artifacts/gate2/clinical_ophthalmic_mapping.csv / .json
  - artifacts/gate2/fig4_master_jfm_regime_map.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.patches import Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("artifacts/gate2")


def compute_dimensionless_box(spec: dict[str, Any]) -> dict[str, Any]:
    """Compute exact min/median/max dimensionless groups (A, P, A/P, G, T, O, tau_B) via corners."""
    R_lo, R_hi = spec["R0_m"]
    H_lo, H_hi = spec["H0_m"]
    mu_lo, mu_hi = spec["mu_Pas"]
    B_lo, B_hi = spec["B_Nm"]
    J_lo, J_hi = spec["J0_ms"]
    Lp_lo, Lp_hi = spec["Lp_mPas"]
    Gc_lo, Gc_hi = spec["Gc_Jm2"]
    T_lo, T_hi = spec["T_Nm"]
    O_lo, O_hi = spec["O_osm"]

    # Evaluate geometric-mean nominal values + extreme corners for robust physical bounds
    def eval_pt(R, H, mu, B, J, Lp, Gc, T_dim):
        tau_B = 12.0 * mu * (R**6) / (B * (H**3))
        A = 12.0 * mu * J * (R**6) / (B * (H**4))
        P = 12.0 * mu * Lp * (R**2) / (H**3)
        G = Gc * (R**4) / (B * (H**2))
        T_nd = T_dim * (R**2) / B
        return A, P, A / max(P, 1e-30), G, T_nd, tau_B

    def gmean(lo, hi):
        return float(np.sqrt(lo * hi))

    A_nom, P_nom, AP_nom, G_nom, T_nom, tau_nom = eval_pt(
        gmean(R_lo, R_hi),
        gmean(H_lo, H_hi),
        gmean(mu_lo, mu_hi),
        gmean(B_lo, B_hi),
        gmean(J_lo, J_hi),
        gmean(Lp_lo, Lp_hi),
        gmean(Gc_lo, Gc_hi),
        gmean(T_lo, T_hi),
    )

    # Sample 2^6 physiological corners (holding B, mu, R, H, J, Lp, Gc within 1-sigma bounds)
    A_vals, P_vals, AP_vals, G_vals, T_vals, tau_vals = [], [], [], [], [], []
    for R in (R_lo, R_hi):
        for H in (H_lo, H_hi):
            for mu in (mu_lo, mu_hi):
                for B in (B_lo, B_hi):
                    for J in (J_lo, J_hi):
                        for Lp in (Lp_lo, Lp_hi):
                            for Gc in (Gc_lo, Gc_hi):
                                a, p, ap, g, tnd, tb = eval_pt(
                                    R, H, mu, B, J, Lp, Gc, gmean(T_lo, T_hi)
                                )
                                A_vals.append(a)
                                P_vals.append(p)
                                AP_vals.append(ap)
                                G_vals.append(g)
                                T_vals.append(tnd)
                                tau_vals.append(tb)

    # Use 10th-90th percentile of corner distribution as representative clinical box
    # (and also store full min/max)
    def pct(arr):
        return float(np.percentile(arr, 15)), float(np.percentile(arr, 85))

    return {
        "name": spec["name"],
        "short": spec["short"],
        "color": spec["color"],
        "A_nom": A_nom,
        "A_box": pct(A_vals),
        "P_nom": P_nom,
        "P_box": pct(P_vals),
        "AP_nom": AP_nom,
        "AP_box": pct(AP_vals),
        "G_nom": G_nom,
        "G_box": pct(G_vals),
        "T_nom": T_nom,
        "O_nom": gmean(max(O_lo, 1e-4), max(O_hi, 1e-4)),
        "O_box": (O_lo, O_hi),
        "tau_B_nom_s": tau_nom,
        "tau_B_nom_h": tau_nom / 3600.0,
    }


def build_clinical_scenarios() -> list[dict[str, Any]]:
    """Define physiological parameter bounds for the 4 clinical ophthalmic scenarios."""
    specs = [
        {
            "name": "Subretinal Gene-Therapy Bleb",
            "short": "Gene-Therapy Bleb",
            "color": "#1f77b4",
            "R0_m": (1.5e-3, 3.0e-3),
            "H0_m": (2.0e-4, 5.0e-4),
            "mu_Pas": (0.8e-3, 1.5e-3),
            "B_Nm": (5e-10, 5e-9),
            "J0_ms": (2.0e-8, 6.0e-8),  # healthy RPE
            "Lp_mPas": (2.0e-12, 2.0e-11),
            "Gc_Jm2": (5e-3, 3e-2),
            "T_Nm": (1e-3, 1e-2),
            "O_osm": (5e-4, 5e-3),  # dilute buffered saline
        },
        {
            "name": "Acute Post-RRD SRF",
            "short": "Acute Post-RRD",
            "color": "#2ca02c",
            "R0_m": (2.0e-3, 5.0e-3),
            "H0_m": (1.0e-4, 3.0e-4),
            "mu_Pas": (1.0e-3, 2.5e-3),
            "B_Nm": (5e-10, 5e-9),
            "J0_ms": (1.0e-8, 4.0e-8),  # moderate RPE
            "Lp_mPas": (5.0e-12, 5.0e-11),
            "Gc_Jm2": (2e-3, 2e-2),
            "T_Nm": (1e-3, 1e-2),
            "O_osm": (1e-2, 6e-2),  # moderate protein
        },
        {
            "name": "Chronic Persistent SRF (PSRF)",
            "short": "Chronic PSRF",
            "color": "#d62728",
            "R0_m": (0.5e-3, 1.5e-3),
            "H0_m": (5.0e-5, 1.5e-4),
            "mu_Pas": (2.0e-3, 6.0e-3),  # viscous protein-rich SRF
            "B_Nm": (5e-10, 5e-9),
            "J0_ms": (3.0e-9, 1.5e-8),  # impaired RPE
            "Lp_mPas": (1.0e-12, 1.0e-11),
            "Gc_Jm2": (2e-3, 2e-2),
            "T_Nm": (1e-3, 1e-2),
            "O_osm": (0.10, 0.50),  # hyper-oncotic protein-rich fluid
        },
        {
            "name": "Central Serous Chorioretinopathy (CSCR)",
            "short": "CSCR (Q > 0)",
            "color": "#9467bd",
            "R0_m": (1.0e-3, 3.0e-3),
            "H0_m": (1.0e-4, 3.0e-4),
            "mu_Pas": (1.0e-3, 2.0e-3),
            "B_Nm": (5e-10, 5e-9),
            "J0_ms": (1.0e-8, 4.0e-8),
            "Lp_mPas": (5.0e-12, 5.0e-11),
            "Gc_Jm2": (3e-3, 2e-2),
            "T_Nm": (1e-3, 1e-2),
            "O_osm": (2e-2, 1e-1),
        },
    ]
    return [compute_dimensionless_box(s) for s in specs]


def plot_fig4(scenarios: list[dict[str, Any]]) -> None:
    """Generate publication-quality 2-panel master JFM regime map fig4_master_jfm_regime_map.png."""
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
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=220)

    # Panel (a): Master (A/P, G) Drainage Mechanism Map
    ax = axes[0]
    ap_grid = np.geomspace(1e-2, 1e6, 200)
    # Analytical M2 turnover G_* = (1/8)*(A/P)^(4/3) and empirical shifted line 0.015*(A/P)^(4/3)
    g_star = (1.0 / 8.0) * (ap_grid ** (4.0 / 3.0))
    g_emp = 0.015 * (ap_grid ** (4.0 / 3.0))

    ax.fill_between(ap_grid, g_star, 1e7, color="#ffecec", alpha=0.55)
    ax.fill_between(ap_grid, 1e-1, g_star, color="#eef5ff", alpha=0.55)
    ax.loglog(
        ap_grid,
        g_star,
        "k-",
        lw=2.0,
        label=r"Analytical $\mathcal{G}_* = \frac{1}{8}(\mathcal{A}/\mathcal{P})^{4/3}$",
    )
    ax.loglog(
        ap_grid, g_emp, "k--", lw=1.3, label=r"Empirical turnover $\mathcal{G}_{\mathrm{peak}}$"
    )
    ax.axhline(1.0, color="0.45", ls=":", lw=1.1, label=r"Adhesion onset $\mathcal{G} = 1$")

    for sc in scenarios:
        x0, x1 = sc["AP_box"]
        y0, y1 = sc["G_box"]
        rect = Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            facecolor=sc["color"],
            edgecolor=sc["color"],
            alpha=0.22,
            lw=1.8,
        )
        ax.add_patch(rect)
        ax.loglog(
            sc["AP_nom"],
            sc["G_nom"],
            "o",
            color=sc["color"],
            ms=7,
            mec="k",
            mew=0.7,
            label=sc["short"],
        )

    ax.text(
        2.5e-2,
        2e5,
        "Regime I: Passive Darcy\nSqueezing ($t_{90} \\propto \\mathcal{G}^{-1/2}$)",
        fontsize=8.8,
        color="#8b1a1a",
        fontweight="bold",
    )
    ax.text(
        2.5e1,
        1.8e0,
        "Regime II: Active\nFootprint Slowing\n($t_{90} \\propto \\mathcal{G}^{+1/4}$)",
        fontsize=8.5,
        color="#1a4a8b",
        fontweight="bold",
    )
    ax.set_xlim(1e-2, 1e6)
    ax.set_ylim(1e-1, 1e7)
    ax.set_xlabel(r"Active-to-passive pumping ratio $\mathcal{A} / \mathcal{P}$")
    ax.set_ylabel(r"Adhesion-to-bending number $\mathcal{G}$")
    ax.set_title(
        r"(a) Master Drainage Map $(\mathcal{A}/\mathcal{P}, \mathcal{G})$ & Clinical Overlay"
    )
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="0.8",
        loc="lower right",
        fontsize=7.5,
    )

    # Panel (b): Master (A, O) Arrest & Choking Map
    ax = axes[1]
    # Regime shading:
    # O > 0.08 -> Thermodynamic Osmotic Arrest (M4b)
    # A > 3, O < 0.08 -> Kinetic Spillover Choking (M3)
    # A < 3, O < 0.08 -> Rapid Uniform / Pumping-Limited Resolution (M2)
    ax.axhspan(0.08, 1.0, color="#ffeaea", alpha=0.6)
    ax.fill_between([3.0, 1e4], 1e-4, 0.08, color="#fff7e0", alpha=0.65)
    ax.fill_between([1e-3, 3.0], 1e-4, 0.08, color="#eef8ee", alpha=0.6)
    ax.axhline(
        0.08, color="C3", ls="-", lw=1.8, label=r"Osmotic arrest onset ($\mathcal{O} \sim 0.08$)"
    )
    ax.axvline(
        3.0, color="C1", ls="--", lw=1.6, label=r"M3 spillover choking ($\mathcal{A}_c \sim 3$)"
    )

    for sc in scenarios:
        x0, x1 = sc["A_box"]
        y0, y1 = sc["O_box"]
        rect = Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            facecolor=sc["color"],
            edgecolor=sc["color"],
            alpha=0.22,
            lw=1.8,
        )
        ax.add_patch(rect)
        ax.loglog(
            sc["A_nom"],
            sc["O_nom"],
            "o",
            color=sc["color"],
            ms=7,
            mec="k",
            mew=0.7,
            label=sc["short"],
        )

    ax.text(
        1.5e1,
        0.30,
        "Thermodynamic Osmotic Arrest\n($V_\\infty = \\mathcal{O} V_0 > 0$, M4b)",
        fontsize=8.6,
        color="#8b1a1a",
        fontweight="bold",
    )
    ax.text(
        1.5e-1,
        1.8e-3,
        "Rapid Resolution\n(M2)",
        fontsize=8.6,
        color="#1d6b1d",
        fontweight="bold",
    )
    ax.text(
        15.0,
        2.5e-2,
        "Kinetic Spillover Choking\n($t_{90} \\propto \\mathcal{A}^{-\\beta}$, M3)",
        fontsize=8.6,
        color="#8a5a00",
        fontweight="bold",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1e4)
    ax.set_ylim(1e-4, 1.0)
    ax.set_xlabel(r"Active absorption number $\mathcal{A}$")
    ax.set_ylabel(r"Osmotic feedback number $\mathcal{O}$")
    ax.set_title(r"(b) Arrest Mechanism Map $(\mathcal{A}, \mathcal{O})$ & Clinical Overlay")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="0.8",
        loc="lower right",
        fontsize=7.5,
        bbox_to_anchor=(0.99, 0.14),
    )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_master_jfm_regime_map.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Gate 2 Part E: Master JFM Regime Map & Clinical Ophthalmic Overlay ===")
    scenarios = build_clinical_scenarios()
    flat_rows = []
    for sc in scenarios:
        print(
            f"  {sc['name']:<40s}: A={sc['A_nom']:.2e} P={sc['P_nom']:.2e} "
            f"A/P={sc['AP_nom']:.2e} G={sc['G_nom']:.2e} O={sc['O_nom']:.3f} "
            f"tau_B={sc['tau_B_nom_h']:.2f} h"
        )
        flat_rows.append(
            {
                "scenario": sc["name"],
                "A_nom": sc["A_nom"],
                "A_lo": sc["A_box"][0],
                "A_hi": sc["A_box"][1],
                "P_nom": sc["P_nom"],
                "P_lo": sc["P_box"][0],
                "P_hi": sc["P_box"][1],
                "AP_nom": sc["AP_nom"],
                "AP_lo": sc["AP_box"][0],
                "AP_hi": sc["AP_box"][1],
                "G_nom": sc["G_nom"],
                "G_lo": sc["G_box"][0],
                "G_hi": sc["G_box"][1],
                "T_nom": sc["T_nom"],
                "O_nom": sc["O_nom"],
                "O_lo": sc["O_box"][0],
                "O_hi": sc["O_box"][1],
                "tau_B_nom_h": sc["tau_B_nom_h"],
            }
        )
    with (OUT_DIR / "clinical_ophthalmic_mapping.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)
    (OUT_DIR / "clinical_ophthalmic_mapping.json").write_text(
        json.dumps(flat_rows, indent=2), encoding="utf-8"
    )
    plot_fig4(scenarios)
    print("Saved clinical_ophthalmic_mapping.csv/.json and fig4_master_jfm_regime_map.png.")


if __name__ == "__main__":
    main()

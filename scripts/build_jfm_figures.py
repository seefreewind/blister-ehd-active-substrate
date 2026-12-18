"""Gate 3.8: Build all 6 publication-grade JFM figures (.pdf vector + 300 DPI .png)
from unified single-source-of-truth JSON records with zero visual overlaps,
zero computer e-notation, clean major-only grids, and harmonized symbols.

Outputs:
  - artifacts/gate3_5/unified_closure_fits.json (single source for Table 2 & Fig 2)
  - manuscript/figures/fig1..6.{pdf,png}
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blister_ehd import (
    BlisterParams,
    PumpClosureModel,
    RadialGrid,
    SolverConfig,
    run_azimuthal_stability,
    solve_blister,
)
from scripts.run_gate1_m2_scaling import fit_finite_time_closure
from scripts.run_gate2_m4a_inflow import make_gaussian_psi

FIG_DIR = Path("manuscript/figures")
G0_DIR = Path("artifacts/gate0")
G1_DIR = Path("artifacts/gate1")
G2_DIR = Path("artifacts/gate2")
G35_DIR = Path("artifacts/gate3_5")

PAL = {
    "blue": "#0072B2",
    "red": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "dark": "#222222",
    "gray": "#666666",
}


def set_jfm_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "axes.linewidth": 0.85,
            "lines.linewidth": 1.7,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
        }
    )


def fmt_sci_tex(val: float, decimals: int = 2) -> str:
    """Format a number in clean LaTeX math notation without computer e-notation."""
    if val == 0.0:
        return "0"
    exp = math.floor(math.log10(abs(val)))
    if -2 <= exp <= 2:
        return f"{val:.{max(decimals - exp, 1)}f}".rstrip("0").rstrip(".")
    mant = val / (10.0**exp)
    mant_str = f"{mant:.{decimals}f}"
    if float(mant_str) >= 10.0:
        mant /= 10.0
        exp += 1
        mant_str = f"{mant:.{decimals}f}"
    return rf"{mant_str}\times 10^{{{exp}}}"


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def panel_label(ax: plt.Axes, text: str, x: float = -0.14, y: float = 1.05) -> None:
    ax.text(
        x, y, text, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left"
    )


def build_fig1() -> None:
    """Fig 1: (a) Clean schematic with zero overlaps; (b) M0 benchmark + clean math inset."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # (a) Schematic
    ax = axes[0]
    r = np.linspace(-1.6, 1.6, 400)
    h = 0.06 + 0.82 * np.where(np.abs(r) < 1.0, (1.0 - r**2) ** 2, 0.0)
    ax.fill_between(r, 0.0, h, color="#d9ecf7", alpha=0.85)
    ax.plot(r, h, color=PAL["blue"], lw=2.4)

    # Taller substrate slabs so text & arrows have generous breathing room
    ax.add_patch(Rectangle((-1.6, -0.25), 1.1, 0.25, facecolor="#c8e6c9", edgecolor="k", lw=0.7))
    ax.add_patch(Rectangle((0.5, -0.25), 1.1, 0.25, facecolor="#c8e6c9", edgecolor="k", lw=0.7))
    ax.add_patch(Rectangle((-0.5, -0.25), 1.0, 0.25, facecolor="#f8d7da", edgecolor="k", lw=0.7))
    ax.axvline(0.0, ymin=0.14, ymax=0.90, color="0.5", ls="-.", lw=0.8)

    # Absorption arrows cleanly flanking "Active (A, P)" labels
    for rx in (-1.47, -0.63, 0.63, 1.47):
        ax.add_patch(
            FancyArrowPatch(
                (rx, 0.04),
                (rx, -0.20),
                arrowstyle="-|>",
                mutation_scale=8.5,
                color=PAL["green"],
                lw=1.3,
            )
        )
    # Inflow arrow starts cleanly above the impaired-core text
    ax.add_patch(
        FancyArrowPatch(
            (0.0, -0.02),
            (0.0, 0.24),
            arrowstyle="-|>",
            mutation_scale=10,
            color=PAL["red"],
            lw=1.6,
        )
    )
    ax.text(0.0, 0.28, r"$\mathcal{Q}\psi(r)$", fontsize=8.8, color=PAL["red"], ha="center")

    # Radial flow arrows
    for sign in (-1.0, 1.0):
        ax.add_patch(
            FancyArrowPatch(
                (sign * 0.22, 0.37),
                (sign * 0.64, 0.23),
                arrowstyle="-|>",
                mutation_scale=9,
                color=PAL["blue"],
                lw=1.3,
            )
        )

    # Offset H(t) arrow slightly right of centerline so it does not overlap Q*psi(r)
    ax.plot([0.0, 0.20], [0.88, 0.88], color="0.35", ls=":", lw=0.8)
    ax.annotate(
        "",
        xy=(0.18, 0.88),
        xytext=(0.18, 0.06),
        arrowprops=dict(arrowstyle="<->", lw=0.9, color="0.2"),
    )
    ax.text(0.23, 0.54, r"$H(t)$", fontsize=9.0, va="center")

    # R(t) dimension arrow
    ax.annotate(
        "", xy=(1.0, 0.97), xytext=(0.0, 0.97), arrowprops=dict(arrowstyle="<->", lw=0.9, color="0.2")
    )
    ax.text(0.50, 1.01, r"$R(t)$", fontsize=9.2, ha="center")

    # Labels for h(r,t), elastic sheet, fluid, substrate, and r=0, r=r_d
    ax.text(-0.56, 0.66, r"$h(r,t)$", fontsize=8.8, color=PAL["blue"], ha="center")
    ax.text(
        1.04,
        0.48,
        r"Elastic sheet" + "\n" + r"($B, T, p_{\mathrm{adh}}$)",
        fontsize=8.3,
        color=PAL["blue"],
        ha="center",
    )
    ax.text(
        -1.06,
        0.48,
        r"Fluid ($\mu$)" + "\n" + r"solute $c(r,t)$",
        fontsize=8.3,
        color=PAL["dark"],
        ha="center",
    )
    ax.text(
        0.0,
        -0.145,
        r"Impaired core" + "\n" + r"($r < r_d$: $\phi_{\mathrm{in}}, \chi_{\mathrm{in}}$)",
        fontsize=7.3,
        ha="center",
        va="center",
        color="#7a1c1c",
    )
    for sx in (-1.05, 1.05):
        ax.text(
            sx,
            -0.13,
            r"Active ($\mathcal{A}, \mathcal{P}$)",
            fontsize=7.5,
            ha="center",
            va="center",
            color="#1b5e20",
        )
    ax.text(1.36, 0.12, r"$h_{\mathrm{eq}} \sim \epsilon$", fontsize=8.2, ha="center")

    # Axis ticks for r=0 and r=r_d beneath the substrate
    ax.plot([0.0, 0.0], [-0.25, -0.28], color="0.3", lw=0.9)
    ax.plot([0.5, 0.5], [-0.25, -0.28], color="0.3", lw=0.9)
    ax.text(0.0, -0.34, r"$r=0$", fontsize=8.0, ha="center", va="top", color="0.2")
    ax.text(0.5, -0.34, r"$r=r_d$", fontsize=8.0, ha="center", va="top", color="0.2")

    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-0.40, 1.12)
    ax.axis("off")
    panel_label(ax, "(a)", x=-0.02, y=1.02)

    # (b) M0 passive benchmark + clean non-overlapping inset
    ax = axes[1]
    ver = json.loads((G0_DIR / "verification_results.json").read_text())
    m0_meta = ver["m0_passive_benchmark"]["P=0_impermeable"]

    p0 = BlisterParams(A=0.0, P=0.0, G=1e-4, G_rep=1e-4, T=0.0, eps=1e-2, R_max=6.0, N=300)
    res0 = solve_blister(p0, SolverConfig(t_end=20.0, dt_init=1e-6, dt_max=0.2))
    ph = BlisterParams(A=0.0, P=1e2, G=1e-4, G_rep=1e-4, T=0.0, eps=1e-2, R_max=6.0, N=300)
    resh = solve_blister(ph, SolverConfig(t_end=0.05, dt_init=1e-7, dt_max=2e-3))

    ax.loglog(res0.t[1:], res0.H[1:], color=PAL["blue"], lw=1.9, label=r"$H(t)$, $\mathcal{P}=0$")
    ax.loglog(
        res0.t[1:],
        res0.R_eff[1:],
        color=PAL["blue"],
        ls="--",
        lw=1.7,
        label=r"$R(t)$, $\mathcal{P}=0$",
    )
    # Truncate Darcy curve cleanly at H >= 0.05 so it never slices through the inset y-label
    mask_h = resh.H[1:] >= 0.05
    ax.loglog(
        resh.t[1:][mask_h],
        resh.H[1:][mask_h],
        color=PAL["red"],
        lw=1.8,
        label=r"$H(t)$, $\mathcal{P}=10^2$ (Darcy)",
    )
    t_ref = np.geomspace(1.0, 20.0, 25)
    ax.loglog(
        t_ref,
        0.34 * t_ref ** (-0.2),
        "k:",
        lw=1.2,
        label=rf"$t^{{-1/5}}$ (fit: {m0_meta['H_power_law']['exponent']:.3f})",
    )
    ax.loglog(
        t_ref,
        1.65 * t_ref**0.1,
        "k-.",
        lw=1.2,
        label=rf"$t^{{+1/10}}$ (fit: {m0_meta['R_power_law']['exponent']:.3f})",
    )
    ax.set_xlim(1e-4, 25.0)
    ax.set_ylim(1.2e-2, 6.0)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Apex height $H(t)$, radius $R(t)$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="upper left", fontsize=7.2, ncol=2, columnspacing=0.9)

    # Inset placed cleanly in open bottom-right space with pure math x-ticks
    eps_runs = ver["epsilon_convergence"]["runs"]
    eps_vals = [eps_runs[k]["eps"] for k in ("eps=2e-02", "eps=1e-02", "eps=5e-03", "eps=2e-03")]
    t90_vals = [eps_runs[k]["t90"] for k in ("eps=2e-02", "eps=1e-02", "eps=5e-03", "eps=2e-03")]
    ins = ax.inset_axes([0.54, 0.14, 0.42, 0.29])
    ins.semilogx(eps_vals, t90_vals, "o-", color=PAL["green"], ms=4.2, lw=1.5)
    ins.set_xticks([2e-3, 5e-3, 1e-2, 2e-2])
    ins.set_xticklabels(
        [r"$2\times 10^{-3}$", r"$5\times 10^{-3}$", r"$10^{-2}$", r"$2\times 10^{-2}$"]
    )
    ins.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ins.set_ylim(0.0142, 0.0153)
    ins.set_yticks([0.0145, 0.0150])
    ins.set_xlabel(r"$\epsilon$", fontsize=7.6, labelpad=1)
    ins.set_ylabel(r"$t_{90}$", fontsize=7.6, labelpad=1)
    ins.tick_params(labelsize=6.5)
    ins.set_title(r"$\epsilon$-conv. (1.1% spread)", fontsize=7.2, pad=2)
    ins.grid(True, which="major", alpha=0.22)

    panel_label(ax, "(b)")
    fig.tight_layout()
    save_fig(fig, "fig1_schematic_and_verification")


def build_fig2_and_unified_closure_json() -> None:
    """Compute unified Table 2 + Fig 2 closure fits from one single source (V/V0 in [0.03, 0.45])."""
    G35_DIR.mkdir(parents=True, exist_ok=True)
    turnover = json.loads((G1_DIR / "m2_turnover.json").read_text())

    all_specs = [
        (
            "1_Bending_Darcy",
            "Bend+Darcy",
            PAL["blue"],
            (1.0, 0.25, 0.5),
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
            0.2,
            2e-4,
            True,
        ),
        (
            "2_Bending_Active",
            "Bend+Active",
            PAL["red"],
            (2.0, 0.5, 1.0),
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
            5.0,
            5e-3,
            True,
        ),
        (
            "3_Tension_Darcy_T200",
            r"Tens+Darcy ($\mathcal{T}=200$)",
            PAL["sky"],
            (1.5, 0.5, 0.5),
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
            0.2,
            2e-4,
            False,
        ),
        (
            "3b_Tension_Darcy_T2000",
            r"Tens+Darcy ($\mathcal{T}=2000$)",
            PAL["green"],
            (1.5, 0.5, 0.5),
            BlisterParams(
                A=0.0,
                P=0.5,
                T=2000.0,
                G=2000.0,
                eps=5e-3,
                R_max=4.0,
                N=600,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            0.05,
            5e-5,
            True,
        ),
        (
            "4_Tension_Active_T200",
            r"Tens+Active ($\mathcal{T}=200$)",
            PAL["orange"],
            (3.0, 1.0, 1.0),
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
            10.0,
            5e-3,
            False,
        ),
        (
            "4b_Tension_Active_T2000",
            r"Tens+Active ($\mathcal{T}=2000$)",
            PAL["purple"],
            (3.0, 1.0, 1.0),
            BlisterParams(
                A=1.0,
                P=0.0,
                T=2000.0,
                G=2000.0,
                eps=5e-3,
                R_max=4.0,
                N=600,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            ),
            5.0,
            2e-3,
            True,
        ),
    ]

    unified_records = []
    plot_cache = []
    for key, short, col, th, params, tend, dtmax, plot_flag in all_specs:
        res = solve_blister(
            params, SolverConfig(t_end=tend, dt_init=1e-7, dt_max=dtmax, stop_V_frac=0.005)
        )
        fit = fit_finite_time_closure(res.t, res.V_ex, res.R_eff, res.H, v_lo=0.03, v_hi=0.45)
        rec = {
            "key": key,
            "short": short,
            "T": params.T,
            "A": params.A,
            "P": params.P,
            "G": params.G,
            "eps": params.eps,
            "v_window": [0.03, 0.45],
            "t_c": fit["t_c"],
            "alpha_V": fit["alpha_V"],
            "alpha_R": fit["alpha_R"],
            "alpha_H": fit["alpha_H"],
            "alpha_V_th": th[0],
            "alpha_R_th": th[1],
            "alpha_H_th": th[2],
            "r2_V": fit["r2_V"],
            "r2_R": fit["r2_R"],
            "r2_H": fit["r2_H"],
        }
        unified_records.append(rec)
        if plot_flag:
            plot_cache.append((rec, col, fit))

    (G35_DIR / "unified_closure_fits.json").write_text(
        json.dumps(unified_records, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # (a) Non-monotonic t90(G) turnover + exact closed-form Eq. (15) curve for P=10^-2
    ax = axes[0]
    for P_val, col, fmt, lbl in [
        (0.0, PAL["blue"], "o-", r"$\mathcal{P}=0$ (pure active)"),
        (1e-2, PAL["red"], "s-", r"$\mathcal{P}=10^{-2}$"),
        (1e-1, PAL["green"], "^-", r"$\mathcal{P}=10^{-1}$"),
    ]:
        sub = [
            r for r in turnover if r["sweep"] == "P_turnover" and r["P"] == P_val and r["G"] > 0
        ]
        ax.loglog([r["G"] for r in sub], [r["t90"] for r in sub], fmt, color=col, ms=4.8, label=lbl)
    sub_t = [r for r in turnover if r["sweep"] == "T_sweep" and r["T"] == 200.0 and r["G"] > 0]
    ax.loglog(
        [r["G"] for r in sub_t],
        [r["t90"] for r in sub_t],
        "D--",
        color=PAL["gray"],
        ms=4.2,
        lw=1.3,
        label=r"$\mathcal{P}=10^{-2}, \mathcal{T}=200$",
    )

    # Exact Eq. (15) curve for P=10^-2 (A=1 -> G_* = 58.02, G_peak = 12.7)
    g_eq = np.geomspace(1.0, 1000.0, 200)
    g_star = (1.0 / 8.0) * (1.0 / 1e-2) ** (4.0 / 3.0)
    x_eq = (g_eq / g_star) ** 0.75
    t90_exact = (g_eq**0.25 / (3.0 * (2.0**0.25))) * (
        (1.0 - np.sqrt(0.1)) - x_eq * np.log((1.0 + x_eq) / (np.sqrt(0.1) + x_eq))
    )
    ax.loglog(
        g_eq, t90_exact, color=PAL["red"], ls=":", lw=1.4, label=r"Eq. (15) ($\mathcal{P}=10^{-2}$)"
    )
    g_pk = 0.219 * g_star
    x_pk = (g_pk / g_star) ** 0.75
    t_pk = (g_pk**0.25 / (3.0 * (2.0**0.25))) * (
        (1.0 - np.sqrt(0.1)) - x_pk * np.log((1.0 + x_pk) / (np.sqrt(0.1) + x_pk))
    )
    ax.plot([g_pk], [t_pk], "*", color="k", ms=7.0, zorder=5)
    ax.annotate(
        r"$\mathcal{G}_{\mathrm{peak}}=12.7$",
        xy=(g_pk, t_pk),
        xytext=(24.0, 0.42),
        fontsize=7.3,
        arrowprops=dict(arrowstyle="->", lw=0.8, color="0.25"),
    )

    g_lo = np.geomspace(10.0, 450.0, 20)
    ax.loglog(g_lo, 0.42 * (g_lo / 10.0) ** 0.25, "k--", lw=1.1, label=r"$\propto \mathcal{G}^{+1/4}$")
    g_hi = np.geomspace(50.0, 900.0, 20)
    ax.loglog(
        g_hi, 0.075 * (g_hi / 50.0) ** (-0.5), "k-.", lw=1.1, label=r"$\propto \mathcal{G}^{-1/2}$"
    )
    ax.set_xlabel(r"Adhesion number $\mathcal{G}$")
    ax.set_ylabel(r"Drainage time $t_{90}$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="lower left", fontsize=7.0)
    panel_label(ax, "(a)")

    # (b, c) Unified curves and legends matching Table 2 verbatim
    ax_v, ax_rh = axes[1], axes[2]
    for rec, col, fit in plot_cache:
        tau_n = fit["tau"] / fit["tau"][0]
        ax_v.loglog(
            tau_n,
            fit["V_m"] / fit["V_m"][0],
            color=col,
            lw=1.9,
            label=rf"{rec['short']}: {rec['alpha_V']:.2f} ({rec['alpha_V_th']:.2f})",
        )
        ax_v.loglog(tau_n, tau_n ** rec["alpha_V_th"], color=col, ls=":", lw=1.1, alpha=0.8)

        lbl_s = rec["short"].replace(r" ($\mathcal{T}=2000$)", "")
        ax_rh.loglog(
            tau_n,
            fit["R_m"] / fit["R_m"][0],
            color=col,
            ls="-",
            lw=1.7,
            label=rf"{lbl_s} $R$: {rec['alpha_R']:.2f} ({rec['alpha_R_th']:.2f})",
        )
        ax_rh.loglog(
            tau_n,
            fit["H_m"] / fit["H_m"][0],
            color=col,
            ls="--",
            lw=1.4,
            label=rf"{lbl_s} $H$: {rec['alpha_H']:.2f} ({rec['alpha_H_th']:.2f})",
        )

    ax_v.annotate(
        "crossover to\nbending (2.0)",
        xy=(0.30, 0.085),
        xytext=(0.08, 0.24),
        fontsize=7.2,
        color=PAL["purple"],
        arrowprops=dict(arrowstyle="->", lw=0.85, color=PAL["purple"]),
    )
    ax_v.set_xlabel(r"Normalized time to closure $(t_c - t)/\tau_0$")
    ax_v.set_ylabel(r"$V_{\mathrm{ex}} / V_{\mathrm{ex},0}$")
    ax_v.grid(True, which="major", alpha=0.22)
    ax_v.legend(
        frameon=False, loc="lower right", fontsize=6.9, title="fit (theory)", title_fontsize=7.0
    )
    panel_label(ax_v, "(b)")

    ax_rh.set_ylim(0.18, 1.08)
    ax_rh.set_xlabel(r"Normalized time to closure $(t_c - t)/\tau_0$")
    ax_rh.set_ylabel(r"$R/R_0$ (solid), $H/H_0$ (dashed)")
    ax_rh.grid(True, which="major", alpha=0.22)
    ax_rh.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        edgecolor="none",
        loc="lower right",
        fontsize=6.5,
        title="fit (theory)",
        title_fontsize=6.7,
    )
    panel_label(ax_rh, "(c)")

    fig.tight_layout()
    save_fig(fig, "fig2_m2_adhesion_turnover")


def build_fig3() -> None:
    """Fig 3: (a) Universal no-reversal + distinct markers; (b) shaded profiles; (c) BL scaling."""
    ma_data = json.loads((G1_DIR / "m3_modelA_n_theorem.json").read_text())
    ma, ma_fits = ma_data["rows"], ma_data["fits"]
    rev = json.loads((G1_DIR / "m3_reversal_sweeps.json").read_text())["rows"]
    bl_data = json.loads((G2_DIR / "m3_spillover_bl.json").read_text())
    bl_rows, bl_fits = bl_data["rows"], bl_data["fits"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # (a) Distinct open/filled markers & line widths so overlapping series remain visible
    ax = axes[0]

    def pser(src, name, **kw):
        sub = sorted(
            [r for r in src if r["series"] == name and r["t90"] is not None], key=lambda x: x["A"]
        )
        ax.loglog([r["A"] for r in sub], [r["t90"] for r in sub], **kw)

    pser(
        ma,
        "ModelA_m3_n4",
        color="0.30",
        ls="--",
        marker="s",
        mfc="none",
        ms=5.8,
        mew=1.1,
        lw=1.3,
        label=r"Model A ($n=3,4,6$)",
    )
    pser(
        rev,
        "B1_P0_G10_phi0",
        color=PAL["red"],
        ls="-",
        marker="o",
        ms=4.6,
        lw=2.0,
        label=r"Model B1 ($\phi_{\mathrm{in}}=0, \mathcal{G}=10$)",
    )
    pser(
        rev,
        "B1_P0_G10_phi001",
        color=PAL["blue"],
        ls=":",
        marker="o",
        mfc="none",
        ms=6.8,
        mew=1.1,
        lw=1.4,
        label=r"Model B1 ($\phi_{\mathrm{in}}=0.01$)",
    )
    pser(
        rev,
        "B2_ps10_G20_phi0",
        color=PAL["green"],
        ls="-.",
        marker="D",
        mfc="none",
        ms=5.2,
        mew=1.1,
        lw=1.5,
        label=r"Model B2 ($p_{\mathrm{stall}}=10$)",
    )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Drainage time $t_{90}$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="lower left", fontsize=7.0)

    # Inset: Model A q_peak(A) with clean decimal y-ticks (3, 4, 5, 6)
    ins = ax.inset_axes([0.50, 0.56, 0.46, 0.39])
    for key, lbl, col, mk in [
        ("ModelA_m2_n3", rf"$n=3$ ({ma_fits['ModelA_m2_n3']['fit_q_exp']:.2f})", PAL["blue"], "o"),
        ("ModelA_m3_n4", rf"$n=4$ ({ma_fits['ModelA_m3_n4']['fit_q_exp']:.2f})", PAL["orange"], "s"),
        ("ModelA_m3_n6", rf"$n=6$ ({ma_fits['ModelA_m3_n6']['fit_q_exp']:.2f})", PAL["red"], "^"),
    ]:
        sub = sorted([r for r in ma if r["series"] == key and r["A"] >= 3.0], key=lambda x: x["A"])
        ins.loglog(
            [r["A"] for r in sub],
            [r["q_neck_peak"] for r in sub],
            f"{mk}-",
            color=col,
            ms=3.4,
            lw=1.3,
            label=lbl,
        )
    ins.set_yticks([3.0, 4.0, 5.0, 6.0])
    ins.set_yticklabels(["3", "4", "5", "6"])
    ins.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ins.set_xlabel(r"$\mathcal{A}$", fontsize=7.2, labelpad=1)
    ins.set_ylabel(r"$q_{\mathrm{peak}}$", fontsize=7.2, labelpad=1)
    ins.tick_params(labelsize=6.6)
    ins.set_title(r"Model A $q_{\mathrm{peak}}(\mathcal{A})$", fontsize=7.1, pad=2)
    ins.legend(frameon=False, loc="upper left", fontsize=6.1, handlelength=1.2)
    ins.grid(True, which="major", alpha=0.22)
    panel_label(ax, "(a)")

    # (b) Spatiotemporal profiles with impaired-core shading, increasing-t arrow, and ell bracket
    ax = axes[1]
    p_hi = BlisterParams(
        A=100.0,
        P=0.0,
        T=0.0,
        G=10.0,
        eps=1e-2,
        R_max=4.0,
        N=400,
        phi_in=0.0,
        chi_in=0.0,
        r_d=0.5,
        w_d=0.05,
        pump_model=PumpClosureModel.WET_FILM_CUTOFF,
        gamma_wet=2.0,
    )
    r_hi = solve_blister(
        p_hi, SolverConfig(t_end=1.0, dt_init=1e-7, dt_max=2e-3, stop_V_frac=0.05, max_snapshots=30)
    )
    ax.axvspan(0.0, 0.5, color="#f8d7da", alpha=0.32, zorder=0)
    idxs = np.unique(np.linspace(0, len(r_hi.snap_t) - 1, 6, dtype=int))
    cols = plt.cm.plasma(np.linspace(0.08, 0.88, len(idxs)))
    for c, idx in zip(cols, idxs):
        t_lbl = fmt_sci_tex(float(r_hi.snap_t[idx]), decimals=1)
        ax.plot(r_hi.grid.r, r_hi.snap_h[idx], color=c, lw=1.7, label=rf"$t={t_lbl}$")
    ax.axvline(0.5, color="0.3", ls=":", lw=1.1, label=r"$r_d=0.5$")
    ax.annotate(
        "",
        xy=(0.18, 0.25),
        xytext=(0.18, 0.82),
        arrowprops=dict(arrowstyle="->", lw=1.1, color="0.25"),
    )
    ax.text(0.20, 0.54, "increasing $t$", fontsize=7.5, color="0.25", rotation=90, va="center")
    # Bracket indicating active foot width ell just outside r_d = 0.5
    ax.annotate(
        "",
        xy=(0.68, 0.14),
        xytext=(0.50, 0.14),
        arrowprops=dict(arrowstyle="<->", lw=0.95, color=PAL["blue"]),
    )
    ax.text(0.59, 0.17, r"$\ell$", fontsize=8.8, color=PAL["blue"], ha="center")
    ax.text(0.05, 0.04, "Impaired core", fontsize=7.2, color="#7a1c1c")

    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Film thickness $h(r,t)$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="upper right", fontsize=6.9, ncol=2, columnspacing=0.8)
    panel_label(ax, "(b)")

    # (c) Spillover BL scaling with decimal y-ticks, p_core^{1/2}, and A^{-1/2} tail reference
    ax = axes[2]
    sub20 = [r for r in bl_rows if r["G"] == 20.0]
    As = np.array([r["A"] for r in sub20])
    ells = np.array([r["ell"] for r in sub20])
    Qs = np.array([r["Q_spill"] for r in sub20])
    Qp = np.array([r["Q_proxy"] for r in sub20])

    l1 = ax.loglog(
        As,
        ells,
        "o-",
        color=PAL["blue"],
        ms=4.8,
        lw=1.8,
        label=rf"$\ell(\mathcal{{A}})$ (fit $\mathcal{{A}}^{{{bl_fits['G=20']['ell_exp']:.2f}}}$)",
    )
    a_r = np.geomspace(10.0, 1000.0, 20)
    l2 = ax.loglog(
        a_r, 0.35 * (a_r / 10.0) ** (-0.25), "k--", lw=1.1, label=r"$\propto \mathcal{A}^{-1/4}$"
    )
    a_tail = np.geomspace(250.0, 1000.0, 10)
    l2b = ax.loglog(
        a_tail,
        0.135 * (a_tail / 250.0) ** (-0.5),
        color=PAL["blue"],
        ls=":",
        lw=1.4,
        label=r"$\propto \mathcal{A}^{-1/2}$ (tail)",
    )
    ax.set_yticks([0.1, 0.2, 0.3, 0.5])
    ax.set_yticklabels(["0.1", "0.2", "0.3", "0.5"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Active foot width $\ell(\mathcal{A})$", color=PAL["blue"])
    ax.tick_params(axis="y", labelcolor=PAL["blue"])
    ax.grid(True, which="major", alpha=0.22)

    ax2 = ax.twinx()
    l3 = ax2.loglog(
        As,
        Qs,
        "s-",
        color=PAL["red"],
        ms=4.8,
        lw=1.8,
        label=rf"$Q_{{\mathrm{{spill}}}}$ (fit $\mathcal{{A}}^{{{bl_fits['G=20']['Q_spill_exp']:.2f}}}$)",
    )
    l4 = ax2.loglog(
        As,
        bl_fits["G=20"]["Q_over_proxy_mean"] * Qp,
        ":",
        color=PAL["red"],
        lw=1.4,
        label=r"BL proxy $\propto \mathcal{A}^{1/2}h_f^{3/2}p_{\mathrm{core}}^{1/2}$",
    )
    ax2.set_ylim(0.12, 260.0)
    ax2.set_ylabel(r"Spillover flux $Q_{\mathrm{spill}}$", color=PAL["red"])
    ax2.tick_params(axis="y", labelcolor=PAL["red"])

    lines = l1 + l2 + l2b + l3 + l4
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        edgecolor="none",
        loc="lower left",
        fontsize=6.4,
    )
    panel_label(ax, "(c)")

    fig.tight_layout()
    save_fig(fig, "fig3_m3_no_reversal_and_spillover")


def build_fig4() -> None:
    """Fig 4: M4a inflow steady states + M4b thermodynamic osmotic arrest & rim polarization."""
    m4a_rows = json.loads((G2_DIR / "m4a_steady_states.json").read_text())["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    ax = axes[0]
    for lbl, col, mk, name in [
        ("P0_G10_T0", PAL["blue"], "o-", r"$\mathcal{P}=0, \mathcal{G}=10$"),
        ("P0_G50_T0", PAL["red"], "s-", r"$\mathcal{P}=0, \mathcal{G}=50$"),
        ("P0_G10_phi0", PAL["green"], "D:", r"$\mathcal{P}=0, \phi_{\mathrm{in}}=0$"),
        ("P005_G10_T0", PAL["orange"], "v-.", r"$\mathcal{P}=0.05, \mathcal{G}=10$"),
    ]:
        sub = [r for r in m4a_rows if r["series"] == lbl and r["R_inf"] > 0.05]
        ax.loglog(
            [r["Q"] for r in sub], [r["R_inf"] for r in sub], mk, color=col, ms=4.8, lw=1.7, label=name
        )
    qr = np.geomspace(0.1, 10.0, 30)
    ax.loglog(qr, np.sqrt(qr / np.pi), "k--", lw=1.2, label=r"$\sqrt{\mathcal{Q}/(\pi\mathcal{A})}$")
    ax.loglog(
        qr, np.sqrt(0.25 + qr / np.pi), "k:", lw=1.1, label=r"$\sqrt{r_d^2 + \mathcal{Q}/(\pi\mathcal{A})}$"
    )
    ax.text(
        0.11,
        0.19,
        r"collapse below $\mathcal{Q}_c$" + "\n" + r"($\mathcal{P}=0.05$, $\mathcal{Q}/\mathcal{A}\leq 3$)",
        fontsize=6.8,
        color="#a66b00",
    )
    ax.set_ylim(0.16, 2.6)
    ax.set_xlabel(r"Sustained inflow ratio $\mathcal{Q}/\mathcal{A}$")
    ax.set_ylabel(r"Steady radius $R_\infty$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="upper left", fontsize=6.9)

    # Uniqueness inset shifted slightly right with R_0=1.5 and R_0=0.3 labeled directly
    grid = RadialGrid.uniform(5.0, 300)
    psi_fn = make_gaussian_psi(grid, 0.2)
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
    ins = ax.inset_axes([0.58, 0.14, 0.39, 0.35])
    for R0_ic, H0_ic, col, ls in [(0.3, 0.2, PAL["blue"], "-"), (1.5, 1.5, PAL["red"], "--")]:
        h0_c = p_h.eps + H0_ic * np.where(grid.r < R0_ic, (1.0 - (grid.r / R0_ic) ** 2) ** 2, 0.0)
        rh = solve_blister(
            p_h, SolverConfig(t_end=8.0, dt_init=1e-6, dt_max=0.3), grid=grid, h0_override=h0_c
        )
        ins.plot(rh.t, rh.V_ex, color=col, ls=ls, lw=1.3)
    ins.text(1.5, 2.3, r"$R_0=1.5$", fontsize=6.5, color=PAL["red"])
    ins.text(1.5, 0.55, r"$R_0=0.3$", fontsize=6.5, color=PAL["blue"])
    ins.set_xlim(0.0, 6.0)
    ins.set_xlabel(r"$t$", fontsize=7.4, labelpad=1)
    ins.set_ylabel(r"$V_{\mathrm{ex}}$", fontsize=7.4, labelpad=1)
    ins.tick_params(labelsize=6.6)
    ins.set_title("Unique steady state", fontsize=7.1, pad=2)
    panel_label(ax, "(a)")

    # (b) M4b arrest
    ax = axes[1]
    for O_osm, col in [(0.0, "0.35"), (0.1, PAL["blue"]), (0.25, PAL["orange"]), (0.5, PAL["red"])]:
        p = BlisterParams(
            A=1.0,
            P=0.0,
            T=0.0,
            G=20.0,
            eps=2e-3,
            R_max=4.0,
            N=450,
            osmotic=True,
            O_osm=O_osm,
            O_p=0.0,
            Pe=100.0,
            gamma_wet=2.0,
        )
        res = solve_blister(
            p,
            SolverConfig(
                t_end=5.0, dt_init=1e-6, dt_max=0.08, stop_V_frac=0.01 if O_osm == 0.0 else None
            ),
        )
        ax.plot(res.t, res.V_ex / res.V_ex[0], color=col, lw=1.9, label=rf"$\mathcal{{O}}={O_osm:g}$")
        if O_osm > 0:
            ax.axhline(O_osm, color=col, ls=":", lw=1.1, alpha=0.85)
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"$V_{\mathrm{ex}}(t) / V_{\mathrm{ex}}(0)$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    panel_label(ax, "(b)")

    # (c) Concentration polarization at eps=10^-2, O=0.25, G=20
    ax = axes[2]
    p1 = BlisterParams(
        A=1.0, P=0.0, T=0.0, G=20.0, eps=1e-2, R_max=4.0, N=350,
        osmotic=True, O_osm=0.25, O_p=0.0, Pe=1.0, gamma_wet=2.0,
    )
    p100 = BlisterParams(
        A=1.0, P=0.0, T=0.0, G=20.0, eps=1e-2, R_max=4.0, N=350,
        osmotic=True, O_osm=0.25, O_p=0.0, Pe=100.0, gamma_wet=2.0,
    )
    r1 = solve_blister(p1, SolverConfig(t_end=6.0, dt_init=1e-6, dt_max=0.1, max_snapshots=35))
    r100 = solve_blister(p100, SolverConfig(t_end=6.0, dt_init=1e-6, dt_max=0.1, max_snapshots=35))
    assert r1.snap_c is not None and r100.snap_c is not None
    i1 = int(np.argmin(np.abs(r1.snap_t - 0.25)))
    i100 = int(np.argmin(np.abs(r100.snap_t - 0.25)))
    ax.plot(
        r1.grid.r, r1.snap_c[i1], color=PAL["blue"], ls="--", lw=1.7,
        label=rf"$\mathrm{{Pe}}=1$ ($t={r1.snap_t[i1]:.2f}$)",
    )
    ax.plot(
        r100.grid.r, r100.snap_c[i100], color=PAL["red"], lw=2.0,
        label=rf"$\mathrm{{Pe}}=100$ ($t={r100.snap_t[i100]:.2f}$)",
    )
    ax.plot(
        r100.grid.r, r100.snap_c[-1], color=PAL["red"], ls=":", lw=1.7,
        label=r"$\mathrm{Pe}=100$ (arrested)",
    )
    ax.axhline(4.0, color="0.4", ls="-.", lw=1.0, label=r"$c_{\mathrm{eq}}=1/\mathcal{O}=4$")
    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(0.0, 4.8)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Solute concentration $c(r,t)$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="upper left", fontsize=7.2)
    panel_label(ax, "(c)")

    fig.tight_layout()
    save_fig(fig, "fig4_m4_inflow_and_osmotic_arrest")


def build_fig5() -> None:
    """Fig 5: M5 azimuthal stability with log-time panel (a), neutral legend (b), R(t) marks (c)."""
    m5_frozen = json.loads((G2_DIR / "m5_azimuthal_stability.json").read_text())
    gmax_map = {(r["regime"], r["m"]): r["G_max"] for r in m5_frozen}

    modes = [2, 3, 4, 6, 8]
    p_rec = BlisterParams(
        A=1.0, P=0.0, T=0.0, G=50.0, eps=1e-2, R_max=4.0, N=350,
        pump_model=PumpClosureModel.WET_FILM_CUTOFF, gamma_wet=2.0,
    )
    s_rec = run_azimuthal_stability(
        p_rec, modes=modes, cfg=SolverConfig(t_end=2.0, dt_init=1e-6, dt_max=5e-3, stop_V_frac=0.05),
        r_pert=0.85, w_pert=0.12,
    )
    s_rec_mid = run_azimuthal_stability(
        p_rec, modes=[2], cfg=SolverConfig(t_end=0.2 * float(s_rec.t[-1]), dt_init=1e-6, dt_max=5e-3),
        r_pert=0.85, w_pert=0.12,
    )
    s_osm = run_azimuthal_stability(
        BlisterParams(
            A=1.0, P=0.0, T=0.0, G=20.0, eps=1e-2, R_max=4.0, N=300,
            osmotic=True, O_osm=0.25, O_p=0.0, Pe=100.0, gamma_wet=2.0,
        ),
        modes=modes, cfg=SolverConfig(t_end=3.0, dt_init=1e-6, dt_max=2e-2), r_pert=0.85, w_pert=0.12,
    )
    s_pin = run_azimuthal_stability(
        BlisterParams(
            A=100.0, P=0.0, T=0.0, G=20.0, eps=1e-2, R_max=4.0, N=350,
            phi_in=0.0, chi_in=0.0, r_d=0.5, w_d=0.05,
            pump_model=PumpClosureModel.WET_FILM_CUTOFF, gamma_wet=2.0,
        ),
        modes=modes, cfg=SolverConfig(t_end=0.2, dt_init=1e-7, dt_max=5e-4, stop_V_frac=0.05),
        r_pert=0.55, w_pert=0.12,
    )
    s_dar = run_azimuthal_stability(
        BlisterParams(
            A=0.0, P=0.5, T=0.0, G=100.0, eps=1e-2, R_max=4.0, N=350,
            pump_model=PumpClosureModel.WET_FILM_CUTOFF, gamma_wet=2.0,
        ),
        modes=modes, cfg=SolverConfig(t_end=0.1, dt_init=1e-7, dt_max=2e-4, stop_V_frac=0.05),
        r_pert=0.85, w_pert=0.12,
    )

    # Also get base-state R_eff(t) for M2 receding to mark R(t) on panel (c)
    base_rec = solve_blister(
        p_rec, SolverConfig(t_end=2.0, dt_init=1e-6, dt_max=5e-3, stop_V_frac=0.05)
    )
    i_pk = int(np.argmax(s_rec.modes[2].amp_L2))
    t_pk = float(s_rec.t[i_pk])
    R_pk = float(np.interp(t_pk, base_rec.t, base_rec.R_eff))
    R_mid = float(np.interp(0.2 * float(s_rec.t[-1]), base_rec.t, base_rec.R_eff))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    cols = plt.cm.viridis(np.linspace(0.08, 0.88, len(modes)))

    # (a) Log normalized time t/t_end in [1e-4, 1] to resolve the transient 2-3x peak cleanly
    ax = axes[0]
    t_rec_n = s_rec.t / s_rec.t[-1]
    t_osm_n = s_osm.t / s_osm.t[-1]
    m_rec = t_rec_n >= 1e-4
    m_osm = t_osm_n >= 1e-4
    for c, m in zip(cols, modes):
        gm = gmax_map[("1_M2_Adhesive_Receding", m)]
        ax.loglog(
            t_rec_n[m_rec],
            np.maximum(s_rec.modes[m].amp_L2[m_rec], 1e-12),
            color=c,
            lw=1.8,
            label=rf"$m={m}$ ({gm:.2f})",
        )
        if m in (2, 4):
            ax.loglog(
                t_osm_n[m_osm],
                np.maximum(s_osm.modes[m].amp_L2[m_osm], 1e-12),
                color=c,
                ls="--",
                lw=1.3,
                alpha=0.85,
            )
    ax.axhline(1.0, color="0.4", ls=":", lw=1.0)
    ax.set_xlim(1e-4, 1.0)
    ax.set_ylim(1e-6, 6.0)
    ax.set_xlabel(r"Normalized time $t / t_{\mathrm{end}}$")
    ax.set_ylabel(r"Amplification $G_m(t) = \|\tilde{h}_m(t)\|_2 / \|\tilde{h}_m(0)\|_2$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(
        frameon=False,
        loc="lower left",
        fontsize=7.0,
        title=r"M2 solid, $G_{\max}$ (M2)" + "\n" + r"M4b arrest (dashed)",
        title_fontsize=7.0,
    )
    panel_label(ax, "(a)")

    # (b) Strictly damped with neutral legend in open upper-right area
    ax = axes[1]
    for c, m in zip(cols, modes):
        ax.semilogy(
            s_pin.t / s_pin.t[-1],
            np.maximum(s_pin.modes[m].amp_L2, 1e-12),
            color=c,
            lw=1.8,
            label=rf"$m={m}$",
        )
        if m in (2, 4):
            ax.semilogy(
                s_dar.t / s_dar.t[-1],
                np.maximum(s_dar.modes[m].amp_L2, 1e-12),
                color=c,
                ls="--",
                lw=1.3,
                alpha=0.85,
            )
    ax.axhline(1.0, color="0.4", ls=":", lw=1.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1e-7, 3.0)
    ax.set_xlabel(r"Normalized time $t / t_{\mathrm{end}}$")
    ax.set_ylabel(r"Amplification $G_m(t)$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(
        frameon=False,
        loc="upper right",
        fontsize=7.1,
        title="M3 pinched (solid)\nM2 Darcy (dashed)",
        title_fontsize=7.1,
    )
    panel_label(ax, "(b)")

    # (c) Normalized m=2 eigenmodes with math G_2 label and instantaneous R(t) markers
    ax = axes[2]
    mr2 = s_rec.modes[2]
    mr2_mid = s_rec_mid.modes[2]
    g2_mid_tex = fmt_sci_tex(float(mr2_mid.amp_L2[-1]), decimals=2)
    ax.plot(
        s_rec.grid.r,
        mr2.h_tilde_init / np.max(np.abs(mr2.h_tilde_init)),
        "0.5",
        ls="--",
        lw=1.4,
        label=r"$t=0$ (initial)",
    )
    ax.plot(
        s_rec.grid.r,
        mr2.h_tilde_peak / np.max(np.abs(mr2.h_tilde_peak)),
        color=PAL["red"],
        lw=1.9,
        label=rf"$t=t_{{\mathrm{{peak}}}}$ ($G_2={gmax_map[('1_M2_Adhesive_Receding', 2)]:.2f}$)",
    )
    ax.plot(
        s_rec_mid.grid.r,
        mr2_mid.h_tilde_final / np.max(np.abs(mr2_mid.h_tilde_final)),
        color=PAL["blue"],
        lw=1.7,
        label=rf"$t=0.2\,t_{{\mathrm{{end}}}}$ ($G_2={g2_mid_tex}$)",
    )
    # Mark instantaneous blister radius R(t) at bottom axis
    for r_val, col, r_lbl in [
        (R_pk, PAL["red"], r"$R(t_{\mathrm{peak}})$"),
        (R_mid, PAL["blue"], r"$R(0.2\,t_{\mathrm{end}})$"),
    ]:
        ax.axvline(r_val, color=col, ls=":", lw=0.95, alpha=0.75)
    ax.text(R_pk + 0.02, -0.58, r"$R_{\mathrm{peak}}$", fontsize=7.0, color=PAL["red"])
    ax.text(R_mid - 0.03, -0.58, r"$R_{0.2}$", fontsize=7.0, color=PAL["blue"], ha="right")

    ax.axhline(0.0, color="0.6", lw=0.7)
    ax.set_xlim(0.0, 1.25)
    ax.set_ylim(-0.68, 1.12)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Normalized mode $\tilde{h}_2(r) / \|\tilde{h}_2\|_\infty$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)
    panel_label(ax, "(c)")

    fig.tight_layout()
    save_fig(fig, "fig5_m5_azimuthal_stability")


def build_fig6() -> None:
    """Fig 6: Master 2-panel regime map with clean major-only grids and non-overlapping labels."""
    rows = json.loads((G2_DIR / "clinical_ophthalmic_mapping.json").read_text())
    colors = [PAL["blue"], PAL["green"], PAL["red"], PAL["purple"]]
    shorts = ["Gene-Therapy Bleb", "Acute Post-RRD", "Chronic PSRF", r"CSCR ($\mathcal{Q}>0$)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))

    # (a) (A/P, G) drainage map
    ax = axes[0]
    ap = np.geomspace(1e-2, 1e6, 200)
    g_star = (1.0 / 8.0) * (ap ** (4.0 / 3.0))
    g_emp = 0.219 * g_star
    ax.fill_between(ap, g_star, 1e7, color="#fde8e8", alpha=0.55)
    ax.fill_between(ap, 1e-1, g_star, color="#e8f1fb", alpha=0.55)
    ax.loglog(ap, g_star, "k-", lw=1.8, label=r"$\mathcal{G}_*=\frac{1}{8}(\mathcal{A}/\mathcal{P})^{4/3}$")
    ax.loglog(ap, g_emp, "k--", lw=1.2, label=r"Analytical peak $0.22\,\mathcal{G}_*$")
    ax.axhline(1.0, color="0.45", ls=":", lw=1.0, label=r"Adhesion onset $\mathcal{G}=1$")

    for sc, col, sh in zip(rows, colors, shorts):
        ax.add_patch(
            Rectangle(
                (sc["AP_lo"], sc["G_lo"]),
                sc["AP_hi"] - sc["AP_lo"],
                sc["G_hi"] - sc["G_lo"],
                facecolor=col,
                edgecolor="none",
                alpha=0.18,
            )
        )
        ax.add_patch(
            Rectangle(
                (sc["AP_lo"], sc["G_lo"]),
                sc["AP_hi"] - sc["AP_lo"],
                sc["G_hi"] - sc["G_lo"],
                facecolor="none",
                edgecolor=col,
                lw=1.2,
                alpha=0.85,
            )
        )
        ax.loglog(sc["AP_nom"], sc["G_nom"], "o", color=col, ms=6.2, mec="k", mew=0.7, label=sh)

    ax.text(
        2.5e-2,
        2.2e5,
        "Regime I: Passive Darcy\nSqueezing ($t_{90}\\propto\\mathcal{G}^{-1/2}$)",
        fontsize=8.2,
        color="#8b1a1a",
        fontweight="bold",
    )
    # Cleanly placed well below G=1 and left of the legend so neither G=1 nor legend touches it
    ax.text(
        1.8e1,
        0.15,
        "Regime II: Active\nFootprint Slowing\n($t_{90}\\propto\\mathcal{G}^{+1/4}$)",
        fontsize=7.8,
        color="#1a4a8b",
        fontweight="bold",
        va="bottom",
    )
    ax.set_xlim(1e-2, 1e6)
    ax.set_ylim(1e-1, 1e7)
    ax.set_xlabel(r"Active-to-passive ratio $\mathcal{A}/\mathcal{P}$")
    ax.set_ylabel(r"Adhesion-to-bending number $\mathcal{G}$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.8", loc="lower right", fontsize=7.1
    )
    panel_label(ax, "(a)")

    # (b) (A, O) arrest mechanism map
    ax = axes[1]
    ax.axhspan(0.08, 1.0, color="#fde8e8", alpha=0.6)
    ax.fill_between([3.0, 1e4], 1e-4, 0.08, color="#fff6dc", alpha=0.65)
    ax.fill_between([1e-3, 3.0], 1e-4, 0.08, color="#eaf7ea", alpha=0.6)
    ax.axhline(0.08, color=PAL["red"], ls="-", lw=1.7, label=r"Osmotic arrest onset ($\mathcal{O}\sim 0.08$)")
    ax.axvline(3.0, color=PAL["orange"], ls="--", lw=1.5, label=r"M3 spillover choking ($\mathcal{A}_c\sim 3$)")

    for sc, col, sh in zip(rows, colors, shorts):
        ax.add_patch(
            Rectangle(
                (sc["A_lo"], sc["O_lo"]),
                sc["A_hi"] - sc["A_lo"],
                sc["O_hi"] - sc["O_lo"],
                facecolor=col,
                edgecolor="none",
                alpha=0.18,
            )
        )
        ax.add_patch(
            Rectangle(
                (sc["A_lo"], sc["O_lo"]),
                sc["A_hi"] - sc["A_lo"],
                sc["O_hi"] - sc["O_lo"],
                facecolor="none",
                edgecolor=col,
                lw=1.2,
                alpha=0.85,
            )
        )
        ax.loglog(sc["A_nom"], sc["O_nom"], "o", color=col, ms=6.2, mec="k", mew=0.7, label=sh)

    ax.text(
        7.5,
        0.30,
        "Thermodynamic Osmotic Arrest\n($V_\\infty = \\mathcal{O}V_0 > 0$, M4b)",
        fontsize=8.1,
        color="#8b1a1a",
        fontweight="bold",
    )
    ax.text(0.14, 1.8e-3, "Rapid Resolution\n(M2)", fontsize=8.1, color="#1d6b1d", fontweight="bold")
    ax.text(
        12.0,
        2.2e-2,
        "Kinetic Spillover Choking\n($t_{90}\\propto\\mathcal{A}^{-\\beta}$, M3)",
        fontsize=8.1,
        color="#8a5a00",
        fontweight="bold",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1e4)
    ax.set_ylim(1e-4, 1.0)
    ax.set_xlabel(r"Active absorption number $\mathcal{A}$")
    ax.set_ylabel(r"Osmotic feedback number $\mathcal{O}$")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.8", loc="lower right", fontsize=7.1
    )
    panel_label(ax, "(b)")

    fig.tight_layout()
    save_fig(fig, "fig6_master_ophthalmic_regime_map")


def main() -> None:
    set_jfm_style()
    print("Building Gate 3.8 polished JFM figures...")
    build_fig1()
    print("  [1/6] fig1_schematic_and_verification.{pdf,png}")
    build_fig2_and_unified_closure_json()
    print("  [2/6] fig2_m2_adhesion_turnover.{pdf,png}")
    build_fig3()
    print("  [3/6] fig3_m3_no_reversal_and_spillover.{pdf,png}")
    build_fig4()
    print("  [4/6] fig4_m4_inflow_and_osmotic_arrest.{pdf,png}")
    build_fig5()
    print("  [5/6] fig5_m5_azimuthal_stability.{pdf,png}")
    build_fig6()
    print("  [6/6] fig6_master_ophthalmic_regime_map.{pdf,png}")
    print("Done.")


if __name__ == "__main__":
    main()

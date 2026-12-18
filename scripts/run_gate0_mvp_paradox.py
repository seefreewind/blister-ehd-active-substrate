"""Gate 0 — Part B: MVP Falsification Experiments (M2 Adhesion Sweep & M3 Hydraulic Isolation).

Experiment 1 (M2 — Adhesion-Induced Footprint Shrinkage on Uniform Substrate):
  phi(r) = 1, T = 0, P = 0.5, A in {0.1, 1.0}, G in {0, 5, 20, 80, 200}.

Experiment 2 (M3 — Peripheral Pinch-Off & Hydraulic Isolation Paradox):
  r_d = 0.5, w_d = 0.05, T = 0,
  phi_in in {0.0, 0.02}, P in {0.2, 0.05}, G in {0, 20, 100},
  A in {1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100}.

Saves:
  - artifacts/gate0/m2_adhesion_sweep.csv / .json
  - artifacts/gate0/m3_hydraulic_isolation.csv / .json
  - artifacts/gate0/fig2_m2_adhesion_sweep.png
  - artifacts/gate0/fig3_m3_hydraulic_isolation.png
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blister_ehd import BlisterParams, SimulationResult, SolverConfig, fit_power_law, solve_blister

OUT_DIR = Path("artifacts/gate0")


def run_with_retry(params: BlisterParams, cfg: SolverConfig) -> SimulationResult:
    """Run solver, retrying once with finer mesh/smaller initial dt if Newton stalls."""
    res = solve_blister(params, cfg)
    if res.converged:
        return res
    retry_n = min(max(params.N + 200, 600), 800)
    retry_params = BlisterParams(
        A=params.A,
        P=params.P,
        T=params.T,
        G=params.G,
        G_rep=params.G_rep,
        Q=params.Q,
        eps=params.eps,
        R_max=params.R_max,
        N=retry_n,
        phi_in=params.phi_in,
        r_d=params.r_d,
        w_d=params.w_d,
        psi_fn=params.psi_fn,
    )
    retry_cfg = SolverConfig(
        t_end=cfg.t_end,
        dt_init=min(cfg.dt_init * 0.1, 1e-7),
        dt_min=1e-13,
        dt_max=min(cfg.dt_max * 0.5, 0.25),
        newton_tol=cfg.newton_tol,
        newton_max_iter=15,
        max_steps=max(cfg.max_steps, 20000),
        stop_V_frac=cfg.stop_V_frac,
        max_snapshots=cfg.max_snapshots,
    )
    return solve_blister(retry_params, retry_cfg)


def run_experiment_1_m2() -> tuple[
    list[dict[str, Any]], dict[tuple[float, float], SimulationResult]
]:
    """Experiment 1 (M2): Uniform substrate adhesion sweep."""
    print("\n=== Experiment 1 (M2): Adhesion-Induced Footprint Shrinkage ===")
    A_vals = [0.1, 1.0]
    G_vals = [0.0, 5.0, 20.0, 80.0, 200.0]
    rows: list[dict[str, Any]] = []
    results: dict[tuple[float, float], SimulationResult] = {}

    for A in A_vals:
        for G in G_vals:
            n_grid = 400 if G <= 20.0 else 600
            params = BlisterParams(
                A=A, P=0.5, T=0.0, G=G, eps=1e-2, R_max=4.0, N=n_grid, phi_in=1.0
            )
            cfg = SolverConfig(
                t_end=50.0, dt_init=1e-6, dt_max=0.2, stop_V_frac=0.05, max_snapshots=30
            )
            res = run_with_retry(params, cfg)
            results[(A, G)] = res
            t50 = res.diagnostics["t50"]
            t90 = res.diagnostics["t90"]
            R_at_t50 = float(np.interp(t50, res.t, res.R_eff)) if t50 is not None else float("nan")
            row = {
                "A": A,
                "P": 0.5,
                "G": G,
                "N": res.grid.N,
                "converged": res.converged,
                "status": res.status,
                "t50": t50,
                "t90": t90,
                "A_times_t90": (A * t90) if t90 is not None else None,
                "R_at_t50": R_at_t50,
                "H_end": res.diagnostics["H_end"],
                "V_ex_frac_end": res.diagnostics["V_ex_frac_end"],
                "max_mass_err_rel": res.max_mass_err_rel,
                "n_steps": res.n_steps,
            }
            rows.append(row)
            print(
                f"  M2 A={A:4.1f} G={G:5.1f}: {res.status:<14s} "
                f"t50={str(round(t50, 5)) if t50 else 'None':>9s} "
                f"t90={str(round(t90, 5)) if t90 else 'None':>9s} "
                f"R(t50)={R_at_t50:.3f} mass_err={res.max_mass_err_rel:.1e}"
            )
    return rows, results


def run_experiment_2_m3() -> tuple[
    list[dict[str, Any]], dict[tuple[float, float, float, float], SimulationResult]
]:
    """Experiment 2 (M3): Peripheral pinch-off & hydraulic isolation paradox sweep."""
    print("\n=== Experiment 2 (M3): Peripheral Pinch-Off & Hydraulic Isolation Paradox ===")
    phi_in_vals = [0.0, 0.02]
    P_vals = [0.2, 0.05]
    G_vals = [0.0, 20.0, 100.0]
    A_vals = [1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0]

    rows: list[dict[str, Any]] = []
    featured: dict[tuple[float, float, float, float], SimulationResult] = {}

    t_start = time.perf_counter()
    total_runs = len(phi_in_vals) * len(P_vals) * len(G_vals) * len(A_vals)
    run_idx = 0

    for phi_in in phi_in_vals:
        for P in P_vals:
            for G in G_vals:
                for A in A_vals:
                    run_idx += 1
                    n_grid = 400 if G <= 20.0 else 500
                    params = BlisterParams(
                        A=A,
                        P=P,
                        T=0.0,
                        G=G,
                        eps=1e-2,
                        R_max=4.0,
                        N=n_grid,
                        phi_in=phi_in,
                        r_d=0.5,
                        w_d=0.05,
                    )
                    cfg = SolverConfig(
                        t_end=200.0,
                        dt_init=1e-6,
                        dt_max=0.5,
                        stop_V_frac=0.05,
                        max_steps=15000,
                        max_snapshots=35,
                    )
                    res = run_with_retry(params, cfg)

                    # Compute neck minimum specifically in the pinch-off zone r in [0.35, 0.75]
                    neck_mask = (res.grid.r >= 0.35) & (res.grid.r <= 0.75)
                    neck_mins = np.min(res.snap_h[:, neck_mask], axis=1)
                    h_neck_min = float(np.min(neck_mins))
                    idx_neck_min = int(np.argmin(neck_mins))
                    t_neck_min = float(res.snap_t[idx_neck_min])
                    # Core pocket height at the moment of minimum neck thickness
                    H_core_at_pinch = float(res.snap_h[idx_neck_min, 0] - res.h_eq[0])
                    pinch_ratio = h_neck_min / max(H_core_at_pinch, 1e-12)

                    # Late-time decay exponent of V_ex if run reached t > 0.5
                    late_fit = fit_power_law(
                        res.t,
                        res.V_ex,
                        t_min=max(0.2 * res.t[-1], 1e-2),
                        t_max=res.t[-1],
                    )

                    t50 = res.diagnostics["t50"]
                    t90 = res.diagnostics["t90"]
                    row = {
                        "phi_in": phi_in,
                        "P": P,
                        "G": G,
                        "A": A,
                        "N": res.grid.N,
                        "converged": res.converged,
                        "status": res.status,
                        "t50": t50,
                        "t90": t90,
                        "A_times_t90": (A * t90) if t90 is not None else None,
                        "V_ex_frac_end": res.diagnostics["V_ex_frac_end"],
                        "H_end": res.diagnostics["H_end"],
                        "h_neck_min": h_neck_min,
                        "h_neck_over_eps": h_neck_min / params.eps,
                        "t_neck_min": t_neck_min,
                        "H_core_at_pinch": H_core_at_pinch,
                        "pinch_ratio": pinch_ratio,
                        "pinched": bool(h_neck_min <= 2.5 * params.eps and H_core_at_pinch > 0.05),
                        "late_V_power_exp": late_fit["exponent"],
                        "max_mass_err_rel": res.max_mass_err_rel,
                        "n_steps": res.n_steps,
                    }
                    rows.append(row)

                    # Retain detailed snapshots for key diagnostic cases
                    if (phi_in == 0.0 and P in (0.2, 0.05) and G in (0.0, 20.0, 100.0)) or (
                        phi_in == 0.02 and P == 0.05 and G == 20.0
                    ):
                        featured[(phi_in, P, G, A)] = res

                    if run_idx % 9 == 0 or not res.converged:
                        elapsed = time.perf_counter() - t_start
                        print(
                            f"  [{run_idx:3d}/{total_runs}] phi_in={phi_in:.2f} P={P:.2f} "
                            f"G={G:5.1f} A={A:6.2f}: {res.status:<14s} "
                            f"t90={f'{t90:.4f}' if t90 is not None else 'None':>8s} "
                            f"h_neck/eps={h_neck_min / params.eps:5.2f} "
                            f"H_core@pinch={H_core_at_pinch:.3f} ({elapsed:.1f}s)"
                        )
    return rows, featured


def plot_m2(
    m2_rows: list[dict[str, Any]], m2_results: dict[tuple[float, float], SimulationResult]
) -> None:
    """Generate fig2_m2_adhesion_sweep.png."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), dpi=200)
    G_vals = [0.0, 5.0, 20.0, 80.0, 200.0]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(G_vals)))

    # (a) V_ex(t)/V_0 for A = 1.0
    ax = axes[0, 0]
    for c, G in zip(colors, G_vals):
        res = m2_results[(1.0, G)]
        ax.plot(res.t, res.V_ex / res.V_ex[0], color=c, lw=1.9, label=rf"$\mathcal{{G}}={G:g}$")
    ax.axhline(0.1, color="0.4", ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 2.0)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"$V_{\mathrm{ex}}(t) / V_{\mathrm{ex}}(0)$")
    ax.set_title(r"(a) Excess Volume Decay ($\mathcal{A}=1.0, \mathcal{P}=0.5$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)

    # (b) Effective radius R(t) for A = 1.0
    ax = axes[0, 1]
    for c, G in zip(colors, G_vals):
        res = m2_results[(1.0, G)]
        ax.plot(res.t, res.R_eff, color=c, lw=1.9, label=rf"$\mathcal{{G}}={G:g}$")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 2.0)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Effective blister radius $R(t)$")
    ax.set_title(r"(b) Adhesion-Driven Footprint Zipping ($\mathcal{A}=1.0$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)

    # (c) t50 and t90 vs G for A = 0.1 and A = 1.0
    ax = axes[1, 0]
    for A_val, marker, col in [(0.1, "o", "C0"), (1.0, "s", "C3")]:
        sub = [r for r in m2_rows if r["A"] == A_val and r["t90"] is not None]
        gs = [r["G"] for r in sub]
        t90s = [r["t90"] for r in sub]
        t50s = [r["t50"] for r in sub]
        ax.plot(
            gs, t90s, f"{marker}-", color=col, lw=2.0, label=rf"$t_{{90}}$, $\mathcal{{A}}={A_val}$"
        )
        ax.plot(
            gs,
            t50s,
            f"{marker}--",
            color=col,
            lw=1.4,
            alpha=0.7,
            label=rf"$t_{{50}}$, $\mathcal{{A}}={A_val}$",
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"Adhesion number $\mathcal{G}$")
    ax.set_ylabel(r"Drainage time $t_{50}, t_{90}$")
    ax.set_title(r"(c) Drainage Time vs. Adhesion Strength $\mathcal{G}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)

    # (d) Profile snapshots h(r, t) comparing G = 0 vs G = 80 at A = 1.0
    ax = axes[1, 1]
    res0 = m2_results[(1.0, 0.0)]
    res80 = m2_results[(1.0, 80.0)]
    for idx_frac, alpha in [(0, 0.35), (0.35, 0.65), (0.7, 1.0)]:
        i0 = int(idx_frac * (len(res0.snap_t) - 1))
        i80 = int(idx_frac * (len(res80.snap_t) - 1))
        ax.plot(
            res0.grid.r,
            res0.snap_h[i0],
            "C0--",
            alpha=alpha,
            lw=1.6,
            label=rf"$\mathcal{{G}}=0$, $t={res0.snap_t[i0]:.3g}$" if idx_frac > 0 else None,
        )
        ax.plot(
            res80.grid.r,
            res80.snap_h[i80],
            "C3-",
            alpha=alpha,
            lw=1.8,
            label=rf"$\mathcal{{G}}=80$, $t={res80.snap_t[i80]:.3g}$" if idx_frac > 0 else None,
        )
    ax.set_xlim(0.0, 1.6)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Film thickness $h(r, t)$")
    ax.set_title(
        r"(d) Blister Profiles: Non-Adhesive ($\mathcal{G}=0$) vs. Adhesive ($\mathcal{G}=80$)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_m2_adhesion_sweep.png", dpi=220)
    plt.close(fig)


def plot_m3(
    m3_rows: list[dict[str, Any]],
    featured: dict[tuple[float, float, float, float], SimulationResult],
) -> None:
    """Generate fig3_m3_hydraulic_isolation.png."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.5), dpi=200)

    # (a) t90 vs A (log-log) for phi_in = 0.0 across P and G
    ax = axes[0, 0]
    series_cfg = [
        (0.0, 0.2, 0.0, "C0", "o", "-"),
        (0.0, 0.2, 20.0, "C1", "s", "-"),
        (0.0, 0.2, 100.0, "C2", "^", "-"),
        (0.0, 0.05, 0.0, "C0", "o", "--"),
        (0.0, 0.05, 20.0, "C3", "s", "--"),
        (0.0, 0.05, 100.0, "C4", "^", "--"),
    ]
    for phi_in, P, G, col, mk, ls in series_cfg:
        sub = sorted(
            [r for r in m3_rows if r["phi_in"] == phi_in and r["P"] == P and r["G"] == G],
            key=lambda x: x["A"],
        )
        As = [r["A"] for r in sub if r["t90"] is not None]
        t90s = [r["t90"] for r in sub if r["t90"] is not None]
        if As:
            ax.loglog(
                As,
                t90s,
                color=col,
                marker=mk,
                ls=ls,
                lw=1.7,
                ms=5,
                label=rf"$\mathcal{{P}}={P:g}, \mathcal{{G}}={G:g}$",
            )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Drainage time $t_{90}$")
    ax.set_title(r"(a) Drainage Time $t_{90}(\mathcal{A})$ ($\phi_{\mathrm{in}}=0.0$, $r_d=0.5$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=8)

    # (b) Dimensionless drainage efficiency A * t90 vs A (and neck pinch-off indicator)
    ax = axes[0, 1]
    for phi_in, P, G, col, mk, ls in series_cfg:
        sub = sorted(
            [r for r in m3_rows if r["phi_in"] == phi_in and r["P"] == P and r["G"] == G],
            key=lambda x: x["A"],
        )
        As = [r["A"] for r in sub if r["A_times_t90"] is not None]
        eff = [r["A_times_t90"] for r in sub if r["A_times_t90"] is not None]
        if As:
            ax.loglog(
                As,
                eff,
                color=col,
                marker=mk,
                ls=ls,
                lw=1.7,
                ms=5,
                label=rf"$\mathcal{{P}}={P:g}, \mathcal{{G}}={G:g}$",
            )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Pumping-time product $\mathcal{A} \cdot t_{90}$")
    ax.set_title(r"(b) Hydraulic Isolation Overhead $\mathcal{A} \cdot t_{90}$ vs. $\mathcal{A}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=8)

    # Pick a strong pinch-off showcase case: phi_in=0.0, P=0.05, G=0.0 (or G=20.0), A=30.0
    show_key = (0.0, 0.05, 0.0, 30.0)
    if show_key not in featured:
        show_key = next(iter(featured.keys()))
    res_show = featured[show_key]
    _, P_s, G_s, A_s = show_key

    # (c) Spatiotemporal profiles h(r, t) showing central pocket trapping & neck pinch-off
    ax = axes[1, 0]
    n_snaps = len(res_show.snap_t)
    pick_idxs = np.unique(np.linspace(0, n_snaps - 1, 7, dtype=int))
    cmap = plt.cm.plasma(np.linspace(0.05, 0.88, len(pick_idxs)))
    for col, idx in zip(cmap, pick_idxs):
        ax.plot(
            res_show.grid.r,
            res_show.snap_h[idx],
            color=col,
            lw=1.8,
            label=rf"$t={res_show.snap_t[idx]:.3g}$",
        )
    ax.axvline(0.5, color="0.3", ls=":", lw=1.2, label=r"$r_d = 0.5$")
    ax.set_xlim(0.0, 1.3)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Film thickness $h(r, t)$")
    ax.set_title(
        rf"(c) Central Pocket Trapping "
        rf"($\mathcal{{A}}={A_s:g}, \mathcal{{P}}={P_s:g}, \mathcal{{G}}={G_s:g}$)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)

    # (d) Neck thickness h_min(t)/eps and radial flux q(r, t) choking
    ax = axes[1, 1]
    neck_mask = (res_show.grid.r >= 0.35) & (res_show.grid.r <= 0.75)
    h_neck_t = np.min(res_show.snap_h[:, neck_mask], axis=1)
    # Peak radial flux across the neck r in [0.4, 0.7]
    r_int = res_show.grid.r_int
    flux_mask = (r_int >= 0.4) & (r_int <= 0.7)
    q_neck_t = np.max(np.abs(res_show.snap_q[:, flux_mask]), axis=1)

    t_pos = np.maximum(res_show.snap_t, 1e-6)
    l1 = ax.loglog(
        t_pos,
        h_neck_t / res_show.params.eps,
        "C3-",
        lw=2.0,
        label=r"$h_{\mathrm{neck}}(t)/\epsilon$",
    )
    ax.axhline(1.0, color="C3", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Normalized neck thickness $h_{\mathrm{neck}}/\epsilon$", color="C3")
    ax.tick_params(axis="y", labelcolor="C3")
    ax.grid(True, which="both", alpha=0.25)

    ax2 = ax.twinx()
    l2 = ax2.loglog(
        t_pos, np.maximum(q_neck_t, 1e-12), "C0--", lw=1.8, label=r"$\max_{r\approx r_d} |q(r,t)|$"
    )
    ax2.set_ylabel(r"Neck radial flux $|q| = |r h^3 p_r|$", color="C0")
    ax2.tick_params(axis="y", labelcolor="C0")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, frameon=False, loc="lower left")
    ax.set_title(r"(d) Neck Pinch-Off & Radial Flux Choking")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_m3_hydraulic_isolation.png", dpi=220)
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
    m2_rows, m2_results = run_experiment_1_m2()
    write_csv(OUT_DIR / "m2_adhesion_sweep.csv", m2_rows)
    (OUT_DIR / "m2_adhesion_sweep.json").write_text(json.dumps(m2_rows, indent=2), encoding="utf-8")
    plot_m2(m2_rows, m2_results)

    m3_rows, m3_featured = run_experiment_2_m3()
    write_csv(OUT_DIR / "m3_hydraulic_isolation.csv", m3_rows)
    (OUT_DIR / "m3_hydraulic_isolation.json").write_text(
        json.dumps(m3_rows, indent=2), encoding="utf-8"
    )
    plot_m3(m3_rows, m3_featured)

    n_fail_m2 = sum(1 for r in m2_rows if not r["converged"])
    n_fail_m3 = sum(1 for r in m3_rows if not r["converged"])
    print(
        f"\nCompleted Part B: M2 failures={n_fail_m2}/{len(m2_rows)}, "
        f"M3 failures={n_fail_m3}/{len(m3_rows)}"
    )


if __name__ == "__main__":
    main()

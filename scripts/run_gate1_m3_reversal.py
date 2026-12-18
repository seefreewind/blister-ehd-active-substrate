"""Gate 1 — Part C: M3 True Non-Monotonic Hydraulic-Isolation Reversal & Cutoff Universality.

1. Model A (UNBOUNDED_STARLING): verify 1 - 3/n suction-vs-choking theorem for
   (m, n) in {(2, 3), (3, 4), (3, 6)} at phi_in=0, chi_in=0, P=0.05, G=20.
2. Model B1 (WET_FILM_CUTOFF) & Model B2 (STALL_PRESSURE):
   5-decade A sweep proving genuine d(t90)/dA > 0 reversal across G, T, P, phi_in, p_stall.
3. eps-sensitivity of A_c vs post-pinch trapped leakage time t_trap (phi_in=0 vs 0.01).
4. Defect radius r_d in {0.35, 0.50, 0.65} scaling of A_c(r_d).

Saves:
  - artifacts/gate1/m3_modelA_n_theorem.csv / .json
  - artifacts/gate1/m3_reversal_sweeps.csv / .json
  - artifacts/gate1/m3_eps_and_rd_sensitivity.csv / .json
  - artifacts/gate1/fig2_m3_reversal_universality.png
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

from blister_ehd import (
    BlisterParams,
    PumpClosureModel,
    SimulationResult,
    SolverConfig,
    fit_power_law,
    solve_blister,
)

OUT_DIR = Path("artifacts/gate1")


def run_with_retry(params: BlisterParams, cfg: SolverConfig) -> SimulationResult:
    """Run solver with one automatic mesh/dt retry if needed."""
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
        N=min(max(params.N + 150, 550), 750),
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
        dt_max=min(cfg.dt_max * 0.5, 5.0),
        newton_tol=cfg.newton_tol,
        newton_max_iter=15,
        max_steps=max(cfg.max_steps, 20000),
        stop_V_frac=cfg.stop_V_frac,
        max_snapshots=cfg.max_snapshots,
    )
    return solve_blister(retry_p, retry_cfg)


def extract_m3_row(label: str, params: BlisterParams, res: SimulationResult) -> dict[str, Any]:
    """Extract standardized diagnostics for one M3 run."""
    rd = params.r_d
    neck_mask = (res.grid.r >= max(0.1, rd - 0.15)) & (res.grid.r <= rd + 0.25)
    neck_mins = np.min(res.snap_h[:, neck_mask], axis=1)
    idx_min = int(np.argmin(neck_mins))
    h_neck_min = float(neck_mins[idx_min])
    H_core_pinch = float(res.snap_h[idx_min, 0] - res.h_eq[0])

    r_int = res.grid.r_int
    flux_mask = (r_int >= max(0.1, rd - 0.1)) & (r_int <= rd + 0.2)
    q_neck_peak = float(np.max(np.abs(res.snap_q[:, flux_mask])))
    q_neck_at_pinch = float(np.max(np.abs(res.snap_q[idx_min, flux_mask])))

    t50 = res.diagnostics["t50"]
    t90 = res.diagnostics["t90"]
    return {
        "series": label,
        "pump_model": params.pump_model.value,
        "m_adh": params.m_adh,
        "n_rep": params.n_rep,
        "phi_in": params.phi_in,
        "chi_in": params.chi_in,
        "P": params.P,
        "G": params.G,
        "T": params.T,
        "r_d": params.r_d,
        "eps": params.eps,
        "p_stall": params.p_stall,
        "A": params.A,
        "N": res.grid.N,
        "converged": res.converged,
        "status": res.status,
        "t50": t50,
        "t90": t90,
        "t_final": res.diagnostics["t_final"],
        "V_ex_frac_end": res.diagnostics["V_ex_frac_end"],
        "h_neck_over_eps": h_neck_min / params.eps,
        "H_core_at_pinch": H_core_pinch,
        "q_neck_peak": q_neck_peak,
        "q_neck_at_pinch": q_neck_at_pinch,
        "max_mass_err_rel": res.max_mass_err_rel,
        "n_steps": res.n_steps,
    }


def summarize_reversal(rows: list[dict[str, Any]], t_cap: float = 5000.0) -> dict[str, Any]:
    """Compute A_c (location of minimum t90 before reversal) and reversal ratio R_rev."""
    sub = sorted(rows, key=lambda r: r["A"])
    As = [r["A"] for r in sub]
    # Use t90 if reached, otherwise t_final as lower bound
    t_eff = [r["t90"] if r["t90"] is not None else min(r["t_final"], t_cap) for r in sub]
    idx_min = int(np.argmin(t_eff))
    t_min = t_eff[idx_min]
    A_c = As[idx_min]
    after = t_eff[idx_min:]
    t_max_after = max(after) if after else t_min
    R_rev = t_max_after / max(t_min, 1e-12)
    reversed_flag = R_rev > 1.05 and idx_min < len(sub) - 1
    return {
        "A_c": A_c,
        "t90_min": t_min,
        "t90_max_after": t_max_after,
        "R_rev": R_rev,
        "reversed": reversed_flag,
        "any_capped": any(r["t90"] is None for r in sub[idx_min:]),
    }


def run_part_c1_model_a_theorem() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Part C.1: Verify 1 - 3/n suction-vs-choking theorem for Model A (n = 3, 4, 6)."""
    print("=== Gate 1 Part C.1: Model A (1 - 3/n) Suction-vs-Choking Theorem ===")
    A_vals = [1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0]
    rows: list[dict[str, Any]] = []
    fits: dict[str, Any] = {}

    for m_adh, n_rep in [(2, 3), (3, 4), (3, 6)]:
        lbl = f"ModelA_m{m_adh}_n{n_rep}"
        s_rows = []
        for A in A_vals:
            p = BlisterParams(
                A=A,
                P=0.05,
                T=0.0,
                G=20.0,
                eps=1e-2,
                R_max=4.0,
                N=400,
                phi_in=0.0,
                chi_in=0.0,
                r_d=0.5,
                w_d=0.05,
                m_adh=m_adh,
                n_rep=n_rep,
                pump_model=PumpClosureModel.UNBOUNDED_STARLING,
            )
            cfg = SolverConfig(t_end=500.0, dt_init=1e-6, dt_max=1.0, stop_V_frac=0.05)
            res = run_with_retry(p, cfg)
            row = extract_m3_row(lbl, p, res)
            rows.append(row)
            s_rows.append(row)

        As_hi = np.array([r["A"] for r in s_rows if r["A"] >= 3.0 and r["t90"] is not None])
        t90_hi = np.array([r["t90"] for r in s_rows if r["A"] >= 3.0 and r["t90"] is not None])
        q_hi = np.array(
            [r["q_neck_peak"] for r in s_rows if r["A"] >= 3.0 and r["t90"] is not None]
        )
        fit_t = fit_power_law(As_hi, t90_hi)
        fit_q = fit_power_law(As_hi, q_hi)
        th_q = 1.0 - 3.0 / n_rep
        fits[lbl] = {
            "m": m_adh,
            "n": n_rep,
            "theory_q_exp": th_q,
            "theory_t90_exp": -th_q,
            "fit_t90_exp": fit_t["exponent"],
            "fit_q_exp": fit_q["exponent"],
            "r2_t90": fit_t["r2"],
            "t90_at_100": s_rows[-1]["t90"],
            "reversal": summarize_reversal(s_rows, t_cap=500.0),
        }
        print(
            f"  {lbl}: t90~A^({fit_t['exponent']:.3f}) [th -{th_q:.2f}], "
            f"q_peak~A^({fit_q['exponent']:.3f}) [th +{th_q:.2f}], "
            f"t90(A=100)={s_rows[-1]['t90']:.4f}"
        )
    return rows, fits


def run_part_c2_b1_b2_reversals() -> tuple[
    list[dict[str, Any]], dict[str, Any], dict[str, SimulationResult]
]:
    """Part C.2: Prove true non-monotonic reversal under Model B1 and Model B2."""
    print("\n=== Gate 1 Part C.2: Model B1 & B2 Non-Monotonic Reversal Sweeps ===")
    A_grid = [1e-2, 3e-2, 1e-1, 3e-1, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 100.0, 300.0, 1000.0]

    series_specs = [
        # Model B1 (P=0, phi_in=0.0): G sweep
        ("B1_P0_G0_phi0", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 0.0, 0.0, 0.0, 20.0),
        ("B1_P0_G10_phi0", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 10.0, 0.0, 0.0, 20.0),
        ("B1_P0_G50_phi0", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 50.0, 0.0, 0.0, 20.0),
        # Model B1 (P=0, phi_in=0.01): finite plateau
        ("B1_P0_G0_phi001", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 0.0, 0.0, 0.01, 20.0),
        ("B1_P0_G10_phi001", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 10.0, 0.0, 0.01, 20.0),
        ("B1_P0_G50_phi001", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 50.0, 0.0, 0.01, 20.0),
        # Model B1 with peripheral permeability P=0.05, impermeable core chi_in=0
        ("B1_P005_G10_phi0", PumpClosureModel.WET_FILM_CUTOFF, 0.05, 10.0, 0.0, 0.0, 20.0),
        ("B1_P005_G10_phi001", PumpClosureModel.WET_FILM_CUTOFF, 0.05, 10.0, 0.0, 0.01, 20.0),
        # Model B1 tension sweep T in {20, 100} at P=0, G=10, phi_in=0.01
        ("B1_P0_G10_T20_phi001", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 10.0, 20.0, 0.01, 20.0),
        ("B1_P0_G10_T100_phi001", PumpClosureModel.WET_FILM_CUTOFF, 0.0, 10.0, 100.0, 0.01, 20.0),
        # Model B2 (STALL_PRESSURE, P=0.05, chi_in=0)
        ("B2_ps10_G0_phi0", PumpClosureModel.STALL_PRESSURE, 0.05, 0.0, 0.0, 0.0, 10.0),
        ("B2_ps10_G20_phi0", PumpClosureModel.STALL_PRESSURE, 0.05, 20.0, 0.0, 0.0, 10.0),
        ("B2_ps50_G20_phi0", PumpClosureModel.STALL_PRESSURE, 0.05, 20.0, 0.0, 0.0, 50.0),
        ("B2_ps10_G20_phi001", PumpClosureModel.STALL_PRESSURE, 0.05, 20.0, 0.0, 0.01, 10.0),
    ]

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    showcase: dict[str, SimulationResult] = {}
    t0 = time.perf_counter()

    for label, model, P, G, T_val, phi_in, p_stall in series_specs:
        s_rows = []
        for A in A_grid:
            n_grid = 400 if (G <= 20.0 and T_val <= 20.0) else 500
            p = BlisterParams(
                A=A,
                P=P,
                T=T_val,
                G=G,
                eps=1e-2,
                R_max=4.0,
                N=n_grid,
                phi_in=phi_in,
                chi_in=0.0,
                r_d=0.5,
                w_d=0.05,
                pump_model=model,
                gamma_wet=2.0,
                p_stall=p_stall,
            )
            cfg = SolverConfig(
                t_end=5000.0,
                dt_init=1e-6,
                dt_max=10.0,
                stop_V_frac=0.05,
                max_steps=15000,
                max_snapshots=35,
            )
            res = run_with_retry(p, cfg)
            row = extract_m3_row(label, p, res)
            all_rows.append(row)
            s_rows.append(row)

            # Save showcase profiles below vs above A_c
            if label == "B1_P0_G10_phi001" and A in (1.0, 100.0):
                showcase[f"A={A:g}"] = res

        rev = summarize_reversal(s_rows, t_cap=5000.0)
        summaries[label] = rev
        n_fail = sum(1 for r in s_rows if not r["converged"])
        print(
            f"  {label:<24s}: rev={str(rev['reversed']):<5s} "
            f"A_c={rev['A_c']:6.2f} t90_min={rev['t90_min']:7.4f} "
            f"t90_max_after={rev['t90_max_after']:8.3f} R_rev={rev['R_rev']:7.2f}x "
            f"fail={n_fail} ({time.perf_counter() - t0:.1f}s)"
        )

    return all_rows, summaries, showcase


def run_part_c3_eps_and_rd() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Part C.3: eps-sensitivity of A_c vs t_trap (phi_in=0 vs 0.01) & r_d scaling of A_c."""
    print("\n=== Gate 1 Part C.3: eps-Scaling & Defect Radius r_d Sensitivity ===")
    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"eps_sweeps": {}, "rd_sweeps": {}}
    A_sub = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]

    for phi_in in [0.0, 0.01]:
        for eps, n_grid in [(2e-2, 350), (1e-2, 400), (5e-3, 550)]:
            lbl = f"eps={eps:.0e}_phi={phi_in:g}"
            s_rows = []
            for A in A_sub:
                p = BlisterParams(
                    A=A,
                    P=0.0,
                    T=0.0,
                    G=10.0,
                    eps=eps,
                    R_max=4.0,
                    N=n_grid,
                    phi_in=phi_in,
                    chi_in=0.0,
                    r_d=0.5,
                    w_d=0.05,
                    pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                    gamma_wet=2.0,
                )
                cfg = SolverConfig(
                    t_end=5000.0, dt_init=1e-6, dt_max=10.0, stop_V_frac=0.05, max_steps=15000
                )
                res = run_with_retry(p, cfg)
                row = extract_m3_row(lbl, p, res)
                rows.append(row)
                s_rows.append(row)
            rev = summarize_reversal(s_rows, t_cap=5000.0)
            meta["eps_sweeps"][lbl] = {
                "phi_in": phi_in,
                "eps": eps,
                **rev,
                "t90_at_300": s_rows[-1]["t90"],
                "V_frac_end_at_300": s_rows[-1]["V_ex_frac_end"],
            }
            print(
                f"  {lbl:<22s}: A_c={rev['A_c']:6.2f} t90_min={rev['t90_min']:.4f} "
                f"t90(A=300)={s_rows[-1]['t90']} R_rev={rev['R_rev']:.2f}x"
            )

    for r_d in [0.35, 0.50, 0.65]:
        lbl = f"rd={r_d:.2f}"
        s_rows = []
        for A in [0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 100.0, 300.0]:
            p = BlisterParams(
                A=A,
                P=0.0,
                T=0.0,
                G=10.0,
                eps=1e-2,
                R_max=4.0,
                N=400,
                phi_in=0.01,
                chi_in=0.0,
                r_d=r_d,
                w_d=0.05,
                pump_model=PumpClosureModel.WET_FILM_CUTOFF,
                gamma_wet=2.0,
            )
            cfg = SolverConfig(
                t_end=5000.0, dt_init=1e-6, dt_max=10.0, stop_V_frac=0.05, max_steps=15000
            )
            res = run_with_retry(p, cfg)
            row = extract_m3_row(lbl, p, res)
            rows.append(row)
            s_rows.append(row)
        rev = summarize_reversal(s_rows, t_cap=5000.0)
        meta["rd_sweeps"][lbl] = {"r_d": r_d, **rev}
        print(
            f"  {lbl:<22s}: A_c={rev['A_c']:6.2f} t90_min={rev['t90_min']:.4f} "
            f"t90_max_after={rev['t90_max_after']:.3f} R_rev={rev['R_rev']:.2f}x"
        )
    return rows, meta


def plot_fig2(
    ma_rows: list[dict[str, Any]],
    rev_rows: list[dict[str, Any]],
    sens_rows: list[dict[str, Any]],
    showcase: dict[str, SimulationResult],
) -> None:
    """Generate publication-quality fig2_m3_reversal_universality.png."""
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
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.6), dpi=220)

    def plot_series(ax, rows_src, series_name, **kw):
        sub = sorted([r for r in rows_src if r["series"] == series_name], key=lambda x: x["A"])
        As = [r["A"] for r in sub if r["t90"] is not None]
        ts = [r["t90"] for r in sub if r["t90"] is not None]
        if As:
            ax.loglog(As, ts, **kw)
        # Mark capped (un-drained at t_end) points as upward triangles
        As_cap = [r["A"] for r in sub if r["t90"] is None]
        ts_cap = [r["t_final"] for r in sub if r["t90"] is None]
        if As_cap:
            ax.loglog(As_cap, ts_cap, "^", color=kw.get("color", "k"), ms=7, mfc="none")

    # (a) Model A (n=3,4,6) vs Model B1 & Model B2 showing true d(t90)/dA > 0 reversal
    ax = axes[0, 0]
    plot_series(
        ax,
        ma_rows,
        "ModelA_m2_n3",
        color="0.55",
        ls=":",
        marker="o",
        ms=4,
        lw=1.4,
        label=r"Model A ($n=3$)",
    )
    plot_series(
        ax,
        ma_rows,
        "ModelA_m3_n4",
        color="0.35",
        ls="--",
        marker="s",
        ms=4,
        lw=1.4,
        label=r"Model A ($n=4$)",
    )
    plot_series(
        ax,
        ma_rows,
        "ModelA_m3_n6",
        color="0.15",
        ls="-.",
        marker="^",
        ms=4,
        lw=1.4,
        label=r"Model A ($n=6$)",
    )
    plot_series(
        ax,
        rev_rows,
        "B1_P0_G10_phi0",
        color="C3",
        ls="-",
        marker="o",
        ms=5,
        lw=2.2,
        label=r"Model B1 ($\phi_{\mathrm{in}}=0, \mathcal{G}=10$)",
    )
    plot_series(
        ax,
        rev_rows,
        "B1_P0_G10_phi001",
        color="C0",
        ls="-",
        marker="s",
        ms=5,
        lw=2.0,
        label=r"Model B1 ($\phi_{\mathrm{in}}=0.01, \mathcal{G}=10$)",
    )
    plot_series(
        ax,
        rev_rows,
        "B2_ps10_G20_phi0",
        color="C2",
        ls="-",
        marker="D",
        ms=4.5,
        lw=2.0,
        label=r"Model B2 ($p_{\mathrm{stall}}=10, \mathcal{G}=20$)",
    )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Drainage time $t_{90}$")
    ax.set_title(r"(a) Cutoff Universality: Crossover to Spillover Choking")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, loc="best", fontsize=7.8)

    # (b) eps-dependence of A_c vs post-pinch leakage time (phi_in=0 vs 0.01)
    ax = axes[0, 1]
    for eps, col in [(2e-2, "C0"), (1e-2, "C1"), (5e-3, "C3")]:
        plot_series(
            ax,
            sens_rows,
            f"eps={eps:.0e}_phi=0",
            color=col,
            ls="-",
            marker="o",
            ms=5,
            lw=1.9,
            label=rf"$\phi_{{\mathrm{{in}}}}=0, \epsilon={eps:.0e}$",
        )
        plot_series(
            ax,
            sens_rows,
            f"eps={eps:.0e}_phi=0.01",
            color=col,
            ls="--",
            marker="s",
            ms=4.5,
            lw=1.6,
            label=rf"$\phi_{{\mathrm{{in}}}}=0.01, \epsilon={eps:.0e}$",
        )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Drainage time $t_{90}$")
    ax.set_title(
        r"(b) $\epsilon$-Invariance of $\mathcal{A}_c$ vs. Precursor Leakage $t_{\mathrm{trap}}$"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=7.6)

    # (c) Spatiotemporal profiles h(r, t) at A < A_c (smooth) vs A > A_c (door-slamming)
    ax = axes[1, 0]
    if "A=1" in showcase and "A=100" in showcase:
        r_lo = showcase["A=1"]
        r_hi = showcase["A=100"]
        for frac, alpha in [(0.3, 0.45), (0.65, 0.75), (0.9, 1.0)]:
            il = int(frac * (len(r_lo.snap_t) - 1))
            ih = int(frac * (len(r_hi.snap_t) - 1))
            ax.plot(
                r_lo.grid.r,
                r_lo.snap_h[il],
                "C0--",
                alpha=alpha,
                lw=1.6,
                label=rf"$\mathcal{{A}}=1<\mathcal{{A}}_c$, $t={r_lo.snap_t[il]:.2g}$"
                if frac > 0.3
                else None,
            )
            ax.plot(
                r_hi.grid.r,
                r_hi.snap_h[ih],
                "C3-",
                alpha=alpha,
                lw=2.0,
                label=rf"$\mathcal{{A}}=100>\mathcal{{A}}_c$, $t={r_hi.snap_t[ih]:.2g}$"
                if frac > 0.3
                else None,
            )
        ax.axvline(0.5, color="0.3", ls=":", lw=1.2, label=r"$r_d = 0.5$")
    ax.set_xlim(0.0, 1.2)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Radial coordinate $r$")
    ax.set_ylabel(r"Film thickness $h(r, t)$")
    ax.set_title(
        r"(c) Smooth Drainage ($\mathcal{A}<\mathcal{A}_c$) "
        r"vs. Door-Slamming ($\mathcal{A}>\mathcal{A}_c$)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7.8)

    # (d) Effect of G, T, r_d on reversal curve & A_c
    ax = axes[1, 1]
    plot_series(
        ax,
        rev_rows,
        "B1_P0_G0_phi001",
        color="C0",
        ls="-",
        marker="o",
        ms=4.5,
        lw=1.8,
        label=r"$\mathcal{G}=0, \mathcal{T}=0, r_d=0.5$",
    )
    plot_series(
        ax,
        rev_rows,
        "B1_P0_G50_phi001",
        color="C3",
        ls="-",
        marker="s",
        ms=4.5,
        lw=1.8,
        label=r"$\mathcal{G}=50, \mathcal{T}=0, r_d=0.5$",
    )
    plot_series(
        ax,
        rev_rows,
        "B1_P0_G10_T100_phi001",
        color="C4",
        ls="--",
        marker="^",
        ms=4.5,
        lw=1.8,
        label=r"$\mathcal{G}=10, \mathcal{T}=100, r_d=0.5$",
    )
    plot_series(
        ax,
        sens_rows,
        "rd=0.35",
        color="C2",
        ls=":",
        marker="v",
        ms=4.5,
        lw=1.7,
        label=r"$\mathcal{G}=10, r_d=0.35$",
    )
    plot_series(
        ax,
        sens_rows,
        "rd=0.65",
        color="C1",
        ls="-.",
        marker="D",
        ms=4.5,
        lw=1.7,
        label=r"$\mathcal{G}=10, r_d=0.65$",
    )
    ax.set_xlabel(r"Peripheral active pumping $\mathcal{A}$")
    ax.set_ylabel(r"Drainage time $t_{90}$")
    ax.set_title(
        r"(d) Parameter Control of $\mathcal{A}_c$ "
        r"($\mathcal{G}, \mathcal{T}, r_d$; $\phi_{\mathrm{in}}=0.01$)"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_m3_reversal_universality.png", dpi=220)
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
    ma_rows, ma_fits = run_part_c1_model_a_theorem()
    write_csv(OUT_DIR / "m3_modelA_n_theorem.csv", ma_rows)
    (OUT_DIR / "m3_modelA_n_theorem.json").write_text(
        json.dumps({"fits": ma_fits, "rows": ma_rows}, indent=2), encoding="utf-8"
    )

    rev_rows, rev_summaries, showcase = run_part_c2_b1_b2_reversals()
    write_csv(OUT_DIR / "m3_reversal_sweeps.csv", rev_rows)
    (OUT_DIR / "m3_reversal_sweeps.json").write_text(
        json.dumps({"summaries": rev_summaries, "rows": rev_rows}, indent=2), encoding="utf-8"
    )

    sens_rows, sens_meta = run_part_c3_eps_and_rd()
    write_csv(OUT_DIR / "m3_eps_and_rd_sensitivity.csv", sens_rows)
    (OUT_DIR / "m3_eps_and_rd_sensitivity.json").write_text(
        json.dumps({"meta": sens_meta, "rows": sens_rows}, indent=2), encoding="utf-8"
    )

    plot_fig2(ma_rows, rev_rows, sens_rows, showcase)
    all_r = ma_rows + rev_rows + sens_rows
    n_fail = sum(1 for r in all_r if not r["converged"])
    print(f"\nCompleted Part C (M3): failures={n_fail}/{len(all_r)}")


if __name__ == "__main__":
    main()

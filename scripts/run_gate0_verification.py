"""Gate 0 — Part A: Rigorous Numerical Verification Suite.

Runs all 5 mandatory Part A checks:
  1. Analytical operator convergence O(dr^2) on (1 - r^2)^2 and (1 - r^2)^4
  2. Exact discrete mass conservation (< 1e-10) for M0 and stiff M2
  3. Mesh (N = 200, 400, 800) and dt_max convergence (< 1% on H(t) and t90)
  4. M0 passive porous benchmark (P = 0, P = 1e-2 bending-spreading; P = 1e2 Darcy collapse)
  5. Precursor-film eps-convergence (eps = 2e-2, 1e-2, 5e-3, 2e-3)

Saves:
  - artifacts/gate0/verification_results.json
  - artifacts/gate0/verification_summary.csv
  - artifacts/gate0/fig1_verification.png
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

from blister_ehd import BlisterParams, RadialGrid, SolverConfig, fit_power_law, solve_blister

OUT_DIR = Path("artifacts/gate0")


def run_operator_convergence() -> dict[str, Any]:
    """Check 1: O(dr^2) convergence of L_r and L_r^2."""
    ns = [100, 200, 400, 800]
    lap_l2, lap_linf, bih_l2 = [], [], []
    bih_quartic_rel = []

    for n in ns:
        grid = RadialGrid.uniform(1.0, n)
        r = grid.r

        h2 = (1.0 - r**2) ** 2
        exact_lap = -8.0 + 16.0 * r**2
        num_lap = grid.L @ h2
        sl = slice(0, n - 1)
        diff = num_lap[sl] - exact_lap[sl]
        lap_l2.append(float(np.sqrt(np.sum(diff**2 * grid.area[sl]) / np.sum(grid.area[sl]))))
        lap_linf.append(float(np.max(np.abs(diff))))

        num_bih2 = grid.L @ num_lap
        interior = r < 0.9
        bih_quartic_rel.append(float(np.max(np.abs(num_bih2[interior] - 64.0)) / 64.0))

        h4 = (1.0 - r**2) ** 4
        exact_bih4 = 384.0 - 2304.0 * r**2 + 2304.0 * r**4
        num_bih4 = grid.L @ (grid.L @ h4)
        sl2 = slice(0, n - 2)
        diff4 = num_bih4[sl2] - exact_bih4[sl2]
        bih_l2.append(float(np.sqrt(np.sum(diff4**2 * grid.area[sl2]) / np.sum(grid.area[sl2]))))

    lap_orders = [float(np.log2(lap_l2[i] / lap_l2[i + 1])) for i in range(len(ns) - 1)]
    bih_orders = [float(np.log2(bih_l2[i] / bih_l2[i + 1])) for i in range(len(ns) - 1)]
    passed = min(lap_orders) > 1.95 and min(bih_orders) > 1.95 and max(bih_quartic_rel) < 1e-4

    return {
        "N": ns,
        "lap_l2": lap_l2,
        "lap_linf": lap_linf,
        "lap_orders": lap_orders,
        "bih_l2": bih_l2,
        "bih_orders": bih_orders,
        "bih_quartic_rel_err": bih_quartic_rel,
        "pass": bool(passed),
    }


def run_mass_conservation() -> dict[str, Any]:
    """Check 2: Discrete mass conservation < 1e-10 for M0 and M2."""
    cases = {
        "M0": BlisterParams(A=0.0, P=1.0, G=0.0, G_rep=1e-4, eps=1e-2, R_max=4.0, N=400),
        "M2": BlisterParams(A=1.0, P=1.0, G=10.0, eps=1e-2, R_max=4.0, N=400),
    }
    out: dict[str, Any] = {}
    all_pass = True
    for name, params in cases.items():
        res = solve_blister(params, SolverConfig(t_end=0.3, dt_init=1e-6, dt_max=1e-2))
        ok = bool(res.converged and res.max_mass_err_rel < 1e-10)
        all_pass = all_pass and ok
        out[name] = {
            "converged": res.converged,
            "status": res.status,
            "max_mass_err_rel": res.max_mass_err_rel,
            "max_mass_err_trap_rel": res.diagnostics["max_mass_err_trap_rel"],
            "n_steps": res.n_steps,
            "t50": res.diagnostics["t50"],
            "t90": res.diagnostics["t90"],
            "pass": ok,
        }
    out["pass"] = all_pass
    return out


def run_mesh_and_dt_convergence() -> tuple[dict[str, Any], dict[str, Any]]:
    """Check 3: Spatial (N = 200, 400, 800) and temporal (dt_max halved) convergence on stiff M3."""
    base_kw = dict(A=1.0, P=0.5, G=20.0, T=0.0, eps=1e-2, R_max=4.0, phi_in=0.02, r_d=0.5, w_d=0.05)
    t_eval = np.array([0.005, 0.01, 0.015, 0.02, 0.025])

    mesh_runs: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    for n in [200, 400, 800]:
        params = BlisterParams(N=n, **base_kw)
        cfg = SolverConfig(t_end=2.0, dt_init=1e-6, dt_max=1e-2, stop_V_frac=0.05)
        res = solve_blister(params, cfg)
        H_eval = [float(np.interp(tv, res.t, res.H)) for tv in t_eval]
        mesh_runs[f"N={n}"] = {
            "N": n,
            "dt_max": 1e-2,
            "converged": res.converged,
            "status": res.status,
            "t50": res.diagnostics["t50"],
            "t90": res.diagnostics["t90"],
            "H_eval": H_eval,
            "max_mass_err_rel": res.max_mass_err_rel,
            "n_steps": res.n_steps,
        }
        curves[f"N={n}"] = {"t": res.t, "H": res.H, "V_ex": res.V_ex}

    # Temporal convergence at N=400 with dt_max halved (5e-3)
    params_dt = BlisterParams(N=400, **base_kw)
    res_dt = solve_blister(
        params_dt, SolverConfig(t_end=2.0, dt_init=1e-6, dt_max=5e-3, stop_V_frac=0.05)
    )
    H_eval_dt = [float(np.interp(tv, res_dt.t, res_dt.H)) for tv in t_eval]
    mesh_runs["N=400_dt_half"] = {
        "N": 400,
        "dt_max": 5e-3,
        "converged": res_dt.converged,
        "status": res_dt.status,
        "t50": res_dt.diagnostics["t50"],
        "t90": res_dt.diagnostics["t90"],
        "H_eval": H_eval_dt,
        "max_mass_err_rel": res_dt.max_mass_err_rel,
        "n_steps": res_dt.n_steps,
    }
    curves["N=400_dt_half"] = {"t": res_dt.t, "H": res_dt.H, "V_ex": res_dt.V_ex}

    ref_t90 = mesh_runs["N=800"]["t90"]
    ref_H = np.array(mesh_runs["N=800"]["H_eval"])

    t90_err_400_vs_800 = abs(mesh_runs["N=400"]["t90"] - ref_t90) / ref_t90
    H_err_400_vs_800 = float(
        np.max(np.abs(np.array(mesh_runs["N=400"]["H_eval"]) - ref_H)) / max(np.max(ref_H), 1e-12)
    )
    t90_err_dt = (
        abs(mesh_runs["N=400_dt_half"]["t90"] - mesh_runs["N=400"]["t90"])
        / mesh_runs["N=400"]["t90"]
    )
    H_err_dt = float(
        np.max(
            np.abs(
                np.array(mesh_runs["N=400_dt_half"]["H_eval"])
                - np.array(mesh_runs["N=400"]["H_eval"])
            )
        )
        / max(np.max(mesh_runs["N=400"]["H_eval"]), 1e-12)
    )

    passed = (
        all(v["converged"] for v in mesh_runs.values())
        and t90_err_400_vs_800 < 0.01
        and H_err_400_vs_800 < 0.01
        and t90_err_dt < 0.01
        and H_err_dt < 0.01
    )

    summary = {
        "t_eval": t_eval.tolist(),
        "runs": mesh_runs,
        "rel_err_t90_400_vs_800": float(t90_err_400_vs_800),
        "rel_err_H_400_vs_800": float(H_err_400_vs_800),
        "rel_err_t90_dt_half": float(t90_err_dt),
        "rel_err_H_dt_half": float(H_err_dt),
        "pass": bool(passed),
    }
    return summary, curves


def run_m0_passive_benchmark() -> tuple[dict[str, Any], dict[str, Any]]:
    """Check 4: M0 passive porous benchmark (P = 0, P = 1e-2, P = 1e2)."""
    # Pure bending-lubrication spreading (P = 0, impermeable substrate, G=G_rep=1e-4 steric)
    p0 = BlisterParams(A=0.0, P=0.0, G=1e-4, G_rep=1e-4, T=0.0, eps=1e-2, R_max=6.0, N=300)
    res0 = solve_blister(p0, SolverConfig(t_end=20.0, dt_init=1e-6, dt_max=0.2))
    fit_H0 = fit_power_law(res0.t, res0.H, t_min=1.0, t_max=20.0)
    fit_R0 = fit_power_law(res0.t, res0.R_eff, t_min=1.0, t_max=20.0)

    # Weak permeability P = 1e-2 (bending-spreading dominated)
    p_low = BlisterParams(A=0.0, P=1e-2, G=1e-4, G_rep=1e-4, T=0.0, eps=1e-2, R_max=6.0, N=300)
    res_low = solve_blister(p_low, SolverConfig(t_end=20.0, dt_init=1e-6, dt_max=0.2))
    fit_H_low = fit_power_law(res_low.t, res_low.H, t_min=1.0, t_max=20.0)
    fit_R_low = fit_power_law(res_low.t, res_low.R_eff, t_min=1.0, t_max=20.0)

    # Strong permeability P = 1e2 (vertical Darcy drainage dominated)
    p_high = BlisterParams(A=0.0, P=1e2, G=1e-4, G_rep=1e-4, T=0.0, eps=1e-2, R_max=6.0, N=300)
    res_high = solve_blister(p_high, SolverConfig(t_end=0.05, dt_init=1e-7, dt_max=2e-3))
    fit_H_high = fit_power_law(res_high.t, res_high.H, t_min=2e-3, t_max=5e-2)

    # Theoretical axisymmetric bending-peeling exponents (Lister, Peng & Neufeld 2013):
    # H ~ t^(-1/5) = -0.200, R ~ t^(1/10) = +0.100
    passed = (
        res0.converged
        and res_low.converged
        and res_high.converged
        and res0.max_mass_err_rel < 1e-10
        and res_low.max_mass_err_rel < 1e-10
        and res_high.max_mass_err_rel < 1e-10
        and abs(fit_H0["exponent"] - (-0.2)) < 0.03
        and abs(fit_R0["exponent"] - 0.1) < 0.02
        and res_high.H[-1] < 0.05
    )

    summary = {
        "P=0_impermeable": {
            "converged": res0.converged,
            "max_mass_err_rel": res0.max_mass_err_rel,
            "H_power_law": fit_H0,
            "R_power_law": fit_R0,
            "theory_H_exp": -0.2,
            "theory_R_exp": 0.1,
        },
        "P=1e-2_weak_porous": {
            "converged": res_low.converged,
            "max_mass_err_rel": res_low.max_mass_err_rel,
            "H_power_law": fit_H_low,
            "R_power_law": fit_R_low,
        },
        "P=1e2_darcy_dominated": {
            "converged": res_high.converged,
            "max_mass_err_rel": res_high.max_mass_err_rel,
            "H_end": float(res_high.H[-1]),
            "H_power_law": fit_H_high,
            "theory_H_exp_biharmonic": -0.5,
        },
        "pass": bool(passed),
    }
    curves = {
        "P=0": {"t": res0.t, "H": res0.H, "R": res0.R_eff},
        "P=1e-2": {"t": res_low.t, "H": res_low.H, "R": res_low.R_eff},
        "P=1e2": {"t": res_high.t, "H": res_high.H, "R": res_high.R_eff},
    }
    return summary, curves


def run_epsilon_convergence() -> tuple[dict[str, Any], dict[str, Any]]:
    """Check 5: Precursor film eps-independence for adhesive M2 down to eps = 2e-3."""
    runs: dict[str, Any] = {}
    curves: dict[str, Any] = {}

    for eps, n_grid in [(2e-2, 400), (1e-2, 400), (5e-3, 600), (2e-3, 800)]:
        params = BlisterParams(A=1.0, P=0.5, G=20.0, T=0.0, eps=eps, R_max=4.0, N=n_grid)
        cfg = SolverConfig(t_end=2.0, dt_init=1e-6, dt_max=1e-2, stop_V_frac=0.05)
        res = solve_blister(params, cfg)
        key = f"eps={eps:.0e}"
        runs[key] = {
            "eps": eps,
            "N": n_grid,
            "converged": res.converged,
            "status": res.status,
            "t50": res.diagnostics["t50"],
            "t90": res.diagnostics["t90"],
            "H_at_t50": float(np.interp(res.diagnostics["t50"], res.t, res.H))
            if res.diagnostics["t50"] is not None
            else float("nan"),
            "R_at_t50": float(np.interp(res.diagnostics["t50"], res.t, res.R_eff))
            if res.diagnostics["t50"] is not None
            else float("nan"),
            "max_mass_err_rel": res.max_mass_err_rel,
            "n_steps": res.n_steps,
        }
        curves[key] = {"t": res.t, "H": res.H, "R": res.R_eff, "V_ex": res.V_ex}

    t90_1e2 = runs["eps=1e-02"]["t90"]
    t90_5e3 = runs["eps=5e-03"]["t90"]
    t90_2e3 = runs["eps=2e-03"]["t90"]
    sens_1e2_vs_5e3 = abs(t90_1e2 - t90_5e3) / t90_5e3
    sens_1e2_vs_2e3 = abs(t90_1e2 - t90_2e3) / t90_2e3
    sens_5e3_vs_2e3 = abs(t90_5e3 - t90_2e3) / t90_2e3

    passed = all(v["converged"] for v in runs.values()) and sens_1e2_vs_2e3 < 0.20

    summary = {
        "runs": runs,
        "rel_diff_t90_1e2_vs_5e3": float(sens_1e2_vs_5e3),
        "rel_diff_t90_1e2_vs_2e3": float(sens_1e2_vs_2e3),
        "rel_diff_t90_5e3_vs_2e3": float(sens_5e3_vs_2e3),
        "pass": bool(passed),
    }
    return summary, curves


def plot_verification(
    op_res: dict[str, Any],
    mesh_curves: dict[str, Any],
    eps_curves: dict[str, Any],
    m0_curves: dict[str, Any],
    m0_res: dict[str, Any],
) -> None:
    """Generate publication-quality 2x2 diagnostic figure fig1_verification.png."""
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
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), dpi=200)

    # Panel A: Spatial operator convergence
    ax = axes[0, 0]
    drs = 1.0 / np.array(op_res["N"], dtype=float)
    ax.loglog(
        drs, op_res["lap_l2"], "o-", lw=1.8, label=r"$\mathcal{L}_r h$ ($L_2$ on $(1-r^2)^2$)"
    )
    ax.loglog(
        drs, op_res["bih_l2"], "s-", lw=1.8, label=r"$\mathcal{L}_r^2 h$ ($L_2$ on $(1-r^2)^4$)"
    )
    ref = op_res["lap_l2"][0] * (drs / drs[0]) ** 2
    ax.loglog(drs, ref * 0.5, "k--", lw=1.2, label=r"$O(\Delta r^2)$ slope")
    ax.set_xlabel(r"Grid spacing $\Delta r$")
    ax.set_ylabel(r"$L_2$ error")
    ax.set_title("(a) Conservative Radial Operator Convergence")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)

    # Panel B: Mesh & dt_max convergence (stiff M3)
    ax = axes[0, 1]
    styles = {
        "N=200": ("C0", "-"),
        "N=400": ("C1", "--"),
        "N=800": ("C2", ":"),
        "N=400_dt_half": ("C3", "-."),
    }
    for label, c in mesh_curves.items():
        col, ls = styles[label]
        ax.plot(c["t"], c["H"], color=col, ls=ls, lw=1.8, label=label)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Apex height $H(t)$")
    ax.set_title(r"(b) Mesh & $\Delta t_{\max}$ Convergence (Stiff M3)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    # Panel C: Precursor-film eps convergence (adhesive M2)
    ax = axes[1, 0]
    for key, c in eps_curves.items():
        ax.plot(c["t"], c["V_ex"] / c["V_ex"][0], lw=1.8, label=key)
    ax.axhline(0.1, color="0.4", ls="--", lw=1.0, label=r"$V_{\mathrm{ex}}/V_0 = 0.1$ ($t_{90}$)")
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Normalized excess volume $V_{\mathrm{ex}}(t)/V_{\mathrm{ex}}(0)$")
    ax.set_title(r"(c) Precursor Film $\epsilon$-Convergence (Adhesive M2, $\mathcal{G}=20$)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    # Panel D: M0 Passive porous benchmark & bending-lubrication power laws
    ax = axes[1, 1]
    c0 = m0_curves["P=0"]
    cl = m0_curves["P=1e-2"]
    ch = m0_curves["P=1e2"]
    ax.loglog(c0["t"][1:], c0["H"][1:], "C0-", lw=2.0, label=r"$H(t)$, $\mathcal{P}=0$")
    ax.loglog(c0["t"][1:], c0["R"][1:], "C0--", lw=1.8, label=r"$R(t)$, $\mathcal{P}=0$")
    ax.loglog(cl["t"][1:], cl["H"][1:], "C1-", lw=1.6, label=r"$H(t)$, $\mathcal{P}=10^{-2}$")
    ax.loglog(
        ch["t"][1:], ch["H"][1:], "C3-", lw=1.8, label=r"$H(t)$, $\mathcal{P}=10^{2}$ (Darcy)"
    )
    t_ref = np.geomspace(1.0, 20.0, 30)
    ax.loglog(
        t_ref,
        0.35 * (t_ref / 1.0) ** (-0.2),
        "k:",
        lw=1.3,
        label=rf"$t^{{-1/5}}$ (fit: {m0_res['P=0_impermeable']['H_power_law']['exponent']:.3f})",
    )
    ax.loglog(
        t_ref,
        1.65 * (t_ref / 1.0) ** 0.1,
        "k-.",
        lw=1.3,
        label=rf"$t^{{+1/10}}$ (fit: {m0_res['P=0_impermeable']['R_power_law']['exponent']:.3f})",
    )
    ax.set_xlim(1e-4, 30.0)
    ax.set_ylim(1e-2, 4.0)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"$H(t)$, $R(t)$")
    ax.set_title(r"(d) M0 Passive Benchmark & Bending-Lubrication Scaling")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="lower left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_verification.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Gate 0 Part A: Numerical Verification ===")

    op_res = run_operator_convergence()
    print(f"[1/5] Operator convergence: pass={op_res['pass']} orders_L={op_res['lap_orders']}")

    mass_res = run_mass_conservation()
    print(
        f"[2/5] Mass conservation: pass={mass_res['pass']} "
        f"M0={mass_res['M0']['max_mass_err_rel']:.2e}, M2={mass_res['M2']['max_mass_err_rel']:.2e}"
    )

    mesh_res, mesh_curves = run_mesh_and_dt_convergence()
    print(
        f"[3/5] Mesh/dt convergence: pass={mesh_res['pass']} "
        f"err_t90(400vs800)={mesh_res['rel_err_t90_400_vs_800'] * 100:.3f}%, "
        f"err_t90(dt/2)={mesh_res['rel_err_t90_dt_half'] * 100:.3f}%"
    )

    m0_res, m0_curves = run_m0_passive_benchmark()
    print(
        f"[4/5] M0 passive benchmark: pass={m0_res['pass']} "
        f"H_exp={m0_res['P=0_impermeable']['H_power_law']['exponent']:.4f} (th -0.2000), "
        f"R_exp={m0_res['P=0_impermeable']['R_power_law']['exponent']:.4f} (th +0.1000)"
    )

    eps_res, eps_curves = run_epsilon_convergence()
    print(
        f"[5/5] Precursor eps-convergence: pass={eps_res['pass']} "
        f"diff(1e-2 vs 5e-3)={eps_res['rel_diff_t90_1e2_vs_5e3'] * 100:.2f}%, "
        f"diff(1e-2 vs 2e-3)={eps_res['rel_diff_t90_1e2_vs_2e3'] * 100:.2f}%"
    )

    all_pass = all(
        [op_res["pass"], mass_res["pass"], mesh_res["pass"], m0_res["pass"], eps_res["pass"]]
    )
    payload = {
        "all_pass": all_pass,
        "operator_convergence": op_res,
        "mass_conservation": mass_res,
        "mesh_and_dt_convergence": mesh_res,
        "m0_passive_benchmark": m0_res,
        "epsilon_convergence": eps_res,
    }
    (OUT_DIR / "verification_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # Write flat CSV summary table
    rows = [
        (
            "1_operator_O_dr2",
            op_res["pass"],
            f"min_order_L={min(op_res['lap_orders']):.3f}, "
            f"min_order_L2={min(op_res['bih_orders']):.3f}",
        ),
        (
            "2_mass_conservation",
            mass_res["pass"],
            f"M0={mass_res['M0']['max_mass_err_rel']:.2e}, "
            f"M2={mass_res['M2']['max_mass_err_rel']:.2e}",
        ),
        (
            "3_mesh_and_dt_conv",
            mesh_res["pass"],
            f"t90_400v800={mesh_res['rel_err_t90_400_vs_800'] * 100:.3f}%, "
            f"dt_half={mesh_res['rel_err_t90_dt_half'] * 100:.3f}%",
        ),
        (
            "4_m0_passive_limits",
            m0_res["pass"],
            f"H_exp={m0_res['P=0_impermeable']['H_power_law']['exponent']:.3f}, "
            f"R_exp={m0_res['P=0_impermeable']['R_power_law']['exponent']:.3f}",
        ),
        (
            "5_epsilon_convergence",
            eps_res["pass"],
            f"1e-2_vs_2e-3={eps_res['rel_diff_t90_1e2_vs_2e3'] * 100:.2f}%",
        ),
    ]
    with (OUT_DIR / "verification_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["check", "pass", "key_metric"])
        w.writerows(rows)

    plot_verification(op_res, mesh_curves, eps_curves, m0_curves, m0_res)
    print(f"Saved verification outputs and fig1_verification.png. ALL_PASS={all_pass}")


if __name__ == "__main__":
    main()

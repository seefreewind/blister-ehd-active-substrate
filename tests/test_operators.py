"""Unit tests for conservative radial FVM operators and analytical sparse Jacobian."""

from __future__ import annotations

import numpy as np

from blister_ehd.operators import (
    RadialGrid,
    compute_residual_and_jacobian,
    div_mobility_grad_p,
)
from blister_ehd.params import BlisterParams, phi_profile


def test_laplacian_second_order_on_blister_polynomial() -> None:
    """Verify O(dr^2) convergence of L_r h on h(r) = (1 - r^2)^2 on [0, 1]."""
    ns = [100, 200, 400]
    errs_l2 = []
    errs_linf = []
    for n in ns:
        grid = RadialGrid.uniform(1.0, n)
        r = grid.r
        h = (1.0 - r**2) ** 2
        exact_lap = -8.0 + 16.0 * r**2
        num_lap = grid.L @ h
        # Exclude the single outer boundary cell (r = 1 - dr/2) where h''(1) = 8 != 0
        # causes an O(dr) one-sided Neumann truncation error; interior is strictly O(dr^2).
        interior = slice(0, n - 1)
        diff = num_lap[interior] - exact_lap[interior]
        l2 = float(
            np.sqrt(np.sum(diff**2 * grid.area[interior]) / np.sum(grid.area[interior]))
        )
        linf = float(np.max(np.abs(diff)))
        errs_l2.append(l2)
        errs_linf.append(linf)

    # Check convergence orders between consecutive refinements
    for i in range(len(ns) - 1):
        order_l2 = np.log2(errs_l2[i] / errs_l2[i + 1])
        order_linf = np.log2(errs_linf[i] / errs_linf[i + 1])
        assert order_l2 > 1.95, f"Expected ~2nd order L2, got {order_l2:.3f}"
        assert order_linf > 1.95, f"Expected ~2nd order Linf, got {order_linf:.3f}"


def test_biharmonic_accuracy_and_second_order_convergence() -> None:
    """Verify L_r^2 h on h = (1 - r^2)^2 (interior) and h = (1 - r^2)^4 (full domain)."""
    # On h = (1 - r^2)^2, exact nabla^4 h = 64 everywhere; away from r=1 Neumann BC, L^2 h = 64.
    for n in [100, 200, 400]:
        grid = RadialGrid.uniform(1.0, n)
        r = grid.r
        h = (1.0 - r**2) ** 2
        biharm = grid.L @ (grid.L @ h)
        interior = r < 0.9
        rel_err = float(np.max(np.abs(biharm[interior] - 64.0))) / 64.0
        # Exact up to float64 roundoff amplified by O(N^4 * eps_mach)
        assert rel_err < 1e-5, f"Expected exact biharmonic on quartic, got rel={rel_err}"

    # On h = (1 - r^2)^4, both h'(1) = 0 and (nabla^2 h)'(1) = 0, so L^2 h is O(dr^2) on [0, 1].
    # h = 1 - 4r^2 + 6r^4 - 4r^6 + r^8
    # nabla^2 h = -16 + 96 r^2 - 144 r^4 + 64 r^6
    # nabla^4 h = 384 - 2304 r^2 + 2304 r^4
    ns = [100, 200, 400]
    errs = []
    for n in ns:
        grid = RadialGrid.uniform(1.0, n)
        r = grid.r
        h = (1.0 - r**2) ** 4
        exact_bih = 384.0 - 2304.0 * r**2 + 2304.0 * r**4
        num_bih = grid.L @ (grid.L @ h)
        # Exclude outer 2 boundary cells affected by one-sided Neumann stencil
        sl = slice(0, n - 2)
        diff = num_bih[sl] - exact_bih[sl]
        l2 = float(np.sqrt(np.sum(diff**2 * grid.area[sl]) / np.sum(grid.area[sl])))
        errs.append(l2)

    for i in range(len(ns) - 1):
        order = np.log2(errs[i] / errs[i + 1])
        assert order > 1.95, f"Expected ~2nd order biharmonic convergence, got {order:.3f}"


def test_discrete_divergence_zero_sum() -> None:
    """Verify exact telescopic conservation: sum_i area_i * D_r(h^3 grad_r p)_i == 0."""
    grid = RadialGrid.uniform(4.0, 200)
    rng = np.random.default_rng(42)
    h = 0.05 + rng.random(grid.N)
    p = rng.standard_normal(grid.N) * 10.0
    div = div_mobility_grad_p(h, p, grid)
    net = abs(float(np.sum(div * grid.area)))
    scale = float(np.sum(np.abs(div) * grid.area))
    assert net / max(scale, 1.0) < 1e-14


def test_analytical_jacobian_matches_finite_difference() -> None:
    """Verify exact sparse analytical Jacobian against centered finite differences."""
    params = BlisterParams(
        A=2.5, P=0.4, T=1.5, G=15.0, Q=0.3, eps=0.02, R_max=3.0, N=30, phi_in=0.1
    )
    grid = RadialGrid.uniform(params.R_max, params.N)
    phi = phi_profile(grid.r, params)
    psi = np.exp(-grid.r**2)

    rng = np.random.default_rng(123)
    h = 0.05 + 0.8 * np.exp(-grid.r**2) + 0.01 * rng.random(grid.N)
    kappa = grid.L @ h + 0.05 * rng.standard_normal(grid.N)
    p = grid.L @ kappa + 0.05 * rng.standard_normal(grid.N)
    U = np.empty(3 * grid.N, dtype=np.float64)
    U[0::3] = h
    U[1::3] = kappa
    U[2::3] = p

    c0 = 1.5
    dt = 0.008
    hist_scaled = -c0 * (h + 0.002 * rng.standard_normal(grid.N))

    _, J_sparse = compute_residual_and_jacobian(
        U, grid, params, phi, psi, c0, hist_scaled, dt, True
    )
    assert J_sparse is not None
    J_ana = J_sparse.toarray()

    J_fd = np.zeros_like(J_ana)
    delta = 1e-7
    for j in range(U.size):
        step = delta * max(1.0, abs(U[j]))
        U_p = U.copy()
        U_m = U.copy()
        U_p[j] += step
        U_m[j] -= step
        F_p, _ = compute_residual_and_jacobian(
            U_p, grid, params, phi, psi, c0, hist_scaled, dt, False
        )
        F_m, _ = compute_residual_and_jacobian(
            U_m, grid, params, phi, psi, c0, hist_scaled, dt, False
        )
        J_fd[:, j] = (F_p - F_m) / (2.0 * step)

    rel_err = float(np.linalg.norm(J_ana - J_fd) / np.linalg.norm(J_fd))
    assert rel_err < 1e-7, f"Analytical Jacobian mismatch: rel_err={rel_err:.3e}"

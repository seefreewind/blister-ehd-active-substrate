"""Conservative cell-centered radial FVM operators and exact sparse Jacobian helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .params import BlisterParams, absorption_flux_and_derivs, dp_adh_dh, p_adh


@dataclass(frozen=True)
class RadialGrid:
    """Cell-centered axisymmetric finite-volume radial grid on [0, R_max]."""

    faces: np.ndarray  # length N + 1, faces[0] = 0, faces[N] = R_max
    r: np.ndarray  # length N, cell centers
    dr: np.ndarray  # length N, cell widths
    a: np.ndarray  # length N, r_i * dr_i = 0.5 * (r_{i+1/2}^2 - r_{i-1/2}^2)
    area: np.ndarray  # length N, 2 * pi * a_i
    r_int: np.ndarray  # length N - 1, interior face radii
    dr_int: np.ndarray  # length N - 1, cell-center spacing r_{i+1} - r_i
    face_coef: np.ndarray  # length N - 1, r_{i+1/2} / dr_{i+1/2}
    L: sparse.csc_matrix  # N x N discrete radial Laplacian with homogeneous Neumann BCs

    @property
    def N(self) -> int:
        return int(self.r.size)

    @property
    def R_max(self) -> float:
        return float(self.faces[-1])

    @classmethod
    def uniform(cls, R_max: float, N: int) -> RadialGrid:
        """Create a uniform cell-centered radial grid on [0, R_max]."""
        faces = np.linspace(0.0, R_max, N + 1, dtype=np.float64)
        return cls.from_faces(faces)

    @classmethod
    def from_faces(cls, faces: np.ndarray) -> RadialGrid:
        """Build radial FVM grid and discrete Laplacian from strictly increasing cell faces."""
        faces = np.asarray(faces, dtype=np.float64)
        if faces.ndim != 1 or faces.size < 3:
            raise ValueError("faces must be a 1D array of length >= 3")
        if faces[0] != 0.0 or np.any(np.diff(faces) <= 0.0):
            raise ValueError("faces must start at 0.0 and be strictly increasing")
        dr = np.diff(faces)
        r = 0.5 * (faces[:-1] + faces[1:])
        a = 0.5 * (faces[1:] ** 2 - faces[:-1] ** 2)
        area = 2.0 * np.pi * a
        r_int = faces[1:-1]
        dr_int = np.diff(r)
        face_coef = r_int / dr_int
        L = build_laplacian_matrix(a, face_coef)
        return cls(
            faces=faces,
            r=r,
            dr=dr,
            a=a,
            area=area,
            r_int=r_int,
            dr_int=dr_int,
            face_coef=face_coef,
            L=L,
        )


def build_laplacian_matrix(a: np.ndarray, face_coef: np.ndarray) -> sparse.csc_matrix:
    """Assemble conservative N x N axisymmetric Laplacian L with zero-flux BCs at r=0 and R_max."""
    n = a.size
    diag = np.zeros(n, dtype=np.float64)
    upper = face_coef / a[:-1]
    lower = face_coef / a[1:]
    diag[:-1] -= upper
    diag[1:] -= lower
    return sparse.diags(
        diagonals=[lower, diag, upper],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csc",
    )


def radial_flux(h: np.ndarray, p: np.ndarray, grid: RadialGrid) -> np.ndarray:
    """Compute interior face volumetric radial flux q_{i+1/2} = -r_{i+1/2} h_{i+1/2}^3 dp/dr."""
    h_face = 0.5 * (h[:-1] + h[1:])
    mob = h_face * h_face * h_face
    return -grid.face_coef * mob * (p[1:] - p[:-1])


def div_mobility_grad_p(h: np.ndarray, p: np.ndarray, grid: RadialGrid) -> np.ndarray:
    """Compute conservative FVM divergence D_r(h^3 grad_r p) = (1/a_i)(F_{i+1/2} - F_{i-1/2})."""
    h_face = 0.5 * (h[:-1] + h[1:])
    mob = h_face * h_face * h_face
    flux = grid.face_coef * mob * (p[1:] - p[:-1])
    out = np.zeros(grid.N, dtype=np.float64)
    out[:-1] += flux / grid.a[:-1]
    out[1:] -= flux / grid.a[1:]
    return out


def compute_residual_and_jacobian(
    U: np.ndarray,
    grid: RadialGrid,
    params: BlisterParams,
    phi: np.ndarray,
    psi: np.ndarray,
    c0: float,
    hist_scaled: np.ndarray,
    dt: float,
    need_jacobian: bool = True,
    chi: np.ndarray | None = None,
) -> tuple[np.ndarray, sparse.csc_matrix | None]:
    """Assemble coupled 3-variable residual F(U) and exact analytical sparse Jacobian dF/dU.

    Unknown ordering: U = [h_0, kappa_0, p_0, h_1, kappa_1, p_1, ...].
    Equations per cell i (dt-scaled conservation equation for O(1) conditioning as dt -> 0):
        F1_i = kappa_i - (L h)_i = 0
        F2_i = p_i - (L kappa)_i + T * kappa_i - p_adh(h_i) = 0
        F3_i = c0 * h_i + hist_scaled_i
               + dt * (-D_r(h^3 grad_r p)_i + J_abs(h_i, p_i) - Q * psi_i) = 0
    """
    n = grid.N
    chi_arr = np.ones(n, dtype=np.float64) if chi is None else chi

    h = U[0::3]
    kappa = U[1::3]
    p = U[2::3]

    Lh = grid.L @ h
    Lkappa = grid.L @ kappa
    padh = p_adh(h, params)
    J_abs, dJ_dh, dJ_dp, _ = absorption_flux_and_derivs(h, p, phi, chi_arr, params)

    h_face = 0.5 * (h[:-1] + h[1:])
    h_face2 = h_face * h_face
    mob = h_face2 * h_face
    dp = p[1:] - p[:-1]
    flux = grid.face_coef * mob * dp

    div_term = np.zeros(n, dtype=np.float64)
    div_term[:-1] += flux / grid.a[:-1]
    div_term[1:] -= flux / grid.a[1:]

    F = np.empty(3 * n, dtype=np.float64)
    F[0::3] = kappa - Lh
    F[1::3] = p - Lkappa + params.T * kappa - padh
    F[2::3] = c0 * h + hist_scaled + dt * (-div_term + J_abs - params.Q * psi)

    if not need_jacobian:
        return F, None

    gp = dt * grid.face_coef * mob
    gh = dt * grid.face_coef * (1.5 * h_face2) * dp
    a_left = grid.a[:-1]
    a_right = grid.a[1:]
    c_left = grid.face_coef / a_left
    c_right = grid.face_coef / a_right

    L_diag = np.zeros(n, dtype=np.float64)
    L_diag[:-1] -= c_left
    L_diag[1:] -= c_right

    dpadh = dp_adh_dh(h, params)

    idx = np.arange(n, dtype=np.int32)
    k = np.arange(n - 1, dtype=np.int32)

    r1 = 3 * idx
    r2 = 3 * idx + 1
    r3 = 3 * idx + 2

    ch = 3 * idx
    ck = 3 * idx + 1
    cp = 3 * idx + 2

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    def add_block(r_arr: np.ndarray, c_arr: np.ndarray, v_arr: np.ndarray) -> None:
        rows_list.append(r_arr)
        cols_list.append(c_arr)
        vals_list.append(v_arr)

    # F1 = kappa - L h
    add_block(r1, ck, np.ones(n, dtype=np.float64))
    add_block(r1, ch, -L_diag)
    add_block(3 * k, 3 * (k + 1), -c_left)
    add_block(3 * (k + 1), 3 * k, -c_right)

    # F2 = p - L kappa + T * kappa - p_adh(h)
    add_block(r2, cp, np.ones(n, dtype=np.float64))
    add_block(r2, ck, -L_diag + params.T)
    add_block(3 * k + 1, 3 * (k + 1) + 1, -c_left)
    add_block(3 * (k + 1) + 1, 3 * k + 1, -c_right)
    add_block(r2, ch, -dpadh)

    # F3 = c0 * h + hist_scaled + dt * (-D_r(h^3 grad_r p) + J_abs(h, p) - Q * psi)
    dF3_dh_diag = c0 + dt * dJ_dh
    dF3_dh_diag[:-1] -= gh / a_left
    dF3_dh_diag[1:] += gh / a_right

    dF3_dp_diag = dt * dJ_dp
    dF3_dp_diag[:-1] += gp / a_left
    dF3_dp_diag[1:] += gp / a_right

    add_block(r3, ch, dF3_dh_diag)
    add_block(r3, cp, dF3_dp_diag)
    add_block(3 * k + 2, 3 * (k + 1), -gh / a_left)
    add_block(3 * (k + 1) + 2, 3 * k, gh / a_right)
    add_block(3 * k + 2, 3 * (k + 1) + 2, -gp / a_left)
    add_block(3 * (k + 1) + 2, 3 * k + 2, -gp / a_right)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    J = sparse.coo_matrix((vals, (rows, cols)), shape=(3 * n, 3 * n)).tocsc()
    return F, J


def compute_osmotic_residual_and_jacobian(
    U: np.ndarray,
    grid: RadialGrid,
    params: BlisterParams,
    phi: np.ndarray,
    chi: np.ndarray,
    psi: np.ndarray,
    c0: float,
    hist_h: np.ndarray,
    hist_s: np.ndarray,
    dt: float,
    need_jacobian: bool = True,
) -> tuple[np.ndarray, sparse.csc_matrix | None]:
    """Assemble coupled 4-variable osmotic residual F(U) and exact analytical sparse Jacobian.

    Unknown ordering: U = [h_0, kappa_0, p_0, s_0, h_1, kappa_1, p_1, s_1, ...], bandwidth <= 7.
    Solute equation (strictly conservative, zero flux at r=0 and R_max):
        ds/dt = (1/r) d/dr [ r h^3 c dp/dr + (1/Pe) r h d(s/h)/dr ],  c = s / h.
    """
    n = grid.N
    h = U[0::4]
    kappa = U[1::4]
    p = U[2::4]
    s = U[3::4]
    conc = s / h

    Lh = grid.L @ h
    Lkappa = grid.L @ kappa
    padh = p_adh(h, params)
    J_abs, dJ_dh, dJ_dp, dJ_ds = absorption_flux_and_derivs(h, p, phi, chi, params, s=s)
    assert dJ_ds is not None

    # Interior face quantities
    h_face = 0.5 * (h[:-1] + h[1:])
    h_face2 = h_face * h_face
    mob = h_face2 * h_face
    dp = p[1:] - p[:-1]
    fc = grid.face_coef

    # Fluid flux
    flux_h = fc * mob * dp
    div_h = np.zeros(n, dtype=np.float64)
    div_h[:-1] += flux_h / grid.a[:-1]
    div_h[1:] -= flux_h / grid.a[1:]

    # Solute flux: F_sol = fc * [ mob * c_face * dp + (1/Pe) * h_face * dc ]
    inv_pe = 1.0 / params.Pe
    c_face = 0.5 * (conc[:-1] + conc[1:])
    dc = conc[1:] - conc[:-1]
    flux_s = fc * (mob * c_face * dp + inv_pe * h_face * dc)
    div_s = np.zeros(n, dtype=np.float64)
    div_s[:-1] += flux_s / grid.a[:-1]
    div_s[1:] -= flux_s / grid.a[1:]

    F = np.empty(4 * n, dtype=np.float64)
    F[0::4] = kappa - Lh
    F[1::4] = p - Lkappa + params.T * kappa - padh
    F[2::4] = c0 * h + hist_h + dt * (-div_h + J_abs - params.Q * psi)
    F[3::4] = c0 * s + hist_s + dt * (-div_s)

    if not need_jacobian:
        return F, None

    a_left = grid.a[:-1]
    a_right = grid.a[1:]
    c_left = fc / a_left
    c_right = fc / a_right

    L_diag = np.zeros(n, dtype=np.float64)
    L_diag[:-1] -= c_left
    L_diag[1:] -= c_right

    dpadh = dp_adh_dh(h, params)

    # Fluid flux derivatives
    gp = dt * fc * mob
    gh = dt * fc * (1.5 * h_face2) * dp

    # Solute flux derivatives (multiplied by dt)
    dFs_dp_r = dt * fc * mob * c_face  # d(dt*F_sol)/d(p_{k+1}), negative for p_k
    dFs_dc_l = dt * fc * (0.5 * mob * dp - inv_pe * h_face)
    dFs_dc_r = dt * fc * (0.5 * mob * dp + inv_pe * h_face)
    dFs_dhf = dt * fc * (3.0 * h_face2 * c_face * dp + inv_pe * dc)

    h_l = h[:-1]
    h_r = h[1:]
    c_l = conc[:-1]
    c_r = conc[1:]

    dFs_ds_l = dFs_dc_l / h_l
    dFs_ds_r = dFs_dc_r / h_r
    dFs_dh_l = 0.5 * dFs_dhf - dFs_dc_l * (c_l / h_l)
    dFs_dh_r = 0.5 * dFs_dhf - dFs_dc_r * (c_r / h_r)

    idx = np.arange(n, dtype=np.int32)
    k = np.arange(n - 1, dtype=np.int32)

    r1 = 4 * idx
    r2 = 4 * idx + 1
    r3 = 4 * idx + 2
    r4 = 4 * idx + 3

    ch = 4 * idx
    ck = 4 * idx + 1
    cp = 4 * idx + 2
    cs = 4 * idx + 3

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    def add_block(r_arr: np.ndarray, c_arr: np.ndarray, v_arr: np.ndarray) -> None:
        rows_list.append(r_arr)
        cols_list.append(c_arr)
        vals_list.append(v_arr)

    # F1 = kappa - L h
    add_block(r1, ck, np.ones(n, dtype=np.float64))
    add_block(r1, ch, -L_diag)
    add_block(4 * k, 4 * (k + 1), -c_left)
    add_block(4 * (k + 1), 4 * k, -c_right)

    # F2 = p - L kappa + T * kappa - p_adh(h)
    add_block(r2, cp, np.ones(n, dtype=np.float64))
    add_block(r2, ck, -L_diag + params.T)
    add_block(4 * k + 1, 4 * (k + 1) + 1, -c_left)
    add_block(4 * (k + 1) + 1, 4 * k + 1, -c_right)
    add_block(r2, ch, -dpadh)

    # F3 = c0*h + hist_h + dt*(-div_h + J_abs(h, p, s) - Q*psi)
    dF3_dh_diag = c0 + dt * dJ_dh
    dF3_dh_diag[:-1] -= gh / a_left
    dF3_dh_diag[1:] += gh / a_right

    dF3_dp_diag = dt * dJ_dp
    dF3_dp_diag[:-1] += gp / a_left
    dF3_dp_diag[1:] += gp / a_right

    add_block(r3, ch, dF3_dh_diag)
    add_block(r3, cp, dF3_dp_diag)
    add_block(r3, cs, dt * dJ_ds)
    add_block(4 * k + 2, 4 * (k + 1), -gh / a_left)
    add_block(4 * (k + 1) + 2, 4 * k, gh / a_right)
    add_block(4 * k + 2, 4 * (k + 1) + 2, -gp / a_left)
    add_block(4 * (k + 1) + 2, 4 * k + 2, -gp / a_right)

    # F4 = c0*s + hist_s - dt*div_s
    # Note: flux_s enters F4_k with -1/a_left and F4_{k+1} with +1/a_right
    dF4_ds_diag = np.full(n, c0, dtype=np.float64)
    dF4_ds_diag[:-1] -= dFs_ds_l / a_left
    dF4_ds_diag[1:] += dFs_ds_r / a_right

    dF4_dh_diag = np.zeros(n, dtype=np.float64)
    dF4_dh_diag[:-1] -= dFs_dh_l / a_left
    dF4_dh_diag[1:] += dFs_dh_r / a_right

    dF4_dp_diag = np.zeros(n, dtype=np.float64)
    dF4_dp_diag[:-1] += dFs_dp_r / a_left
    dF4_dp_diag[1:] += dFs_dp_r / a_right

    add_block(r4, cs, dF4_ds_diag)
    add_block(r4, ch, dF4_dh_diag)
    add_block(r4, cp, dF4_dp_diag)
    # Off-diagonal couplings for F4
    add_block(4 * k + 3, 4 * (k + 1) + 3, -dFs_ds_r / a_left)
    add_block(4 * (k + 1) + 3, 4 * k + 3, dFs_ds_l / a_right)
    add_block(4 * k + 3, 4 * (k + 1), -dFs_dh_r / a_left)
    add_block(4 * (k + 1) + 3, 4 * k, dFs_dh_l / a_right)
    add_block(4 * k + 3, 4 * (k + 1) + 2, -dFs_dp_r / a_left)
    add_block(4 * (k + 1) + 3, 4 * k + 2, -dFs_dp_r / a_right)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    J = sparse.coo_matrix((vals, (rows, cols)), shape=(4 * n, 4 * n)).tocsc()
    return F, J

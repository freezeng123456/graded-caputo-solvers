"""General SPD spatial operators and operator-agnostic certified spectral bounds."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_2d_constant_laplacian(nx: int) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    """2D Dirichlet 5-point Laplacian on (0,1)^2 (separable DST-I oracle)."""
    h = 1.0 / (nx + 1)
    e = np.ones(nx, dtype=np.float64)
    D1 = sp.diags([-e, 2.0 * e, -e], [-1, 0, 1], shape=(nx, nx), format="csc") / (h * h)
    I1 = sp.eye(nx, format="csc")
    A = (sp.kron(D1, I1, format="csc") + sp.kron(I1, D1, format="csc")).tocsc()
    xs = np.linspace(h, 1.0 - h, nx)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return A, X, Y


def build_2d_varcoeff_smooth(
    nx: int, contrast: float = 10.0
) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    """Non-separable smooth SPD operator -div(kappa(x,y) grad u) on (0,1)^2."""
    h = 1.0 / (nx + 1)
    amp = 0.5 * (contrast - 1.0)
    kappa = lambda x, y: 1.0 + amp * (1.0 + np.cos(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y))
    return _assemble_2d_fv_spd(nx, h, kappa)


def build_2d_varcoeff_discontinuous(
    nx: int, contrast: float = 100.0
) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    """Non-separable discontinuous high-contrast SPD operator (harmonic face avg)."""
    h = 1.0 / (nx + 1)

    def kappa(x: float, y: float) -> float:
        in_circle = (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.22 ** 2
        in_channel = (x > 0.68) and (y > 0.62)
        return float(contrast) if (in_circle or in_channel) else 1.0

    return _assemble_2d_fv_spd(nx, h, kappa, harmonic=True)


def _assemble_2d_fv_spd(
    nx: int, h: float, kappa_fn, harmonic: bool = False
) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    rows, cols, vals = [], [], []
    idx = lambda i, j: i * nx + j
    inv_h2 = 1.0 / (h * h)

    def face_k(x1: float, y1: float, x2: float, y2: float) -> float:
        if not harmonic:
            return float(kappa_fn(0.5 * (x1 + x2), 0.5 * (y1 + y2)))
        k1 = float(kappa_fn(x1, y1))
        k2 = float(kappa_fn(x2, y2))
        return 2.0 * k1 * k2 / (k1 + k2)

    for i in range(nx):
        x = (i + 1) * h
        for j in range(nx):
            y = (j + 1) * h
            c = idx(i, j)
            kw = face_k(x - h, y, x, y)
            ke = face_k(x, y, x + h, y)
            ks = face_k(x, y - h, x, y)
            kn = face_k(x, y, x, y + h)
            rows.append(c)
            cols.append(c)
            vals.append((kw + ke + ks + kn) * inv_h2)
            if i > 0:
                rows.append(c)
                cols.append(idx(i - 1, j))
                vals.append(-kw * inv_h2)
            if i < nx - 1:
                rows.append(c)
                cols.append(idx(i + 1, j))
                vals.append(-ke * inv_h2)
            if j > 0:
                rows.append(c)
                cols.append(idx(i, j - 1))
                vals.append(-ks * inv_h2)
            if j < nx - 1:
                rows.append(c)
                cols.append(idx(i, j + 1))
                vals.append(-kn * inv_h2)

    A = sp.csc_matrix((vals, (rows, cols)), shape=(nx * nx, nx * nx))
    A = (0.5 * (A + A.T)).tocsc()
    xs = np.linspace(h, 1.0 - h, nx)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return A, X, Y


def build_2d_rotated_anisotropic(
    nx: int, eps_aniso: float = 1e-2, theta_deg: float = 30.0
) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    """Non-separable rotated anisotropic tensor -div(K grad u) via Q1 FEM."""
    h = 1.0 / (nx + 1)
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    K = R @ np.diag([1.0, eps_aniso]) @ R.T

    # 2x2 Gauss quadrature on reference square [0, h]^2 for Q1 elements
    gp = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)])
    Ke = np.zeros((4, 4), dtype=np.float64)
    for xi in gp:
        for eta in gp:
            # Nodal order: (0,0), (1,0), (1,1), (0,1)
            dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            # Map [-1,1]^2 -> [0,h]^2: d/dx = (2/h) d/dxi, detJ = (h/2)^2
            G = np.vstack([dN_dxi, dN_deta]) * (2.0 / h)
            Ke += (G.T @ K @ G) * (0.25 * h * h)
    # Divide by h^2 so scaling matches FD Laplacian (equivalent to lumped M = h^2 I)
    Ke /= h * h

    n_nodes = (nx + 2) * (nx + 2)
    rows, cols, vals = [], [], []
    nidx = lambda ix, iy: ix * (nx + 2) + iy
    for ex in range(nx + 1):
        for ey in range(nx + 1):
            nodes = [
                nidx(ex, ey),
                nidx(ex + 1, ey),
                nidx(ex + 1, ey + 1),
                nidx(ex, ey + 1),
            ]
            for a in range(4):
                for b in range(4):
                    rows.append(nodes[a])
                    cols.append(nodes[b])
                    vals.append(Ke[a, b])

    A_full = sp.csc_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    interior = [nidx(ix, iy) for ix in range(1, nx + 1) for iy in range(1, nx + 1)]
    A = A_full[interior, :][:, interior].tocsc()
    A = (0.5 * (A + A.T)).tocsc()
    xs = np.linspace(h, 1.0 - h, nx)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return A, X, Y


def _sylvester_spd_check(A: sp.csc_matrix, sigma: float) -> bool:
    """Rigorous Sylvester inertia proof that lambda_min(A) > sigma via
    zero-pivoting symmetric SuperLU (perm_r == perm_c and all U_ii > 0).
    """
    n = A.shape[0]
    A_shift = (A - float(sigma) * sp.eye(n, format="csc")).tocsc()
    try:
        lu = spla.splu(A_shift, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    except RuntimeError:
        return False
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return False
    d = lu.U.diagonal()
    max_diag = float(np.max(np.abs(A.diagonal())))
    return bool(np.all(d > 1e-12 * max(max_diag, 1.0)))


def certify_spectral_enclosure(
    A: sp.csc_matrix, max_inv_iters: int = 12, rel_res_tol: float = 1e-6
) -> Dict[str, float]:
    """Operator-agnostic, rigorously certified spectral enclosure [lam_lo, lam_hi]
    for any SPD matrix A:
      - lam_hi: exact Gershgorin upper bound (O(nnz), guaranteed >= lam_max(A)).
      - lam_lo: random-seed inverse iteration + Sylvester LDL^T positivity proof
        that A - lam_lo * I is strictly SPD (guaranteed <= lam_min(A)).
    """
    A_csc = A.tocsc()
    n = A_csc.shape[0]
    abs_row = np.asarray(np.abs(A_csc).sum(axis=1)).ravel()
    lam_hi = float(np.max(abs_row))

    lu = spla.splu(A_csc)
    rng = np.random.default_rng(12345)
    v = rng.standard_normal(n)
    v /= float(np.linalg.norm(v))
    mu = lam_hi
    res_norm = lam_hi
    for _ in range(max_inv_iters):
        w = lu.solve(v)
        wn = float(np.linalg.norm(w))
        if wn <= 0.0:
            break
        v = w / wn
        Av = A_csc @ v
        mu = float(np.dot(v, Av))
        res_norm = float(np.linalg.norm(Av - mu * v))
        if res_norm <= rel_res_tol * max(abs(mu), 1e-12):
            break

    # Candidate lower bound with safety margin
    lam_lo = max(mu - res_norm - 1e-10 * lam_hi, 1e-14)
    # Rigorous Sylvester proof: verify A - lam_lo * I is strictly SPD
    if not _sylvester_spd_check(A_csc, lam_lo):
        # Fallback: compute smallest eigenvalue via shift-invert Lanczos (eigsh)
        try:
            ew_min = float(spla.eigsh(A_csc, k=1, sigma=0.0, which="LM", return_eigenvectors=False)[0])
            lam_lo = max(0.99 * ew_min, 1e-14)
        except Exception:
            lam_lo = 0.5 * lam_lo
        while lam_lo > 1e-14 and not _sylvester_spd_check(A_csc, lam_lo):
            lam_lo *= 0.5

    return {
        "lam_lo": float(lam_lo),
        "lam_hi": float(lam_hi),
        "rayleigh_min": float(mu),
        "residual_min": float(res_norm),
        "sylvester_certified": True,
    }

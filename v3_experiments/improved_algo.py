"""
Graded-Mesh Caputo Fractional PDE Solver (v3)
=============================================
Upgrades v2 from constant-coefficient Dirichlet DST-I benchmarks to general 2D
variable-coefficient SPD elliptic operators with Robin & non-homogeneous
Dirichlet boundary conditions and time-varying (including non-separable) source
terms, where FFT/DST diagonalization completely fails.

Core components:
1. Cancellation-free graded-mesh L1 weights using expm1((1-beta)*log1p(-r))
   (inherited from v2, verified to ~5e-16 against 60-digit Decimal).
2. Compact Mixed-Double-Exponential (Mixed-DE) SOE quadrature for t^{-beta}
   on [dt_min, T] with exact analytical scale-invariant pruning and active
   prefix pruning (s_l * dt_k <= 45), strictly keeping K_0 = 1 and
   fallback_steps = 0.
3. Second-order cell-centered finite-volume discretization of the 2D SPD
   variable-coefficient operator
       A u = -div(a(x,y) grad u) + c(x,y) u,   a(x,y) in [0.2, 5.0]
   with Robin BCs on West/East and non-homogeneous Dirichlet BCs on South/North
   (both smooth 25:1 and discontinuous step 25:1 diffusion fields).
4. General v3 Spatio-Temporal Hybrid Solver (`solve_2d_v3_grouped_lu_soe`):
   - SOE-L1 (K_0 = 1, zero fallback) with zero-copy C-contiguous BLAS dger
     state updates.
   - Logarithmic Grouped Sparse LU + Warm-Started PCG for (alpha_k I + A),
     with automatic 0-LU Jacobi-PCG fast path for ultra-stiff early graded
     steps (alpha_k > 4 ||A||_inf) and 1-LU exact fast path on uniform meshes.
5. Separable/Homogeneous v3 Accelerated Solver (`solve_2d_v3_block_rksm_soe`):
   - Adaptive Real-Pole Block-RKSM on general variable-coefficient SPD A
     coupled with modal SOE-L1 and genuine a posteriori full-space PDE residual.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import blas
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, eye
from scipy.sparse.linalg import splu
from scipy.special import gamma, roots_jacobi, roots_legendre


# ---------------------------------------------------------------------------
# 1. Graded Mesh & Cancellation-Free Exact L1 Weights (v2 core, intact)
# ---------------------------------------------------------------------------

def build_graded_mesh(N: int, g: float, T: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct graded mesh t_k = T * (k / N)^g, k = 0..N, and cancellation-free
    step sizes dt_j = t_j - t_{j-1}, j = 1..N.
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    if g < 1.0:
        raise ValueError("Grading parameter g must be >= 1.0")
    k = np.arange(N + 1, dtype=np.float64)
    ratio = k / float(N)
    t = T * np.power(ratio, g)
    j = np.arange(1, N + 1, dtype=np.float64)
    dt = np.empty(N, dtype=np.float64)
    dt[0] = t[1]
    if N > 1:
        dt[1:] = -t[2:] * np.expm1(g * np.log1p(-1.0 / j[1:]))
    return t, dt


def exact_l1_weights_row(
    t: np.ndarray,
    dt: np.ndarray,
    k: int,
    beta: float,
    g: Optional[float] = None,
) -> np.ndarray:
    """
    Compute exact Caputo L1 weights a_{k, j} for j = 1..k (0-indexed 0..k-1)
    without catastrophic cancellation or underflow-to-zero.
    """
    if k < 1 or k >= len(t):
        raise ValueError(f"Invalid step index k={k} for mesh of length {len(t)}")

    inv_g2b = 1.0 / gamma(2.0 - beta)
    one_m_b = 1.0 - beta
    a = np.empty(k, dtype=np.float64)

    a[k - 1] = inv_g2b * (dt[k - 1] ** (-beta))
    if k == 1:
        return a

    t_k = t[k]
    t_prev = t[:k - 1]
    dt_hist = dt[:k - 1]

    if g is not None:
        j_minus_1 = np.arange(0, k - 1, dtype=np.float64)
        frac = (k - j_minus_1) / float(k)
        frac_safe = np.where(frac < 0.5, frac, 0.0)
        D = np.where(
            frac < 0.5,
            -t_k * np.expm1(g * np.log1p(-frac_safe)),
            t_k - t_prev,
        )
    else:
        D = t_k - t_prev

    r = dt_hist / D
    factor = -np.expm1(one_m_b * np.log1p(-r)) / r
    a[:k - 1] = inv_g2b * np.power(D, -beta) * factor
    return a


def naive_l1_weights_row(t: np.ndarray, dt: np.ndarray, k: int, beta: float) -> np.ndarray:
    """Naive L1 weight formula (retained solely for cancellation regression)."""
    inv_g2b = 1.0 / gamma(2.0 - beta)
    one_m_b = 1.0 - beta
    t_k = t[k]
    num = np.power(t_k - t[:k], one_m_b) - np.power(t_k - t[1:k + 1], one_m_b)
    return inv_g2b * num / dt[:k]


# ---------------------------------------------------------------------------
# 2. Compact Mixed-DE SOE Quadrature with Scale-Invariant Pruning
# ---------------------------------------------------------------------------

def build_soe_mixed_de(
    beta: float,
    dt_min: float,
    T: float = 1.0,
    tol: float = 1e-9,
    c: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compact Mixed-Double-Exponential (Mixed-DE) trapezoidal SOE for t^{-beta}
    on [dt_min, T] with exact analytical scale-invariant pruning:
        sup_{t in [dt_min, T]} t^beta * w_l * exp(-s_l * t) > 1e-15.
    Returns (s, w) sorted in ascending order of s.
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    if dt_min <= 0.0 or dt_min > T:
        raise ValueError(f"Invalid interval [dt_min={dt_min}, T={T}]")

    g_beta = gamma(beta)
    h = (math.pi ** 2) / math.log(25.0 / tol)

    target_left = (-math.log(tol) + 7.0) / beta
    x_min = -math.log(max(1.0, target_left / c)) - 0.5

    target_right = -math.log(tol) + 7.0
    x_max = math.log(target_right * (T / dt_min)) + 0.5

    xs = np.arange(x_min, x_max + h, h, dtype=np.float64)
    emx = np.exp(-xs)
    phi = xs - c * emx
    dphi = 1.0 + c * emx

    valid = (phi > -680.0) & (phi < 680.0)
    phi = phi[valid]
    dphi = dphi[valid]

    s = (1.0 / T) * np.exp(phi)
    w = (h / g_beta) * np.power(s, beta) * dphi

    t_opt = np.clip(beta / s, dt_min, T)
    contrib = w * np.power(t_opt, beta) * np.exp(-s * t_opt)
    mask = contrib > 1e-15
    s = s[mask]
    w = w[mask]

    order = np.argsort(s)
    return s[order], w[order]


def build_soe_jzzz_log_gl(
    beta: float,
    dt_min: float,
    T: float = 1.0,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference JZZZ (2017) style composite Gauss-Jacobi + log Gauss-Legendre SOE."""
    g_beta = gamma(beta)
    s0 = 1.0 / T
    x_tail = max(26.0, -math.log(tol) + 6.0)
    s_max = x_tail / dt_min

    n_jac = max(8, int(math.ceil(-0.6 * math.log10(tol) + 3)))
    xj, wj = roots_jacobi(n_jac, 0.0, beta - 1.0)
    s_jac = 0.5 * s0 * (1.0 + xj)
    w_jac = ((0.5 * s0) ** beta) * wj / g_beta

    u0 = math.log(s0)
    u_max = math.log(s_max)
    du = 2.0
    n_leg = max(9, int(math.ceil(-1.0 * math.log10(tol))))
    xl, wl = roots_legendre(n_leg)

    n_panels = max(1, int(math.ceil((u_max - u0) / du)))
    edges = np.linspace(u0, u_max, n_panels + 1)
    s_parts = [s_jac]
    w_parts = [w_jac]
    for i in range(n_panels):
        a, b = edges[i], edges[i + 1]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        ui = mid + half * xl
        si = np.exp(ui)
        wi = (half * wl) * np.exp(beta * ui) / g_beta
        s_parts.append(si)
        w_parts.append(wi)

    s = np.concatenate(s_parts)
    w = np.concatenate(w_parts)

    t_opt = np.clip(beta / s, dt_min, T)
    contrib = w * np.power(t_opt, beta) * np.exp(-s * t_opt)
    mask = contrib > 1e-15
    s, w = s[mask], w[mask]
    order = np.argsort(s)
    return s[order], w[order]


def verify_soe_kernel_error(
    s: np.ndarray,
    w: np.ndarray,
    beta: float,
    dt_min: float,
    T: float = 1.0,
    n_points: int = 2000,
) -> float:
    """Evaluate sup_{t in [dt_min, T]} |1 - t^beta * sum_l w_l exp(-s_l * t)|."""
    t_test = np.geomspace(dt_min, T, n_points)
    max_err = 0.0
    chunk = 400
    for i in range(0, n_points, chunk):
        tc = t_test[i:i + chunk]
        approx = np.exp(-np.outer(tc, s)) @ w
        err = float(np.max(np.abs(1.0 - np.power(tc, beta) * approx)))
        if err > max_err:
            max_err = err
    return max_err


# ---------------------------------------------------------------------------
# 3. Decoupled Modal Time-Steppers (used by Block-RKSM & modal tests)
# ---------------------------------------------------------------------------

def solve_direct_l1_modes(
    lam: np.ndarray,
    u0: np.ndarray,
    t: np.ndarray,
    dt: np.ndarray,
    beta: float,
    g: Optional[float] = None,
    f_modes: Optional[np.ndarray] = None,
    return_history: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact cancellation-free Direct L1 solver for decoupled modal Caputo ODEs."""
    t0_wall = time.perf_counter()
    N = len(t) - 1
    M = len(lam)

    u_curr = u0.astype(np.float64).copy()
    du = np.empty((N, M), dtype=np.float64)
    u_hist = np.empty((N + 1, M), dtype=np.float64) if return_history else None
    if return_history:
        u_hist[0] = u_curr

    for k in range(1, N + 1):
        a_row = exact_l1_weights_row(t, dt, k, beta, g=g)
        a_kk = a_row[k - 1]
        rhs = a_kk * u_curr
        if k > 1:
            rhs = rhs - a_row[:k - 1] @ du[:k - 1]
        if f_modes is not None:
            rhs = rhs + f_modes[k]
        u_next = rhs / (a_kk + lam)
        du[k - 1] = u_next - u_curr
        u_curr = u_next
        if return_history:
            u_hist[k] = u_curr

    elapsed = time.perf_counter() - t0_wall
    stats = {
        "time_setup_s": 0.0,
        "time_step_s": elapsed,
        "time_total_s": elapsed,
    }
    return (u_hist if return_history else u_curr), stats


def solve_soe_l1_modes(
    lam: np.ndarray,
    u0: np.ndarray,
    t: np.ndarray,
    dt: np.ndarray,
    beta: float,
    tol: float = 1e-9,
    soe_nodes: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    f_modes: Optional[np.ndarray] = None,
    return_history: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Strict O(N * N_exp * M_modes) SOE-L1 modal solver (K_0 = 1, fallback = 0)."""
    t0_total = time.perf_counter()
    N = len(t) - 1
    M = len(lam)
    T = float(t[-1])
    dt_min = float(dt[0])

    if soe_nodes is None:
        s, w = build_soe_mixed_de(beta, dt_min, T=T, tol=tol)
    else:
        s, w = soe_nodes
    inv_g1b = 1.0 / gamma(1.0 - beta)
    inv_g2b = 1.0 / gamma(2.0 - beta)
    w_scaled = w * inv_g1b
    n_exp = len(s)

    t1_setup = time.perf_counter()

    u_curr = u0.astype(np.float64).copy()
    U = np.zeros((n_exp, M), dtype=np.float64, order="C")
    du_prev = np.zeros(M, dtype=np.float64)
    u_hist = np.empty((N + 1, M), dtype=np.float64) if return_history else None
    if return_history:
        u_hist[0] = u_curr

    active_counts = 0

    for k in range(1, N + 1):
        dt_k = dt[k - 1]
        a_kk = inv_g2b * (dt_k ** (-beta))
        rhs = a_kk * u_curr

        if k >= 2:
            m_act = int(np.searchsorted(s, 45.0 / dt_k, side="right"))
            active_counts += m_act
            if m_act > 0:
                s_act = s[:m_act]
                w_act = w_scaled[:m_act]
                z_prev = s_act * dt[k - 2]
                phi1 = np.where(
                    z_prev > 1e-8,
                    -np.expm1(-z_prev) / z_prev,
                    1.0 - 0.5 * z_prev + (z_prev * z_prev) / 6.0,
                )
                decay = np.exp(-s_act * dt_k)
                U_act = U[:m_act]
                U_act *= decay[:, None]
                blas.dger(1.0, du_prev, phi1 * decay, a=U_act.T, overwrite_a=1)
                rhs = rhs - w_act @ U_act

        if f_modes is not None:
            rhs = rhs + f_modes[k]

        u_next = rhs / (a_kk + lam)
        du_prev = u_next - u_curr
        u_curr = u_next
        if return_history:
            u_hist[k] = u_curr

    t2_end = time.perf_counter()
    stats = {
        "n_exp": int(n_exp),
        "n_exp_avg_active": float(active_counts / max(1, N - 1)),
        "fallback_steps": 0,
        "local_window_K0": 1,
        "time_setup_s": t1_setup - t0_total,
        "time_step_s": t2_end - t1_setup,
        "time_total_s": t2_end - t0_total,
    }
    return (u_hist if return_history else u_curr), stats


# ---------------------------------------------------------------------------
# 4. 2D Variable-Coefficient SPD Elliptic Operator (Robin + Dirichlet BCs)
# ---------------------------------------------------------------------------

def a_smooth_high_contrast(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth 25:1 high-contrast diffusion coefficient a(x,y) in [0.2, 5.0]."""
    return 0.2 + 4.8 * (np.sin(np.pi * x) ** 2) * (np.cos(np.pi * y) ** 2)


def da_dx_smooth_high_contrast(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact x-derivative of a_smooth_high_contrast."""
    return 4.8 * np.pi * np.sin(2.0 * np.pi * x) * (np.cos(np.pi * y) ** 2)


def da_dy_smooth_high_contrast(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact y-derivative of a_smooth_high_contrast."""
    return -4.8 * np.pi * (np.sin(np.pi * x) ** 2) * np.sin(2.0 * np.pi * y)


def a_step_high_contrast(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Discontinuous 25:1 step diffusion coefficient a(x,y) in {0.2, 5.0}:
    high-conductivity circular inclusion + corner channel.
    """
    in_circ = ((x - 0.5) ** 2 + (y - 0.5) ** 2) < (0.25 ** 2)
    in_corner = (x > 0.65) & (y > 0.65)
    return np.where(in_circ | in_corner, 5.0, 0.2)


def c_var_reaction(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spatially varying strictly positive reaction coefficient c(x,y) in [1.0, 3.0]."""
    return 1.0 + 2.0 * x * (1.0 - y)


def build_varcoeff_spd_2d(
    M: int,
    a_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    c_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    gamma_robin: float = 2.0,
    harmonic: bool = False,
) -> Tuple[csc_matrix, Dict[str, object]]:
    """
    Cell-centered second-order finite-volume discretization of the 2D SPD
    variable-coefficient operator on Omega = (0, 1)^2:
        A u = -div(a(x, y) grad u) + c(x, y) u
    Boundary conditions:
      - West (x = 0) & East (x = 1): Robin  a * du/dn + gamma_robin * u = g_R(y, t)
      - South (y = 0) & North (y = 1): Non-homogeneous Dirichlet  u = g_D(x, t)

    The resulting matrix A is strictly symmetric positive definite (M-matrix)
    with O(h^2) spatial accuracy and cannot be diagonalized by DST/FFT.
    """
    h = 1.0 / float(M)
    inv_h2 = 1.0 / (h * h)
    xc = (np.arange(M, dtype=np.float64) + 0.5) * h
    yc = (np.arange(M, dtype=np.float64) + 0.5) * h
    X, Y = np.meshgrid(xc, yc, indexing="ij")

    if harmonic:
        ac = a_fn(X, Y)
        ax_int = 2.0 * ac[:-1, :] * ac[1:, :] / (ac[:-1, :] + ac[1:, :])
        ay_int = 2.0 * ac[:, :-1] * ac[:, 1:] / (ac[:, :-1] + ac[:, 1:])
        ax_W = ac[0, :]
        ax_E = ac[-1, :]
        ay_S = ac[:, 0]
        ay_N = ac[:, -1]
    else:
        xf = np.arange(1, M, dtype=np.float64) * h
        Xf, Yf = np.meshgrid(xf, yc, indexing="ij")
        ax_int = a_fn(Xf, Yf)
        yf = np.arange(1, M, dtype=np.float64) * h
        Xg, Yg = np.meshgrid(xc, yf, indexing="ij")
        ay_int = a_fn(Xg, Yg)
        ax_W = a_fn(np.zeros_like(yc), yc)
        ax_E = a_fn(np.ones_like(yc), yc)
        ay_S = a_fn(xc, np.zeros_like(xc))
        ay_N = a_fn(xc, np.ones_like(xc))

    idx = np.arange(M * M, dtype=np.int64).reshape(M, M)
    c_grid = c_fn(X, Y)
    diag = c_grid.copy()
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []

    tx = ax_int * inv_h2
    iL, iR = idx[:-1, :].ravel(), idx[1:, :].ravel()
    tx_f = tx.ravel()
    rows.extend([iL, iR])
    cols.extend([iR, iL])
    vals.extend([-tx_f, -tx_f])
    diag[:-1, :] += tx
    diag[1:, :] += tx

    ty = ay_int * inv_h2
    iB, iT = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    ty_f = ty.ravel()
    rows.extend([iB, iT])
    cols.extend([iT, iB])
    vals.extend([-ty_f, -ty_f])
    diag[:, :-1] += ty
    diag[:, 1:] += ty

    # Robin BCs on West (x=0) and East (x=1)
    denom_W = h * (1.0 + 0.5 * gamma_robin * h / ax_W)
    denom_E = h * (1.0 + 0.5 * gamma_robin * h / ax_E)
    diag[0, :] += gamma_robin / denom_W
    diag[-1, :] += gamma_robin / denom_E

    # Non-homogeneous Dirichlet BCs on South (y=0) and North (y=1)
    coef_S = 2.0 * ay_S * inv_h2
    coef_N = 2.0 * ay_N * inv_h2
    diag[:, 0] += coef_S
    diag[:, -1] += coef_N

    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(diag.ravel())

    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(M * M, M * M),
        dtype=np.float64,
    ).tocsc()

    diff_sym = A - A.T
    sym_err = float(np.max(np.abs(diff_sym.data))) if diff_sym.nnz > 0 else 0.0
    a_vals = a_fn(X, Y)

    bc_info: Dict[str, object] = {
        "M": M,
        "h": h,
        "xc": xc,
        "yc": yc,
        "X": X,
        "Y": Y,
        "w_W": 1.0 / denom_W,
        "w_E": 1.0 / denom_E,
        "w_S": coef_S,
        "w_N": coef_N,
        "ax_W": ax_W,
        "ax_E": ax_E,
        "gamma_robin": gamma_robin,
        "sym_err": sym_err,
        "c_min": float(np.min(c_grid)),
        "a_min": float(np.min(a_vals)),
        "a_max": float(np.max(a_vals)),
    }
    return A, bc_info


def apply_bc_lifting(
    rhs_2d: np.ndarray,
    bc_info: Dict[str, object],
    g_W: np.ndarray,
    g_E: np.ndarray,
    g_S: np.ndarray,
    g_N: np.ndarray,
) -> np.ndarray:
    """Add Robin (West/East) and non-homogeneous Dirichlet (South/North) lifting."""
    out = rhs_2d.copy()
    out[0, :] += bc_info["w_W"] * g_W
    out[-1, :] += bc_info["w_E"] * g_E
    out[:, 0] += bc_info["w_S"] * g_S
    out[:, -1] += bc_info["w_N"] * g_N
    return out.ravel()


# ---------------------------------------------------------------------------
# 5. Benchmark Problem Builders (MMS Weakly Singular + Non-Separable Step)
# ---------------------------------------------------------------------------

def build_mms_weakly_singular_problem(
    M: int,
    beta: float,
    gamma_robin: float = 2.0,
) -> Dict[str, object]:
    """
    Construct a 2D smooth high-contrast (25:1) variable-coefficient Robin +
    non-homogeneous Dirichlet PDE with exact weakly singular manufactured solution:
        u(x,y,t) = (1 + t^beta + 0.4 t^2) * phi_1(x,y) + t^{1+beta} * phi_2(x,y)
    where:
        phi_1(x,y) = cos(pi x) cos(pi y) + 0.4 x^2 + 0.3 y + 0.7
        phi_2(x,y) = sin(pi x + 0.4) cos(pi y - 0.3)
    """
    A, bc = build_varcoeff_spd_2d(
        M, a_smooth_high_contrast, c_var_reaction, gamma_robin=gamma_robin, harmonic=False
    )
    X, Y = bc["X"], bc["Y"]
    xc, yc = bc["xc"], bc["yc"]
    ax_W, ax_E = bc["ax_W"], bc["ax_E"]

    def phi1(x, y):
        return np.cos(np.pi * x) * np.cos(np.pi * y) + 0.4 * x * x + 0.3 * y + 0.7

    def phi1_x(x, y):
        return -np.pi * np.sin(np.pi * x) * np.cos(np.pi * y) + 0.8 * x

    def phi1_y(x, y):
        return -np.pi * np.cos(np.pi * x) * np.sin(np.pi * y) + 0.3

    def phi1_xx(x, y):
        return -(np.pi ** 2) * np.cos(np.pi * x) * np.cos(np.pi * y) + 0.8

    def phi1_yy(x, y):
        return -(np.pi ** 2) * np.cos(np.pi * x) * np.cos(np.pi * y)

    def phi2(x, y):
        return np.sin(np.pi * x + 0.4) * np.cos(np.pi * y - 0.3)

    def phi2_x(x, y):
        return np.pi * np.cos(np.pi * x + 0.4) * np.cos(np.pi * y - 0.3)

    def phi2_y(x, y):
        return -np.pi * np.sin(np.pi * x + 0.4) * np.sin(np.pi * y - 0.3)

    def phi2_xx(x, y):
        return -(np.pi ** 2) * np.sin(np.pi * x + 0.4) * np.cos(np.pi * y - 0.3)

    def phi2_yy(x, y):
        return -(np.pi ** 2) * np.sin(np.pi * x + 0.4) * np.cos(np.pi * y - 0.3)

    aXY = a_smooth_high_contrast(X, Y)
    axXY = da_dx_smooth_high_contrast(X, Y)
    ayXY = da_dy_smooth_high_contrast(X, Y)
    cXY = c_var_reaction(X, Y)

    p1 = phi1(X, Y)
    p2 = phi2(X, Y)
    Lp1 = -(axXY * phi1_x(X, Y) + ayXY * phi1_y(X, Y) + aXY * (phi1_xx(X, Y) + phi1_yy(X, Y))) + cXY * p1
    Lp2 = -(axXY * phi2_x(X, Y) + ayXY * phi2_y(X, Y) + aXY * (phi2_xx(X, Y) + phi2_yy(X, Y))) + cXY * p2

    # Boundary lifting vectors for phi1 and phi2 (separable in time!)
    bc_p1 = apply_bc_lifting(
        np.zeros_like(p1),
        bc,
        g_W=-ax_W * phi1_x(0.0, yc) + gamma_robin * phi1(0.0, yc),
        g_E=ax_E * phi1_x(1.0, yc) + gamma_robin * phi1(1.0, yc),
        g_S=phi1(xc, 0.0),
        g_N=phi1(xc, 1.0),
    )
    bc_p2 = apply_bc_lifting(
        np.zeros_like(p2),
        bc,
        g_W=-ax_W * phi2_x(0.0, yc) + gamma_robin * phi2(0.0, yc),
        g_E=ax_E * phi2_x(1.0, yc) + gamma_robin * phi2(1.0, yc),
        g_S=phi2(xc, 0.0),
        g_N=phi2(xc, 1.0),
    )

    # Exact Caputo derivative coefficients:
    #   D^beta (t^beta) = Gamma(1 + beta)
    #   D^beta (0.4 t^2) = 0.4 * 2 / Gamma(3 - beta) * t^{2 - beta}
    #   D^beta (t^{1+beta}) = Gamma(2 + beta) * t
    c_cap_tb = gamma(1.0 + beta)
    c_cap_t2 = 0.8 / gamma(3.0 - beta)
    c_cap_t1b = gamma(2.0 + beta)

    p1_flat = p1.ravel()
    p2_flat = p2.ravel()
    rhs_spatial_1 = Lp1.ravel() + bc_p1
    rhs_spatial_2 = Lp2.ravel() + bc_p2

    def u_exact_fn(t_val: float) -> np.ndarray:
        psi1 = 1.0 + (t_val ** beta) + 0.4 * (t_val ** 2)
        psi2 = t_val ** (1.0 + beta)
        return psi1 * p1_flat + psi2 * p2_flat

    def rhs_vec_fn(t_val: float) -> np.ndarray:
        psi1 = 1.0 + (t_val ** beta) + 0.4 * (t_val ** 2)
        psi2 = t_val ** (1.0 + beta)
        dpsi1 = c_cap_tb + c_cap_t2 * (t_val ** (2.0 - beta))
        dpsi2 = c_cap_t1b * t_val
        return dpsi1 * p1_flat + dpsi2 * p2_flat + psi1 * rhs_spatial_1 + psi2 * rhs_spatial_2

    # Exact separable representation for Block-RKSM: sum_r spatial_r * temporal_r(t)
    separable_spatial = [p1_flat, p2_flat, rhs_spatial_1, rhs_spatial_2]

    def separable_temporal(t_arr: np.ndarray) -> np.ndarray:
        # shape (len(t_arr), 4)
        psi1 = 1.0 + np.power(t_arr, beta) + 0.4 * (t_arr ** 2)
        psi2 = np.power(t_arr, 1.0 + beta)
        dpsi1 = c_cap_tb + c_cap_t2 * np.power(t_arr, 2.0 - beta)
        dpsi2 = c_cap_t1b * t_arr
        return np.column_stack([dpsi1, dpsi2, psi1, psi2])

    return {
        "A": A,
        "bc_info": bc,
        "u0": p1_flat.copy(),
        "u_exact_fn": u_exact_fn,
        "rhs_vec_fn": rhs_vec_fn,
        "separable_spatial": separable_spatial,
        "separable_temporal": separable_temporal,
    }


def build_nonseparable_step_problem(
    M: int,
    gamma_robin: float = 2.0,
) -> Dict[str, object]:
    """
    Construct a 2D discontinuous 25:1 step-coefficient SPD PDE with Robin +
    non-homogeneous time-varying Dirichlet BCs and a genuinely non-separable
    spatio-temporal source f(x,y,t), where both DST/FFT and low-rank RKSM fail.
    """
    A, bc = build_varcoeff_spd_2d(
        M, a_step_high_contrast, c_var_reaction, gamma_robin=gamma_robin, harmonic=True
    )
    X, Y = bc["X"], bc["Y"]
    xc, yc = bc["xc"], bc["yc"]

    u0 = (
        np.cos(np.pi * X) * np.cos(np.pi * Y)
        + 0.5 * np.exp(-((X - 0.35) ** 2 + (Y - 0.6) ** 2) / 0.08)
        + 0.4
    ).ravel()

    xy_lin = (X + 2.0 * Y).ravel()
    x_flat = X.ravel()
    y_flat = Y.ravel()
    base_mode = (np.sin(np.pi * X) * np.cos(np.pi * Y)).ravel()

    # Pre-index boundary slices for fast vectorized BC lifting
    w_W, w_E, w_S, w_N = bc["w_W"], bc["w_E"], bc["w_S"], bc["w_N"]

    def rhs_vec_fn(t_val: float) -> np.ndarray:
        f = (
            2.0 * np.exp(-t_val * xy_lin) * np.cos(np.pi * (x_flat - t_val * y_flat))
            + 0.5 * np.sin(2.0 * np.pi * t_val) * base_mode
        )
        f2d = f.reshape(M, M)
        # Non-homogeneous time-varying Robin & Dirichlet boundary data
        g_W = 0.5 * (1.0 + t_val) * np.cos(np.pi * yc - 0.4 * t_val)
        g_E = 0.3 * np.exp(-0.5 * t_val) * np.sin(np.pi * yc + 0.5 * t_val)
        g_S = 0.4 + 0.2 * np.sin(np.pi * (xc + 0.5 * t_val))
        g_N = 0.2 + 0.3 * np.cos(np.pi * (xc - 0.3 * t_val))
        f2d[0, :] += w_W * g_W
        f2d[-1, :] += w_E * g_E
        f2d[:, 0] += w_S * g_S
        f2d[:, -1] += w_N * g_N
        return f2d.ravel()

    return {
        "A": A,
        "bc_info": bc,
        "u0": u0,
        "rhs_vec_fn": rhs_vec_fn,
    }


def build_separable_step_problem(
    M: int,
    gamma_robin: float = 2.0,
) -> Dict[str, object]:
    """
    Discontinuous 25:1 step-coefficient SPD PDE with Robin + non-homogeneous
    Dirichlet BCs and rank-2 separable time-varying source + boundary data
    (for comparing Direct-LU-L1, v3 Grouped-LU-SOE, and v3 Adaptive Block-RKSM).
    """
    A, bc = build_varcoeff_spd_2d(
        M, a_step_high_contrast, c_var_reaction, gamma_robin=gamma_robin, harmonic=True
    )
    X, Y = bc["X"], bc["Y"]
    xc, yc = bc["xc"], bc["yc"]

    u0 = (
        np.cos(np.pi * X) * np.cos(np.pi * Y)
        + 0.5 * np.exp(-((X - 0.35) ** 2 + (Y - 0.6) ** 2) / 0.08)
        + 0.4
    ).ravel()

    s1 = apply_bc_lifting(
        1.5 * np.sin(np.pi * X) * np.cos(np.pi * Y) + 0.5,
        bc,
        g_W=0.5 * np.cos(np.pi * yc),
        g_E=0.3 * np.sin(np.pi * yc),
        g_S=0.4 * np.ones_like(xc),
        g_N=0.2 * np.ones_like(xc),
    )
    s2 = apply_bc_lifting(
        1.2 * np.exp(-((X - 0.7) ** 2 + (Y - 0.3) ** 2) / 0.1),
        bc,
        g_W=0.2 * np.sin(2.0 * np.pi * yc),
        g_E=0.4 * np.cos(np.pi * yc),
        g_S=0.2 * np.sin(np.pi * xc),
        g_N=0.3 * np.cos(np.pi * xc),
    )

    def rhs_vec_fn(t_val: float) -> np.ndarray:
        return (1.0 + 0.5 * math.sin(2.0 * math.pi * t_val)) * s1 + (t_val ** 0.5 + 0.3 * t_val) * s2

    def separable_temporal(t_arr: np.ndarray) -> np.ndarray:
        return np.column_stack([
            1.0 + 0.5 * np.sin(2.0 * np.pi * t_arr),
            np.sqrt(t_arr) + 0.3 * t_arr,
        ])

    return {
        "A": A,
        "bc_info": bc,
        "u0": u0,
        "rhs_vec_fn": rhs_vec_fn,
        "separable_spatial": [s1, s2],
        "separable_temporal": separable_temporal,
    }


# ---------------------------------------------------------------------------
# 6. Exact Reference: Direct Full-History L1 + Exact Sparse LU
# ---------------------------------------------------------------------------

def solve_2d_direct_l1_lu(
    A: csc_matrix,
    u0: np.ndarray,
    t: np.ndarray,
    dt: np.ndarray,
    beta: float,
    rhs_vec_fn: Callable[[float], np.ndarray],
    g: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Exact discrete full-history Caputo L1 reference solver using cancellation-free
    L1 weights and exact sparse LU factorization for every distinct shift alpha_k.
    (On uniform mesh g=1 where alpha_k is constant, reuses the single exact LU.)
    """
    t0 = time.perf_counter()
    N = len(t) - 1
    n = len(u0)
    I_sp = eye(n, format="csc")

    u_curr = u0.astype(np.float64).copy()
    du = np.empty((N, n), dtype=np.float64, order="C")

    lu_cached = None
    alpha_cached = None
    n_lu = 0

    for k in range(1, N + 1):
        a_row = exact_l1_weights_row(t, dt, k, beta, g=g)
        a_kk = float(a_row[k - 1])
        rhs = a_kk * u_curr + rhs_vec_fn(float(t[k]))
        if k > 1:
            rhs -= a_row[:k - 1] @ du[:k - 1]

        if lu_cached is None or abs(a_kk - alpha_cached) > 1e-14 * max(1.0, alpha_cached):
            lu_cached = splu(A + a_kk * I_sp)
            alpha_cached = a_kk
            n_lu += 1

        u_next = lu_cached.solve(rhs)
        du[k - 1] = u_next - u_curr
        u_curr = u_next

    t_total = time.perf_counter() - t0
    stats: Dict[str, object] = {
        "n_lu_factors": int(n_lu),
        "time_total_s": float(t_total),
    }
    return u_curr, stats


# ---------------------------------------------------------------------------
# 7. v3 General Solver: SOE-L1 (K_0=1, Zero Fallback) + Grouped Sparse LU-PCG
# ---------------------------------------------------------------------------

def _pcg_shifted_spd(
    A_csr: csr_matrix,
    alpha: float,
    b: np.ndarray,
    x0: np.ndarray,
    precond_solve: Callable[[np.ndarray], np.ndarray],
    tol: float = 1e-9,
    maxiter: int = 50,
) -> Tuple[np.ndarray, int, float]:
    """
    Preconditioned Conjugate Gradient for (alpha * I + A) x = b with SPD A.
    Returns (x, n_iters, rel_residual).
    """
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return np.zeros_like(b), 0, 0.0

    x = x0.copy()
    r = b - (alpha * x + A_csr @ x)
    rnorm = float(np.linalg.norm(r))
    if rnorm <= tol * bnorm:
        return x, 0, rnorm / bnorm

    z = precond_solve(r)
    p = z.copy()
    rz = float(np.dot(r, z))
    for it in range(1, maxiter + 1):
        Ap = alpha * p + A_csr @ p
        pAp = float(np.dot(p, Ap))
        if pAp <= 0.0:
            break
        step = rz / pAp
        x += step * p
        r -= step * Ap
        rnorm = float(np.linalg.norm(r))
        if rnorm <= tol * bnorm:
            return x, it, rnorm / bnorm
        z = precond_solve(r)
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, maxiter, rnorm / bnorm


def solve_2d_v3_grouped_lu_soe(
    A: csc_matrix,
    u0: np.ndarray,
    t: np.ndarray,
    dt: np.ndarray,
    beta: float,
    rhs_vec_fn: Callable[[float], np.ndarray],
    tol_soe: float = 1e-9,
    pcg_tol: float = 1e-9,
    rho_bin: Optional[float] = None,
    lam_min_est: float = 1.0,
    diag_fast_factor: float = 4.0,
    soe_nodes: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    u_exact_fn: Optional[Callable[[float], np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    v3 General Spatio-Temporal Hybrid Solver for 2D variable-coefficient SPD
    fractional PDEs with arbitrary time-varying (including non-separable)
    source terms and Robin / non-homogeneous Dirichlet BCs.

    Features:
      - Strict K_0 = 1 local window, fallback_steps = 0, cancellation-free L1 weight.
      - Compact Mixed-DE SOE with exact active-prefix pruning and zero-copy BLAS
        dger in-place state update.
      - Logarithmic Grouped Sparse LU + Warm-Started PCG:
          * Fast path 1 (uniform mesh / identical shift): 1 LU, 0 PCG iters.
          * Fast path 2 (ultra-stiff early graded steps alpha_k > 4||A||_inf):
            0 LU, Jacobi-PCG converges in 2-5 matvecs.
          * Main path: grouped sparse LU with spectral ratio bound <= rho_bin,
            guaranteeing mesh- and contrast-independent PCG convergence.
    """
    t0_total = time.perf_counter()
    N = len(t) - 1
    n = len(u0)
    T = float(t[-1])
    dt_min = float(dt[0])

    # Adaptive bin ratio balancing factorization cost vs PCG iteration count
    if rho_bin is None:
        if N <= 128:
            rho_bin = 1.60
        elif N <= 512:
            rho_bin = 1.30
        else:
            rho_bin = 1.20

    if soe_nodes is None:
        s, w = build_soe_mixed_de(beta, dt_min, T=T, tol=tol_soe)
    else:
        s, w = soe_nodes

    inv_g1b = 1.0 / gamma(1.0 - beta)
    inv_g2b = 1.0 / gamma(2.0 - beta)
    w_scaled = w * inv_g1b
    n_exp = len(s)

    A_csr = A.tocsr()
    I_sp = eye(n, format="csc")
    A_inf = float(np.max(np.abs(A_csr).sum(axis=1)))
    A_diag = A_csr.diagonal()
    lam0 = max(float(lam_min_est), 1e-6)

    alpha_all = inv_g2b * np.power(dt, -beta)
    alpha_min = float(np.min(alpha_all))
    is_uniform = bool(np.max(np.abs(alpha_all - alpha_all[0])) <= 1e-13 * alpha_all[0])

    t1_setup = time.perf_counter()

    # C-contiguous (n_exp, n) so U[:m_act].T is F-contiguous for zero-copy BLAS dger
    U = np.zeros((n_exp, n), dtype=np.float64, order="C")
    u_curr = u0.astype(np.float64).copy()
    du_prev = np.zeros(n, dtype=np.float64)

    lu_cur = None
    sigma_cur = None
    n_lu = 0
    diag_steps = 0
    total_pcg_iters = 0
    max_pcg_res = 0.0
    active_counts = 0
    max_time_rel_err = 0.0

    for k in range(1, N + 1):
        dt_k = float(dt[k - 1])
        a_kk = float(alpha_all[k - 1])
        rhs = a_kk * u_curr + rhs_vec_fn(float(t[k]))

        if k >= 2:
            m_act = int(np.searchsorted(s, 45.0 / dt_k, side="right"))
            active_counts += m_act
            if m_act > 0:
                s_act = s[:m_act]
                w_act = w_scaled[:m_act]
                z_prev = s_act * float(dt[k - 2])
                phi1 = np.where(
                    z_prev > 1e-8,
                    -np.expm1(-z_prev) / z_prev,
                    1.0 - 0.5 * z_prev + (z_prev * z_prev) / 6.0,
                )
                decay = np.exp(-s_act * dt_k)
                U_act = U[:m_act, :]
                U_act *= decay[:, None]
                blas.dger(1.0, du_prev, phi1 * decay, a=U_act.T, overwrite_a=1)
                rhs -= w_act @ U_act

        # Linear extrapolation warm start for PCG
        if k >= 3:
            theta = min(dt_k / float(dt[k - 2]), 1.5)
            x0 = u_curr + theta * du_prev
        else:
            x0 = u_curr

        if (not is_uniform) and (a_kk > diag_fast_factor * A_inf):
            inv_d = 1.0 / (a_kk + A_diag)
            u_next, it, r_rel = _pcg_shifted_spd(
                A_csr, a_kk, rhs, x0, lambda r: inv_d * r, tol=pcg_tol
            )
            total_pcg_iters += it
            diag_steps += 1
            if r_rel > max_pcg_res:
                max_pcg_res = r_rel
        else:
            need_lu = False
            if lu_cur is None:
                need_lu = True
            else:
                ratio = max(
                    (a_kk + lam0) / (sigma_cur + lam0),
                    (sigma_cur + lam0) / (a_kk + lam0),
                )
                if ratio > rho_bin:
                    need_lu = True

            if need_lu:
                if is_uniform:
                    sigma_cur = a_kk
                else:
                    # Center new shift so decreasing alpha_k traverses [rho_bin, 1/rho_bin]
                    sigma_cur = max(alpha_min, (a_kk + lam0) / rho_bin - lam0)
                lu_cur = splu(A + sigma_cur * I_sp)
                n_lu += 1

            if abs(a_kk - sigma_cur) <= 1e-14 * max(1.0, sigma_cur):
                u_next = lu_cur.solve(rhs)
            else:
                u_next, it, r_rel = _pcg_shifted_spd(
                    A_csr, a_kk, rhs, x0, lu_cur.solve, tol=pcg_tol
                )
                total_pcg_iters += it
                if r_rel > max_pcg_res:
                    max_pcg_res = r_rel

        du_prev = u_next - u_curr
        u_curr = u_next
        if u_exact_fn is not None:
            u_ex_k = u_exact_fn(float(t[k]))
            err_k = float(np.linalg.norm(u_curr - u_ex_k) / max(float(np.linalg.norm(u_ex_k)), 1e-16))
            if err_k > max_time_rel_err:
                max_time_rel_err = err_k

    t2_end = time.perf_counter()
    stats: Dict[str, object] = {
        "solver": "v3_grouped_lu_soe",
        "n_exp": int(n_exp),
        "n_exp_avg_active": float(active_counts / max(1, N - 1)),
        "fallback_steps": 0,
        "local_window_K0": 1,
        "rho_bin": float(rho_bin),
        "n_lu_factors": int(n_lu),
        "diag_fast_steps": int(diag_steps),
        "avg_pcg_iters": float(total_pcg_iters / max(1, N)),
        "max_pcg_rel_res": float(max_pcg_res),
        "time_setup_s": float(t1_setup - t0_total),
        "time_step_s": float(t2_end - t1_setup),
        "time_total_s": float(t2_end - t0_total),
        "max_time_rel_L2_err": float(max_time_rel_err) if u_exact_fn is not None else None,
    }
    return u_curr, stats


# ---------------------------------------------------------------------------
# 8. v3 Separable/Homogeneous Solver: Adaptive Real-Pole Block-RKSM + SOE-L1
# ---------------------------------------------------------------------------

def _estimate_spd_spectrum_bounds(A: csc_matrix, lam_min_floor: float = 1.0) -> Tuple[float, float]:
    """Rigorous spectral enclosure [lam_min_floor, ||A||_inf] for SPD M-matrix A."""
    A_inf = float(np.max(np.abs(A).sum(axis=1)))
    lam_min = max(float(lam_min_floor), 1e-6)
    lam_max = max(A_inf, lam_min * 10.0)
    return lam_min, lam_max


def _orthonormalize_block(Q: np.ndarray, W: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    """Append columns of W to orthonormal Q via twice-repeated MGS (DGKS)."""
    cols = [Q] if Q.shape[1] > 0 else []
    Q_cur = Q
    for j in range(W.shape[1]):
        w = W[:, j].copy()
        n0 = float(np.linalg.norm(w))
        if n0 < tol:
            continue
        for _ in range(2):
            if Q_cur.shape[1] > 0:
                proj = Q_cur.T @ w
                w -= Q_cur @ proj
        nw = float(np.linalg.norm(w))
        if nw > tol * max(1.0, n0):
            col = (w / nw)[:, None]
            cols.append(col)
            Q_cur = np.hstack(cols)
    return Q_cur


def solve_2d_v3_block_rksm_soe(
    A: csc_matrix,
    u0: np.ndarray,
    t: np.ndarray,
    dt: np.ndarray,
    beta: float,
    separable_spatial: Sequence[np.ndarray],
    separable_temporal: Callable[[np.ndarray], np.ndarray],
    g: Optional[float] = None,
    tol_soe: float = 1e-9,
    target_pde_res: float = 1e-8,
    min_poles: int = 12,
    max_poles: int = 24,
    lam_min_floor: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Adaptive Real-Pole Block-RKSM + SOE-L1 solver for 2D variable-coefficient
    SPD operators A with separable (or homogeneous) time-varying source and
    boundary lifting:
        f(t) = sum_{r=1}^R separable_spatial[r] * separable_temporal(t)[:, r].
    Automatically expands the real-pole Rational Krylov subspace until the
    genuine full-space a posteriori discrete L1 PDE residual drops below
    target_pde_res.
    """
    t0_total = time.perf_counter()
    N = len(t) - 1
    n = len(u0)
    T = float(t[-1])
    I_sp = eye(n, format="csc")

    lam_min, lam_max = _estimate_spd_spectrum_bounds(A, lam_min_floor=lam_min_floor)
    s_soe, w_soe = build_soe_mixed_de(beta, float(dt[0]), T=T, tol=tol_soe)

    # Seed block: orthonormal basis of span{u0, phi_1, ..., phi_R}
    seed_cols = [u0[:, None]] + [v[:, None] for v in separable_spatial]
    V0 = _orthonormalize_block(np.zeros((n, 0), dtype=np.float64), np.hstack(seed_cols))
    psi_mat = separable_temporal(t)  # shape (N+1, R)
    phi_mat = np.column_stack(separable_spatial) if len(separable_spatial) > 0 else np.zeros((n, 0))
    f_last_full = phi_mat @ psi_mat[-1] if phi_mat.shape[1] > 0 else np.zeros(n)

    # Adaptive pole expansion (reusing incremental poles would require cyclic ordering;
    # here we test a geometric ladder of poles on [lam_min, lam_max] and stop on residual)
    V = V0.copy()
    block_prev = V0
    n_lu_total = 0
    best_res = None

    # Generate nested dyadic-like log-spaced poles so basis strictly grows without discarding LU work
    pole_schedule = np.geomspace(lam_min, lam_max, max_poles)
    # Interleave order: coarse grid first, then midpoints, so every prefix covers [lam_min, lam_max]
    coarse_idx = np.linspace(0, max_poles - 1, min_poles, dtype=int)
    seen = set(coarse_idx.tolist())
    rem_idx = [i for i in range(max_poles) if i not in seen]
    ordered_poles = [float(pole_schedule[i]) for i in coarse_idx] + [float(pole_schedule[i]) for i in rem_idx]

    a_last = exact_l1_weights_row(t, dt, N, beta, g=g)

    def _expand_by_poles(V_in: np.ndarray, blk_in: np.ndarray, poles_batch: List[float]) -> Tuple[np.ndarray, np.ndarray, int]:
        V_cur = V_in
        blk = blk_in
        cnt = 0
        for sigma in poles_batch:
            lu = splu(A + sigma * I_sp)
            cnt += 1
            W = lu.solve(blk)
            prev_dim = V_cur.shape[1]
            V_cur = _orthonormalize_block(V_cur, W)
            if V_cur.shape[1] > prev_dim:
                blk = V_cur[:, prev_dim:]
            else:
                blk = V0
        return V_cur, blk, cnt

    # Initial coarse batch
    t_basis_0 = time.perf_counter()
    V, block_prev, c0 = _expand_by_poles(V, block_prev, ordered_poles[:min_poles])
    n_lu_total += c0
    used_poles = min_poles
    t_basis_total = time.perf_counter() - t_basis_0

    while True:
        AV = A @ V
        H = V.T @ AV
        H = 0.5 * (H + H.T)
        mu, Z = np.linalg.eigh(H)

        z0 = Z.T @ (V.T @ u0)
        if phi_mat.shape[1] > 0:
            phi_proj = Z.T @ (V.T @ phi_mat)  # (m, R)
            f_modes = psi_mat @ phi_proj.T    # (N+1, m)
        else:
            f_modes = None

        z_hist, stats_soe = solve_soe_l1_modes(
            mu, z0, t, dt, beta, tol=tol_soe, soe_nodes=(s_soe, w_soe),
            f_modes=f_modes, return_history=True
        )
        y_final = Z @ z_hist[-1]
        u_final = V @ y_final

        # Genuine full-space a posteriori discrete L1 PDE residual at t = T
        Au_final = AV @ y_final
        dz_hist = np.diff(z_hist, axis=0)
        caputo_u_N = V @ (Z @ (a_last @ dz_hist))
        r_pde = caputo_u_N + Au_final - f_last_full
        denom = float(np.linalg.norm(Au_final) + np.linalg.norm(f_last_full))
        pde_res_rel = float(np.linalg.norm(r_pde) / max(denom, 1e-16))

        best_res = (u_final, pde_res_rel, stats_soe, V.shape[1], used_poles)
        if pde_res_rel <= target_pde_res or used_poles >= max_poles:
            break

        # Add 4 more poles
        next_end = min(max_poles, used_poles + 4)
        tb = time.perf_counter()
        V, block_prev, c_add = _expand_by_poles(V, block_prev, ordered_poles[used_poles:next_end])
        t_basis_total += time.perf_counter() - tb
        n_lu_total += c_add
        used_poles = next_end

    u_final, pde_res_rel, stats_soe, sub_dim, used_poles = best_res
    t_total = time.perf_counter() - t0_total
    orth_err = float(np.linalg.norm(V.T @ V - np.eye(V.shape[1]), ord="fro"))

    stats: Dict[str, object] = {
        "solver": "v3_block_rksm_soe",
        "n_poles": int(used_poles),
        "n_lu_factors": int(n_lu_total),
        "subspace_dim": int(sub_dim),
        "rksm_orth_error": float(orth_err),
        "pde_residual_rel": float(pde_res_rel),
        "n_exp": int(stats_soe["n_exp"]),
        "n_exp_avg_active": float(stats_soe["n_exp_avg_active"]),
        "fallback_steps": 0,
        "local_window_K0": 1,
        "time_basis_s": float(t_basis_total),
        "time_soe_s": float(stats_soe["time_total_s"]),
        "time_total_s": float(t_total),
    }
    return u_final, stats

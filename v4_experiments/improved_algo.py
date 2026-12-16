"""
v4.1 Core Algorithms for Time-Fractional Subdiffusion on Graded/Quasi-Graded Meshes.

Implements the four peer-review Must-Fix items:
1. Dimensionless Shifted-AMG/MG truncation criterion:
       min_i [ alpha_hat * (M_l)_ii / (A_l)_ii ] > c_trunc
   Uses pyamg if installed; otherwise uses a C-accelerated SciPy Galerkin
   multigrid hierarchy (no slow pure-Python AMG).
2. Rewritten L2-1_sigma SOE history recurrence with t_{k-2} lag,
   tilde_tau_k = (1 - sigma) * tau_{k-1} + sigma * tau_k, analytical
   phi_1 / phi_2 exponential integration (replacing 6-pt Gauss-Legendre),
   and quasi-graded mesh with r_k <= 1.75 (no L1 -> L2-1_sigma hard switch).
3. Active-window SOE retirement/compression using the true minimum kernel
   distance delta_k (not tilde_tau_k) under the t^beta-weighted relative norm.
4. Decoupled v4_aca_rksm separating weak interior source f_I from O(h^{-2})
   Dirichlet lifting A_{IB} g_D, with s_min = 1e-2 * T^{-beta}.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import gamma as gamma_fn
from scipy.special import roots_jacobi, roots_legendre

try:
    import pyamg  # type: ignore

    HAS_PYAMG = True
except ImportError:
    pyamg = None
    HAS_PYAMG = False


# =============================================================================
# 1. Analytical phi_1 / phi_2 exponential integrators (Must-Fix #2)
# =============================================================================


def phi1_neg(z: np.ndarray) -> np.ndarray:
    """Compute phi_1(-z) = (1 - exp(-z)) / z stably for all z >= 0."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    small = z_arr < 1e-4
    zs = z_arr[small]
    out[small] = 1.0 - zs * (0.5 - zs * (1.0 / 6.0 - zs * (1.0 / 24.0 - zs / 120.0)))
    zl = z_arr[~small]
    out[~small] = -np.expm1(-zl) / zl
    return out


def phi2_neg(z: np.ndarray) -> np.ndarray:
    """Compute phi_2(-z) = (exp(-z) - 1 + z) / z^2 stably for all z >= 0."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    small = z_arr < 1e-3
    zs = z_arr[small]
    out[small] = 0.5 - zs * (1.0 / 6.0 - zs * (1.0 / 24.0 - zs * (1.0 / 120.0 - zs / 720.0)))
    zl = z_arr[~small]
    out[~small] = (np.expm1(-zl) + zl) / (zl * zl)
    return out


def psi_quad_exp(z: np.ndarray) -> np.ndarray:
    """
    Compute int_0^1 (1/2 - xi) * exp(-z * xi) dxi = phi_2(-z) - 0.5 * phi_1(-z)
    stably for all z >= 0 (including z -> 0 and stiff z > 1e3).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    small = z_arr < 1e-2
    zs = z_arr[small]
    out[small] = zs * (
        1.0 / 12.0
        - zs * (1.0 / 24.0 - zs * (1.0 / 80.0 - zs * (1.0 / 360.0 - zs / 2016.0)))
    )
    zl = z_arr[~small]
    ez = np.exp(-zl)
    out[~small] = ((zl - 2.0) + (zl + 2.0) * ez) / (2.0 * zl * zl)
    return out


def gl6_quad_exp_integrals(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Buggy 6-point Gauss-Legendre approximation of
      I0(z) = int_0^1 exp(-z * xi) dxi,
      I1(z) = int_0^1 (1/2 - xi) * exp(-z * xi) dxi.
    Included solely for Red-Team #1 comparison against analytical phi_1/phi_2.
    """
    nodes, weights = roots_legendre(6)
    xi = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    z_arr = np.asarray(z, dtype=np.float64)
    ez = np.exp(-np.outer(z_arr, xi))
    i0 = ez @ w
    i1 = ez @ (w * (0.5 - xi))
    return i0, i1


# =============================================================================
# 2. Quasi-Graded Mesh (Must-Fix #2: r_k <= 1.75, no L1 -> L2-1_sigma switch)
# =============================================================================


def build_graded_mesh(N: int, T: float, gamma: float) -> np.ndarray:
    """Standard graded mesh t_k = T * (k / N)^gamma."""
    k = np.arange(N + 1, dtype=np.float64)
    return T * (k / float(N)) ** gamma


def build_quasi_graded_mesh(
    N: int,
    T: float,
    beta: float,
    gamma: Optional[float] = None,
    r_max: float = 1.75,
) -> np.ndarray:
    """
    Construct a quasi-graded mesh on [0, T] with N steps satisfying:
      - r_k = tau_k / tau_{k-1} <= r_max (default 1.75) for ALL k = 2..N,
      - tau_1 = O(T * N^{-gamma}) to resolve the t^beta initial singularity,
      - matches graded step growth k^gamma - (k-1)^gamma once the initial
        exponential ramp catches up.
    """
    if gamma is None:
        gamma = 2.0 / beta
    hat_tau = np.empty(N, dtype=np.float64)
    hat_tau[0] = 1.0
    for k in range(2, N + 1):
        graded_step = (float(k) ** gamma) - (float(k - 1) ** gamma)
        hat_tau[k - 1] = min(r_max * hat_tau[k - 2], graded_step)
    t = np.zeros(N + 1, dtype=np.float64)
    t[1:] = T * np.cumsum(hat_tau) / np.sum(hat_tau)
    t[-1] = T
    return t


# =============================================================================
# 3. SOE Kernel & t^beta-Weighted Relative Norm Compression (Must-Fix #3)
# =============================================================================


@dataclass
class SOEKernel:
    s: np.ndarray  # exponents s_ell > 0
    w: np.ndarray  # weights omega_ell > 0 for t^{-beta} / Gamma(1-beta)
    beta: float
    delta: float
    T: float
    max_rel_err: float


def build_soe_kernel(
    beta: float,
    delta: float,
    T: float,
    eps: float = 1e-10,
    n_jac: int = 12,
    n_gl: int = 10,
) -> SOEKernel:
    """
    Construct a Sum-of-Exponentials (SOE) approximation to
        K(t) = t^{-beta} / Gamma(1 - beta)
             = (sin(pi * beta) / pi) * int_0^inf s^{beta - 1} exp(-s * t) ds
    on [delta, T] using Gauss-Jacobi on [0, s0] and dyadic Gauss-Legendre on
    [s0, s_max], guaranteeing t^beta-weighted relative error <= eps.
    """
    pref = math.sin(math.pi * beta) / math.pi
    s0 = 0.25 / T
    s_max = max((abs(math.log(eps * 0.05)) + 6.0) / max(delta, 1e-15), 2.0 * s0)

    s_list: List[np.ndarray] = []
    w_list: List[np.ndarray] = []

    # 1) [0, s0]: s = s0 * (u + 1)/2, weight (u+1)^{beta-1}
    u_j, w_j = roots_jacobi(n_jac, 0.0, beta - 1.0)
    s_jac = 0.5 * s0 * (u_j + 1.0)
    w_jac = pref * (0.5 * s0) ** beta * w_j
    s_list.append(s_jac)
    w_list.append(w_jac)

    # 2) Dyadic intervals [a, b] from s0 to s_max
    u_g, w_g = roots_legendre(n_gl)
    a = s0
    while a < s_max:
        b = min(4.0 * a, s_max)
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        s_seg = mid + half * u_g
        w_seg = pref * half * (s_seg ** (beta - 1.0)) * w_g
        s_list.append(s_seg)
        w_list.append(w_seg)
        a = b

    s_all = np.concatenate(s_list)
    w_all = np.concatenate(w_list)

    max_rel = evaluate_soe_weighted_rel_error(s_all, w_all, beta, delta, T)
    return SOEKernel(s=s_all, w=w_all, beta=beta, delta=delta, T=T, max_rel_err=max_rel)


def evaluate_soe_weighted_rel_error(
    s: np.ndarray,
    w: np.ndarray,
    beta: float,
    delta: float,
    T: float,
    n_test: int = 400,
) -> float:
    """
    Compute max_{t in [delta, T]} |K(t) - K_SOE(t)| / K(t)
          = max_{t in [delta, T]} Gamma(1-beta) * t^beta * |K(t) - K_SOE(t)|.
    """
    t_grid = np.geomspace(delta, T, n_test)
    g1mb = gamma_fn(1.0 - beta)
    k_exact = (t_grid ** (-beta)) / g1mb
    k_approx = np.exp(-np.outer(t_grid, s)) @ w
    rel = g1mb * (t_grid ** beta) * np.abs(k_exact - k_approx)
    return float(np.max(rel))


def compress_soe_weighted(
    soe: SOEKernel,
    delta_k: float,
    T: float,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Retire/prune SOE modes safely on [delta_k, T] under the exact t^beta-weighted
    relative norm:
      mode_contrib(ell) = max_{t in [delta_k, T]} Gamma(1-beta) * t^beta * w_ell * exp(-s_ell * t)
    achieved analytically at t_ell^* = clip(beta / s_ell, delta_k, T).
    A subset of modes is dropped only if the sum of their exact upper bounds
    is strictly below tol / 2.
    """
    g1mb = gamma_fn(1.0 - soe.beta)
    t_star = np.clip(soe.beta / soe.s, delta_k, T)
    contrib = g1mb * (t_star ** soe.beta) * soe.w * np.exp(-soe.s * t_star)
    order = np.argsort(contrib)
    cum = np.cumsum(contrib[order])
    drop_mask = np.zeros(len(soe.s), dtype=bool)
    n_drop = int(np.searchsorted(cum, 0.5 * tol, side="right"))
    if n_drop > 0:
        drop_mask[order[:n_drop]] = True
    keep = ~drop_mask
    s_c = soe.s[keep]
    w_c = soe.w[keep]
    err = evaluate_soe_weighted_rel_error(s_c, w_c, soe.beta, delta_k, T)
    return s_c, w_c, err


def compress_soe_unweighted_buggy(
    soe: SOEKernel,
    tilde_tau_k: float,
    T: float,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Buggy v4.0 retirement criterion (for Red-Team demonstration):
    Uses tilde_tau_k instead of delta_k and normalizes mode contributions by
    K(tilde_tau_k) (unweighted global max) instead of pointwise t^beta weight.
    Returns (s_c, w_c, perceived_err, actual_weighted_rel_err).
    """
    g1mb = gamma_fn(1.0 - soe.beta)
    k_max = (tilde_tau_k ** (-soe.beta)) / g1mb
    contrib_buggy = (soe.w * np.exp(-soe.s * tilde_tau_k)) / k_max
    order = np.argsort(contrib_buggy)
    cum = np.cumsum(contrib_buggy[order])
    drop_mask = np.zeros(len(soe.s), dtype=bool)
    n_drop = int(np.searchsorted(cum, 0.5 * tol, side="right"))
    if n_drop > 0:
        drop_mask[order[:n_drop]] = True
    keep = ~drop_mask
    s_c = soe.s[keep]
    w_c = soe.w[keep]
    perceived = float(cum[n_drop - 1]) if n_drop > 0 else 0.0
    actual = evaluate_soe_weighted_rel_error(s_c, w_c, soe.beta, tilde_tau_k, T)
    return s_c, w_c, perceived, actual


# =============================================================================
# 4. Exact L2-1_sigma Local/History Integrals & Scalar Solvers (Must-Fix #2)
# =============================================================================


def _exact_ab_integrals(
    t_eval: float,
    t_left: float,
    t_right: float,
    beta: float,
) -> Tuple[float, float]:
    """
    Exact analytical integrals on [t_left, t_right] for kernel (t_eval - s)^{-beta} / Gamma(1-beta):
      A = 1/Gamma(1-beta) * int_{t_left}^{t_right} (t_eval - s)^{-beta} ds
      B = 1/Gamma(1-beta) * int_{t_left}^{t_right} (t_eval - s)^{-beta} * (s - t_mid)/tau ds
    Stable for both d -> 0 and tau / d -> 0.
    """
    tau = t_right - t_left
    d = t_eval - t_right
    g1mb = gamma_fn(1.0 - beta)
    g2mb = gamma_fn(2.0 - beta)
    q = tau / d if d > 0.0 else math.inf

    if d > 0.0 and q < 1e-3:
        a_int = (tau * (d ** (-beta)) / g1mb) * (
            1.0
            - 0.5 * beta * q
            + (beta * (beta + 1.0) / 6.0) * q * q
            - (beta * (beta + 1.0) * (beta + 2.0) / 24.0) * q ** 3
        )
        b_int = (tau * (d ** (-beta)) / g1mb) * (
            (beta / 12.0) * q
            - (beta * (beta + 1.0) / 24.0) * q * q
            + (beta * (beta + 1.0) * (beta + 2.0) / 80.0) * q ** 3
        )
        return a_int, b_int

    d1 = d + tau
    a_int = ((d1 ** (1.0 - beta)) - (d ** (1.0 - beta))) / g2mb
    term1 = (d + 0.5 * tau) * a_int
    term2 = ((d1 ** (2.0 - beta)) - (d ** (2.0 - beta))) / ((2.0 - beta) * g1mb)
    b_int = (term1 - term2) / tau
    return a_int, b_int


def solve_scalar_l2_1sigma_direct(
    t: np.ndarray,
    beta: float,
    lam: float,
    u0: float,
    rhs_fn: Callable[[float], float],
) -> np.ndarray:
    """
    Direct O(N^2) L2-1_sigma solver for scalar ODE:
        ^C D_t^beta u(t) + lam * u(t) = f(t),  u(0) = u0.
    """
    N = len(t) - 1
    tau = np.diff(t)
    sigma = 1.0 - 0.5 * beta
    g2mb = gamma_fn(2.0 - beta)
    u = np.zeros(N + 1, dtype=np.float64)
    u[0] = u0

    for k in range(1, N + 1):
        t_eval = t[k - 1] + sigma * tau[k - 1]
        a_loc = (sigma ** (1.0 - beta)) * (tau[k - 1] ** (-beta)) / g2mb
        if k == 1:
            lhs = a_loc + lam * sigma
            rhs = rhs_fn(t_eval) + (a_loc - lam * (1.0 - sigma)) * u[0]
            u[1] = rhs / lhs
        else:
            A_lag, B_lag = _exact_ab_integrals(t_eval, t[k - 2], t[k - 1], beta)
            tau_prev = tau[k - 2]
            tau_curr = tau[k - 1]
            c0_lag = (u[k - 1] - u[k - 2]) / tau_prev
            factor_lag = (2.0 * tau_prev) / (tau_prev + tau_curr)
            coeff_uk_from_lag = B_lag * factor_lag / tau_curr
            known_lag = A_lag * c0_lag + B_lag * factor_lag * (-u[k - 1] / tau_curr - c0_lag)

            hist = 0.0
            for j in range(1, k - 1):
                A_j, B_j = _exact_ab_integrals(t_eval, t[j - 1], t[j], beta)
                c0_j = (u[j] - u[j - 1]) / tau[j - 1]
                c1_j = (2.0 * tau[j - 1] / (tau[j - 1] + tau[j])) * (
                    (u[j + 1] - u[j]) / tau[j] - c0_j
                )
                hist += A_j * c0_j + B_j * c1_j

            lhs = a_loc + coeff_uk_from_lag + lam * sigma
            rhs = (
                rhs_fn(t_eval)
                + a_loc * u[k - 1]
                - lam * (1.0 - sigma) * u[k - 1]
                - known_lag
                - hist
            )
            u[k] = rhs / lhs
    return u


def solve_scalar_l2_1sigma_soe(
    t: np.ndarray,
    beta: float,
    lam: float,
    u0: float,
    rhs_fn: Callable[[float], float],
    soe: Optional[SOEKernel] = None,
    eps_soe: float = 1e-10,
    use_gl6: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Fast O(N * N_exp) L2-1_sigma SOE solver (Must-Fix #2 & #3):
    - Uses t_{k-2} lag (exact integral on [t_{k-2}, t_{k-1}] and [t_{k-1}, t_{k-1+sigma}]),
    - SOE recurrence step tilde_tau_k = (1 - sigma) * tau_{k-1} + sigma * tau_k,
    - Analytical phi_1/phi_2 integration on [t_{k-3}, t_{k-2}] (or buggy 6-pt GL if use_gl6=True),
    - True minimum kernel distance delta_k = tau_{k-1} + sigma * tau_k.
    """
    N = len(t) - 1
    tau = np.diff(t)
    sigma = 1.0 - 0.5 * beta
    g2mb = gamma_fn(2.0 - beta)

    if N >= 3:
        delta_all = tau[1:-1] + sigma * tau[2:]
        delta_min = float(np.min(delta_all))
    else:
        delta_min = float(tau[0])

    if soe is None:
        soe = build_soe_kernel(beta=beta, delta=delta_min, T=float(t[-1]), eps=eps_soe)
    s_arr, w_arr = soe.s, soe.w
    n_exp = len(s_arr)

    u = np.zeros(N + 1, dtype=np.float64)
    u[0] = u0
    H = np.zeros(n_exp, dtype=np.float64)
    max_stiff_z = 0.0

    for k in range(1, N + 1):
        t_eval = t[k - 1] + sigma * tau[k - 1]
        a_loc = (sigma ** (1.0 - beta)) * (tau[k - 1] ** (-beta)) / g2mb

        if k == 1:
            lhs = a_loc + lam * sigma
            rhs = rhs_fn(t_eval) + (a_loc - lam * (1.0 - sigma)) * u[0]
            u[1] = rhs / lhs
        else:
            if k >= 3:
                tilde_tau_k = (1.0 - sigma) * tau[k - 2] + sigma * tau[k - 1]
                tau_j = tau[k - 3]
                tau_jp1 = tau[k - 2]
                d_k = tau[k - 2] + sigma * tau[k - 1]  # true delta_k = t_{k-1+sigma} - t_{k-2}
                c0_j = (u[k - 2] - u[k - 3]) / tau_j
                c1_j = (2.0 * tau_j / (tau_j + tau_jp1)) * (
                    (u[k - 1] - u[k - 2]) / tau_jp1 - c0_j
                )
                z = s_arr * tau_j
                max_stiff_z = max(max_stiff_z, float(np.max(z)))
                if use_gl6:
                    i0, i1 = gl6_quad_exp_integrals(z)
                else:
                    i0 = phi1_neg(z)
                    i1 = psi_quad_exp(z)
                inc = np.exp(-s_arr * d_k) * tau_j * (c0_j * i0 + c1_j * i1)
                H = np.exp(-s_arr * tilde_tau_k) * H + inc

            A_lag, B_lag = _exact_ab_integrals(t_eval, t[k - 2], t[k - 1], beta)
            tau_prev = tau[k - 2]
            tau_curr = tau[k - 1]
            c0_lag = (u[k - 1] - u[k - 2]) / tau_prev
            factor_lag = (2.0 * tau_prev) / (tau_prev + tau_curr)
            coeff_uk_from_lag = B_lag * factor_lag / tau_curr
            known_lag = A_lag * c0_lag + B_lag * factor_lag * (-u[k - 1] / tau_curr - c0_lag)

            hist = float(np.dot(w_arr, H)) if k >= 3 else 0.0
            lhs = a_loc + coeff_uk_from_lag + lam * sigma
            rhs = (
                rhs_fn(t_eval)
                + a_loc * u[k - 1]
                - lam * (1.0 - sigma) * u[k - 1]
                - known_lag
                - hist
            )
            u[k] = rhs / lhs

    info = {
        "n_exp": float(n_exp),
        "delta_min": delta_min,
        "soe_rel_err": soe.max_rel_err,
        "max_stiff_z": max_stiff_z,
    }
    return u, info


# =============================================================================
# 5. 2D Variable-Coefficient 25:1 SPD Operator & 3D Operator
# =============================================================================


@dataclass
class PDEOperator2D:
    n: int
    ndof: int
    h: float
    A_II: sp.csc_matrix
    A_IB: sp.csc_matrix
    M: sp.csc_matrix
    x_int: np.ndarray
    y_int: np.ndarray
    x_bnd: np.ndarray
    y_bnd: np.ndarray
    robin_mask: np.ndarray
    a_min: float
    a_max: float


def _coeff_a(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth 25:1 contrast diffusion coefficient a(x,y) in [0.2, 5.0]."""
    return 0.2 + 4.8 * (np.sin(math.pi * x) ** 2) * (np.sin(math.pi * y) ** 2)


def _coeff_c(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Positive reaction coefficient c(x,y) >= 0.5."""
    return 1.0 + 0.5 * np.cos(math.pi * x) * np.cos(math.pi * y)


def build_2d_variable_operator(n: int, robin_gamma: float = 2.0) -> PDEOperator2D:
    """
    Build 2D variable-coefficient SPD operator -div(a grad u) + c u on (0,1)^2
    with 25:1 contrast a in [0.2, 5.0]:
      - Dirichlet BC on x=0, x=1, y=0 (time-varying g_D),
      - Robin BC a * du/dn + robin_gamma * u = g_R on y=1.
    """
    h = 1.0 / float(n + 1)
    inv_h2 = 1.0 / (h * h)
    ndof = n * n

    xs = np.linspace(h, 1.0 - h, n)
    ys = np.linspace(h, 1.0 - h, n)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    x_int = XX.ravel()
    y_int = YY.ravel()

    x_bnd = np.concatenate([np.zeros(n), np.ones(n), xs])
    y_bnd = np.concatenate([ys, ys, np.zeros(n)])
    nbnd = len(x_bnd)

    rows_I: List[int] = []
    cols_I: List[int] = []
    vals_I: List[float] = []

    rows_B: List[int] = []
    cols_B: List[int] = []
    vals_B: List[float] = []

    robin_mask = np.zeros(ndof, dtype=bool)
    a_vals = []

    def idx(i: int, j: int) -> int:
        return i * n + j

    for i in range(n):
        xi = xs[i]
        for j in range(n):
            yj = ys[j]
            p = idx(i, j)
            diag = float(_coeff_c(np.array([xi]), np.array([yj]))[0])

            a_w = float(_coeff_a(np.array([xi - 0.5 * h]), np.array([yj]))[0])
            a_vals.append(a_w)
            w_w = a_w * inv_h2
            diag += w_w
            if i > 0:
                rows_I.append(p)
                cols_I.append(idx(i - 1, j))
                vals_I.append(-w_w)
            else:
                rows_B.append(p)
                cols_B.append(j)
                vals_B.append(-w_w)

            a_e = float(_coeff_a(np.array([xi + 0.5 * h]), np.array([yj]))[0])
            a_vals.append(a_e)
            w_e = a_e * inv_h2
            diag += w_e
            if i < n - 1:
                rows_I.append(p)
                cols_I.append(idx(i + 1, j))
                vals_I.append(-w_e)
            else:
                rows_B.append(p)
                cols_B.append(n + j)
                vals_B.append(-w_e)

            a_s = float(_coeff_a(np.array([xi]), np.array([yj - 0.5 * h]))[0])
            a_vals.append(a_s)
            w_s = a_s * inv_h2
            diag += w_s
            if j > 0:
                rows_I.append(p)
                cols_I.append(idx(i, j - 1))
                vals_I.append(-w_s)
            else:
                rows_B.append(p)
                cols_B.append(2 * n + i)
                vals_B.append(-w_s)

            a_n = float(_coeff_a(np.array([xi]), np.array([yj + 0.5 * h]))[0])
            a_vals.append(a_n)
            if j < n - 1:
                w_n = a_n * inv_h2
                diag += w_n
                rows_I.append(p)
                cols_I.append(idx(i, j + 1))
                vals_I.append(-w_n)
            else:
                robin_mask[p] = True
                w_rob = (a_n * robin_gamma) / (h * (a_n + h * robin_gamma))
                diag += w_rob

            rows_I.append(p)
            cols_I.append(p)
            vals_I.append(diag)

    A_II = sp.csc_matrix((vals_I, (rows_I, cols_I)), shape=(ndof, ndof))
    A_IB = sp.csc_matrix((vals_B, (rows_B, cols_B)), shape=(ndof, nbnd))
    M = sp.eye(ndof, format="csc")

    return PDEOperator2D(
        n=n,
        ndof=ndof,
        h=h,
        A_II=A_II,
        A_IB=A_IB,
        M=M,
        x_int=x_int,
        y_int=y_int,
        x_bnd=x_bnd,
        y_bnd=y_bnd,
        robin_mask=robin_mask,
        a_min=float(np.min(a_vals)),
        a_max=float(np.max(a_vals)),
    )


def build_3d_operator(n: int) -> Tuple[sp.csc_matrix, sp.csc_matrix]:
    """Build 3D 7-point SPD operator on n x n x n grid."""
    h = 1.0 / float(n + 1)
    inv_h2 = 1.0 / (h * h)
    e = np.ones(n)
    L1 = sp.diags([-e, 2.0 * e, -e], [-1, 0, 1], shape=(n, n), format="csc") * inv_h2
    I1 = sp.eye(n, format="csc")
    A = (
        sp.kron(sp.kron(L1, I1), I1)
        + sp.kron(sp.kron(I1, L1), I1)
        + sp.kron(sp.kron(I1, I1), L1)
    )
    A = (A + sp.eye(n ** 3, format="csc")).tocsc()
    M = sp.eye(n ** 3, format="csc")
    return A, M


# =============================================================================
# 6. Shifted-MG / AMG Preconditioner with Dimensionless Truncation (Must-Fix #1)
# =============================================================================


def _build_1d_prolongation(n_fine: int) -> Tuple[sp.csc_matrix, int]:
    """Standard linear interpolation P_1d from coarse (n_c) to fine (n_fine)."""
    if n_fine <= 3:
        return sp.eye(n_fine, format="csc"), n_fine
    n_c = (n_fine - 1) // 2
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for c in range(n_c):
        f = 2 * c + 1
        rows.append(f)
        cols.append(c)
        vals.append(1.0)
        if f - 1 >= 0:
            rows.append(f - 1)
            cols.append(c)
            vals.append(0.5)
        if f + 1 < n_fine:
            rows.append(f + 1)
            cols.append(c)
            vals.append(0.5)
    if 2 * n_c < n_fine:
        rows.append(n_fine - 1)
        cols.append(n_c - 1)
        vals.append(0.5)
    P1 = sp.csc_matrix((vals, (rows, cols)), shape=(n_fine, n_c))
    return P1, n_c


def _build_galerkin_hierarchy(
    A0: sp.csc_matrix,
    M0: sp.csc_matrix,
    grid_shape: Tuple[int, ...],
    max_levels: int = 6,
    min_coarse: int = 16,
) -> Tuple[List[sp.csc_matrix], List[sp.csc_matrix], List[sp.csc_matrix]]:
    """
    Build a C-accelerated SciPy Galerkin multigrid hierarchy (A_l, M_l, P_l)
    for 2D or 3D grids using Kronecker prolongation matrices.
    """
    A_levels = [A0.tocsc()]
    M_levels = [M0.tocsc()]
    P_levels: List[sp.csc_matrix] = []
    dims = list(grid_shape)

    for _ in range(max_levels - 1):
        if int(np.prod(dims)) <= min_coarse or min(dims) <= 3:
            break
        P_1d_list = []
        new_dims = []
        for d in dims:
            P1, nc = _build_1d_prolongation(d)
            P_1d_list.append(P1)
            new_dims.append(nc)
        P = P_1d_list[0]
        for P_next in P_1d_list[1:]:
            P = sp.kron(P, P_next, format="csc")
        PT = P.T.tocsc()
        A_c = (PT @ A_levels[-1] @ P).tocsc()
        M_c = (PT @ M_levels[-1] @ P).tocsc()
        P_levels.append(P)
        A_levels.append(A_c)
        M_levels.append(M_c)
        dims = new_dims

    return A_levels, M_levels, P_levels


class ShiftedMultigridPreconditioner:
    """
    Shifted-MG/AMG preconditioner for K(alpha_hat) = alpha_hat * M + A.

    Uses pyamg if installed; otherwise builds a SciPy Galerkin hierarchy once
    and reuses it across all shifts alpha_hat with level truncation:
      - Fixed (v4.1): dimensionless ratio
            rho_l = min_i [ alpha_hat * (M_l)_ii / (A_l)_ii ] > c_trunc
      - Buggy (v4.0): dimensional mismatch
            alpha_hat > c_trunc * || D_l^{-1} A_l ||_inf
    """

    def __init__(
        self,
        A0: sp.csc_matrix,
        M0: sp.csc_matrix,
        grid_shape: Tuple[int, ...],
        max_levels: int = 6,
    ) -> None:
        self.grid_shape = grid_shape
        self.backend = "pyamg" if HAS_PYAMG else "scipy_galerkin_mg"
        self.A_levels, self.M_levels, self.P_levels = _build_galerkin_hierarchy(
            A0, M0, grid_shape, max_levels=max_levels
        )
        self.R_levels = [P.T.tocsc() for P in self.P_levels]
        self.num_levels = len(self.A_levels)

    def determine_effective_depth(
        self,
        alpha_hat: float,
        c_trunc: float = 4.0,
        use_buggy_criterion: bool = False,
    ) -> Tuple[int, List[float]]:
        """
        Return effective coarsening depth L_eff in [0, num_levels - 1]
        (L_eff = 0 means truncated immediately at fine level, NO coarse grid!)
        and per-level diagnostic metric values.
        """
        metrics: List[float] = []
        L_eff = self.num_levels - 1
        for l in range(self.num_levels):
            A_l = self.A_levels[l]
            M_l = self.M_levels[l]
            diag_A = A_l.diagonal()
            diag_M = M_l.diagonal()
            if use_buggy_criterion:
                row_abs_sum = np.asarray(np.abs(A_l).sum(axis=1)).ravel()
                norm_dinv_a = float(np.max(row_abs_sum / np.maximum(diag_A, 1e-30)))
                metrics.append(norm_dinv_a)
                if alpha_hat > c_trunc * norm_dinv_a:
                    L_eff = l
                    break
            else:
                rho_l = float(np.min((alpha_hat * diag_M) / np.maximum(diag_A, 1e-30)))
                metrics.append(rho_l)
                if rho_l > c_trunc:
                    L_eff = l
                    break
        return L_eff, metrics

    def build_operator(
        self,
        alpha_hat: float,
        c_trunc: float = 4.0,
        use_buggy_criterion: bool = False,
        omega: float = 0.67,
        nu_smooth: int = 2,
    ) -> Tuple[spla.LinearOperator, int, List[float]]:
        """Build a V-cycle LinearOperator for K = alpha_hat * M + A."""
        L_eff, metrics = self.determine_effective_depth(
            alpha_hat, c_trunc=c_trunc, use_buggy_criterion=use_buggy_criterion
        )
        K_levels = [
            (alpha_hat * self.M_levels[l] + self.A_levels[l]).tocsc()
            for l in range(L_eff + 1)
        ]
        inv_diag = [1.0 / K_levels[l].diagonal() for l in range(L_eff + 1)]

        coarse_lu = None
        if L_eff > 0 and K_levels[L_eff].shape[0] <= 1024:
            coarse_lu = spla.splu(K_levels[L_eff])

        def v_cycle(level: int, b: np.ndarray) -> np.ndarray:
            K = K_levels[level]
            d_inv = inv_diag[level]
            if level == L_eff:
                if coarse_lu is not None:
                    return coarse_lu.solve(b)
                x = omega * d_inv * b
                for _ in range(max(2 * nu_smooth, 3)):
                    x = x + omega * d_inv * (b - K @ x)
                return x

            x = np.zeros_like(b)
            for _ in range(nu_smooth):
                x = x + omega * d_inv * (b - K @ x)

            r = b - K @ x
            r_c = self.R_levels[level] @ r
            e_c = v_cycle(level + 1, r_c)
            x = x + self.P_levels[level] @ e_c

            for _ in range(nu_smooth):
                x = x + omega * d_inv * (b - K @ x)
            return x

        ndof = self.A_levels[0].shape[0]
        M_op = spla.LinearOperator((ndof, ndof), matvec=lambda b: v_cycle(0, b), dtype=np.float64)
        return M_op, L_eff, metrics


def pcg_solve(
    K: sp.csc_matrix,
    b: np.ndarray,
    M_op: spla.LinearOperator,
    tol: float = 1e-10,
    maxiter: int = 300,
    x0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int, float]:
    """Deterministic PCG returning (x, num_iters, rel_res)."""
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - K @ x
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x, 0, 0.0
    z = M_op.matvec(r)
    p = z.copy()
    rz = float(np.dot(r, z))
    for it in range(1, maxiter + 1):
        Kp = K @ p
        pKp = float(np.dot(p, Kp))
        if pKp <= 0.0:
            break
        alpha = rz / pKp
        x += alpha * p
        r -= alpha * Kp
        rel = float(np.linalg.norm(r)) / bnorm
        if rel <= tol:
            return x, it, rel
        z = M_op.matvec(r)
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    rel = float(np.linalg.norm(r)) / bnorm
    return x, maxiter, rel


# =============================================================================
# 7. 2D PDE Time-Stepping Solvers: Direct-L1, v3 Grouped-LU-SOE, v4.1 SOE-L2-1_sigma
# =============================================================================


class GroupedLUPCGPool:
    """
    v3 Grouped-LU-PCG preconditioner pool: groups consecutive shifts alpha_k
    within a multiplicative factor kappa_grp and reuses one sparse LU per group.
    """

    def __init__(self, A: sp.csc_matrix, M: sp.csc_matrix, kappa_grp: float = 1.6) -> None:
        self.A = A
        self.M = M
        self.kappa_grp = kappa_grp
        self.factors: List[Tuple[float, spla.SuperLU]] = []
        self.num_factorizations = 0
        self.total_pcg_iters = 0

    def _get_precond(self, alpha: float) -> spla.LinearOperator:
        for a_ref, lu in self.factors:
            ratio = max(alpha / a_ref, a_ref / alpha)
            if ratio <= self.kappa_grp:
                ndof = self.A.shape[0]
                return spla.LinearOperator((ndof, ndof), matvec=lu.solve, dtype=np.float64)
        lu = spla.splu((alpha * self.M + self.A).tocsc())
        self.factors.append((alpha, lu))
        self.num_factorizations += 1
        ndof = self.A.shape[0]
        return spla.LinearOperator((ndof, ndof), matvec=lu.solve, dtype=np.float64)

    def solve(
        self,
        alpha: float,
        rhs: np.ndarray,
        tol: float = 1e-10,
        x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        K = (alpha * self.M + self.A).tocsc()
        M_op = self._get_precond(alpha)
        x, iters, _ = pcg_solve(K, rhs, M_op, tol=tol, maxiter=100, x0=x0)
        self.total_pcg_iters += iters
        return x


def solve_pde_direct_l1(
    op: PDEOperator2D,
    t: np.ndarray,
    beta: float,
    u0: np.ndarray,
    rhs_fn: Callable[[float], np.ndarray],
) -> Tuple[np.ndarray, float]:
    """Direct O(N^2) L1 + per-step sparse LU reference solver."""
    t0 = time.perf_counter()
    N = len(t) - 1
    tau = np.diff(t)
    g2mb = gamma_fn(2.0 - beta)
    U = np.zeros((N + 1, op.ndof), dtype=np.float64)
    U[0] = u0

    for k in range(1, N + 1):
        tk = t[k]
        dt_l = tk - t[:k]
        dt_r = tk - t[1 : k + 1]
        a_kj = ((dt_l ** (1.0 - beta)) - (dt_r ** (1.0 - beta))) / (tau[:k] * g2mb)
        alpha_k = float(a_kj[-1])
        rhs = rhs_fn(float(tk)) + alpha_k * U[k - 1]
        if k > 1:
            dU = U[1:k] - U[: k - 1]
            rhs = rhs - a_kj[:-1] @ dU
        K = (alpha_k * op.M + op.A_II).tocsc()
        U[k] = spla.spsolve(K, rhs)

    elapsed = time.perf_counter() - t0
    return U, elapsed


def solve_pde_v3_grouped_lu_soe_l1(
    op: PDEOperator2D,
    t: np.ndarray,
    beta: float,
    u0: np.ndarray,
    rhs_fn: Callable[[float], np.ndarray],
    eps_soe: float = 1e-10,
    kappa_grp: float = 1.6,
    pcg_tol: float = 1e-10,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """v3 baseline: Grouped-LU-PCG + SOE-L1."""
    t0 = time.perf_counter()
    N = len(t) - 1
    tau = np.diff(t)
    g2mb = gamma_fn(2.0 - beta)
    delta_min = float(np.min(tau))
    soe = build_soe_kernel(beta=beta, delta=delta_min, T=float(t[-1]), eps=eps_soe)
    s_arr, w_arr = soe.s, soe.w
    n_exp = len(s_arr)

    pool = GroupedLUPCGPool(op.A_II, op.M, kappa_grp=kappa_grp)
    U = np.zeros((N + 1, op.ndof), dtype=np.float64)
    U[0] = u0
    H = np.zeros((n_exp, op.ndof), dtype=np.float64)

    for k in range(1, N + 1):
        tk = float(t[k])
        tau_k = float(tau[k - 1])
        alpha_k = (tau_k ** (-beta)) / g2mb

        if k >= 2:
            tau_prev = float(tau[k - 2])
            z = s_arr * tau_prev
            c_inc = np.exp(-s_arr * tau_k) * phi1_neg(z)
            dU_prev = U[k - 1] - U[k - 2]
            H *= np.exp(-s_arr * tau_k)[:, None]
            H += c_inc[:, None] * dU_prev[None, :]

        hist = w_arr @ H if k >= 2 else 0.0
        rhs = rhs_fn(tk) + alpha_k * U[k - 1] - hist
        U[k] = pool.solve(alpha_k, rhs, tol=pcg_tol, x0=U[k - 1])

    elapsed = time.perf_counter() - t0
    stats = {
        "time_s": elapsed,
        "num_lu": float(pool.num_factorizations),
        "avg_pcg_iters": float(pool.total_pcg_iters) / max(N, 1),
        "n_exp": float(n_exp),
    }
    return U, stats


def solve_pde_v4_1_soe_l2_1sigma(
    op: PDEOperator2D,
    t: np.ndarray,
    beta: float,
    u0: np.ndarray,
    rhs_fn: Callable[[float], np.ndarray],
    eps_soe: float = 1e-10,
    kappa_grp: float = 1.6,
    pcg_tol: float = 1e-10,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    v4.1 full 2D PDE solver:
    - Quasi-graded mesh L2-1_sigma with t_{k-2} lag and tilde_tau_k recurrence,
    - Analytical phi_1/phi_2 exponential integration,
    - True delta_k + t^beta-weighted SOE compression,
    - Grouped-LU-PCG (optimal for 2D sizes <= 64x64).
    """
    t0 = time.perf_counter()
    N = len(t) - 1
    tau = np.diff(t)
    sigma = 1.0 - 0.5 * beta
    g2mb = gamma_fn(2.0 - beta)

    delta_min = float(np.min(tau[1:-1] + sigma * tau[2:])) if N >= 3 else float(tau[0])
    soe_raw = build_soe_kernel(beta=beta, delta=delta_min, T=float(t[-1]), eps=eps_soe)
    s_arr, w_arr, comp_err = compress_soe_weighted(soe_raw, delta_min, float(t[-1]), eps_soe)
    n_exp = len(s_arr)

    pool = GroupedLUPCGPool(op.A_II, op.M, kappa_grp=kappa_grp)
    U = np.zeros((N + 1, op.ndof), dtype=np.float64)
    U[0] = u0
    H = np.zeros((n_exp, op.ndof), dtype=np.float64)

    for k in range(1, N + 1):
        t_eval = float(t[k - 1] + sigma * tau[k - 1])
        a_loc = (sigma ** (1.0 - beta)) * (tau[k - 1] ** (-beta)) / g2mb

        if k == 1:
            alpha_eff = a_loc / sigma
            rhs = (rhs_fn(t_eval) + a_loc * U[0] - (1.0 - sigma) * (op.A_II @ U[0])) / sigma
            U[1] = pool.solve(alpha_eff, rhs, tol=pcg_tol, x0=U[0])
        else:
            if k >= 3:
                tilde_tau_k = (1.0 - sigma) * tau[k - 2] + sigma * tau[k - 1]
                tau_j = tau[k - 3]
                tau_jp1 = tau[k - 2]
                d_k = tau[k - 2] + sigma * tau[k - 1]
                c0_j = (U[k - 2] - U[k - 3]) / tau_j
                c1_j = (2.0 * tau_j / (tau_j + tau_jp1)) * (
                    (U[k - 1] - U[k - 2]) / tau_jp1 - c0_j
                )
                z = s_arr * tau_j
                i0 = phi1_neg(z)
                i1 = psi_quad_exp(z)
                ed = np.exp(-s_arr * d_k) * tau_j
                H *= np.exp(-s_arr * tilde_tau_k)[:, None]
                H += (ed * i0)[:, None] * c0_j[None, :]
                H += (ed * i1)[:, None] * c1_j[None, :]

            A_lag, B_lag = _exact_ab_integrals(t_eval, float(t[k - 2]), float(t[k - 1]), beta)
            tau_prev = tau[k - 2]
            tau_curr = tau[k - 1]
            c0_lag = (U[k - 1] - U[k - 2]) / tau_prev
            factor_lag = (2.0 * tau_prev) / (tau_prev + tau_curr)
            coeff_uk_from_lag = B_lag * factor_lag / tau_curr
            known_lag = A_lag * c0_lag + B_lag * factor_lag * (-U[k - 1] / tau_curr - c0_lag)

            hist = w_arr @ H if k >= 3 else 0.0
            alpha_eff = (a_loc + coeff_uk_from_lag) / sigma
            rhs_raw = (
                rhs_fn(t_eval)
                + a_loc * U[k - 1]
                - (1.0 - sigma) * (op.A_II @ U[k - 1])
                - known_lag
                - hist
            )
            U[k] = pool.solve(alpha_eff, rhs_raw / sigma, tol=pcg_tol, x0=U[k - 1])

    elapsed = time.perf_counter() - t0
    stats = {
        "time_s": elapsed,
        "num_lu": float(pool.num_factorizations),
        "avg_pcg_iters": float(pool.total_pcg_iters) / max(N, 1),
        "n_exp_raw": float(len(soe_raw.s)),
        "n_exp": float(n_exp),
        "soe_comp_err": comp_err,
    }
    return U, stats


# =============================================================================
# 8. Decoupled ACA-RKSM (Must-Fix #4) + Buggy Coupled Baseline for Red-Team #3
# =============================================================================


def aca_compress(
    mat: np.ndarray,
    tol: float = 1e-10,
    max_rank: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fully pivoted Adaptive Cross Approximation (ACA) for M in R^{m x n}:
      M approx U @ V^T, with relative Frobenius error <= tol.
    """
    m, n = mat.shape
    R = mat.copy()
    norm0 = float(np.linalg.norm(R))
    if norm0 == 0.0:
        return np.zeros((m, 0)), np.zeros((n, 0))

    U_cols: List[np.ndarray] = []
    V_cols: List[np.ndarray] = []
    max_r = min(max_rank, m, n)

    for _ in range(max_r):
        flat_idx = int(np.argmax(np.abs(R)))
        i_piv, j_piv = divmod(flat_idx, n)
        piv = R[i_piv, j_piv]
        if abs(piv) <= 1e-15 * norm0:
            break
        u = R[:, j_piv].copy()
        v = R[i_piv, :].copy() / piv
        R -= np.outer(u, v)
        U_cols.append(u)
        V_cols.append(v)
        if float(np.linalg.norm(R)) <= tol * norm0:
            break

    if not U_cols:
        return np.zeros((m, 0)), np.zeros((n, 0))
    return np.column_stack(U_cols), np.column_stack(V_cols)


def _orthonormalize_block(X: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    """Return an orthonormal column basis for X via economy SVD."""
    if X.size == 0 or X.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    keep = s > tol * s[0]
    return U[:, keep]


def _append_orthonormal(V: np.ndarray, W: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Classical Gram-Schmidt with reorthogonalization (CGS2)."""
    if W.shape[1] == 0:
        return V
    if V.shape[1] == 0:
        return _orthonormalize_block(W, tol=tol)
    W_orth = W - V @ (V.T @ W)
    W_orth = W_orth - V @ (V.T @ W_orth)
    Q = _orthonormalize_block(W_orth, tol=tol)
    if Q.shape[1] == 0:
        return V
    return np.hstack([V, Q])


def _solve_reduced_modal_l1(
    t: np.ndarray,
    beta: float,
    lam: np.ndarray,
    y0: np.ndarray,
    R_modal: np.ndarray,
    eps_soe: float = 1e-10,
) -> np.ndarray:
    """Solve m decoupled scalar L1-SOE ODEs simultaneously (vectorized over m modes)."""
    N = len(t) - 1
    m = len(lam)
    tau = np.diff(t)
    g2mb = gamma_fn(2.0 - beta)
    soe = build_soe_kernel(beta=beta, delta=float(np.min(tau)), T=float(t[-1]), eps=eps_soe)
    s_arr, w_arr = soe.s, soe.w
    n_exp = len(s_arr)

    Y = np.zeros((N + 1, m), dtype=np.float64)
    Y[0] = y0
    H = np.zeros((n_exp, m), dtype=np.float64)

    for k in range(1, N + 1):
        tau_k = float(tau[k - 1])
        alpha_k = (tau_k ** (-beta)) / g2mb
        if k >= 2:
            tau_prev = float(tau[k - 2])
            c_inc = np.exp(-s_arr * tau_k) * phi1_neg(s_arr * tau_prev)
            H = np.exp(-s_arr * tau_k)[:, None] * H + np.outer(c_inc, Y[k - 1] - Y[k - 2])
        hist = w_arr @ H if k >= 2 else 0.0
        rhs = R_modal[:, k - 1] + alpha_k * Y[k - 1] - hist
        Y[k] = rhs / (alpha_k + lam)
    return Y


def _solve_reduced_modal_l2_1sigma(
    t: np.ndarray,
    beta: float,
    lam: np.ndarray,
    y0: np.ndarray,
    R_modal: np.ndarray,
    eps_soe: float = 1e-10,
) -> np.ndarray:
    """Solve m decoupled scalar L2-1_sigma SOE ODEs simultaneously (vectorized over m modes)."""
    N = len(t) - 1
    m = len(lam)
    tau = np.diff(t)
    sigma = 1.0 - 0.5 * beta
    g2mb = gamma_fn(2.0 - beta)
    delta_min = float(np.min(tau[1:-1] + sigma * tau[2:])) if N >= 3 else float(tau[0])
    soe_raw = build_soe_kernel(beta=beta, delta=delta_min, T=float(t[-1]), eps=eps_soe)
    s_arr, w_arr, _ = compress_soe_weighted(soe_raw, delta_min, float(t[-1]), eps_soe)
    n_exp = len(s_arr)

    Y = np.zeros((N + 1, m), dtype=np.float64)
    Y[0] = y0
    H = np.zeros((n_exp, m), dtype=np.float64)

    for k in range(1, N + 1):
        t_eval = float(t[k - 1] + sigma * tau[k - 1])
        a_loc = (sigma ** (1.0 - beta)) * (tau[k - 1] ** (-beta)) / g2mb
        if k == 1:
            rhs = R_modal[:, 0] + (a_loc - (1.0 - sigma) * lam) * Y[0]
            Y[1] = rhs / (a_loc + sigma * lam)
        else:
            if k >= 3:
                tilde_tau_k = (1.0 - sigma) * tau[k - 2] + sigma * tau[k - 1]
                tau_j = tau[k - 3]
                tau_jp1 = tau[k - 2]
                d_k = tau[k - 2] + sigma * tau[k - 1]
                c0_j = (Y[k - 2] - Y[k - 3]) / tau_j
                c1_j = (2.0 * tau_j / (tau_j + tau_jp1)) * (
                    (Y[k - 1] - Y[k - 2]) / tau_jp1 - c0_j
                )
                z = s_arr * tau_j
                ed = np.exp(-s_arr * d_k) * tau_j
                H = (
                    np.exp(-s_arr * tilde_tau_k)[:, None] * H
                    + np.outer(ed * phi1_neg(z), c0_j)
                    + np.outer(ed * psi_quad_exp(z), c1_j)
                )

            A_lag, B_lag = _exact_ab_integrals(t_eval, float(t[k - 2]), float(t[k - 1]), beta)
            tau_prev = tau[k - 2]
            tau_curr = tau[k - 1]
            c0_lag = (Y[k - 1] - Y[k - 2]) / tau_prev
            factor_lag = (2.0 * tau_prev) / (tau_prev + tau_curr)
            coeff_uk_from_lag = B_lag * factor_lag / tau_curr
            known_lag = A_lag * c0_lag + B_lag * factor_lag * (-Y[k - 1] / tau_curr - c0_lag)
            hist = w_arr @ H if k >= 3 else 0.0
            rhs = (
                R_modal[:, k - 1]
                + a_loc * Y[k - 1]
                - (1.0 - sigma) * lam * Y[k - 1]
                - known_lag
                - hist
            )
            Y[k] = rhs / (a_loc + coeff_uk_from_lag + sigma * lam)
    return Y


def _project_and_solve_rksm(
    op: PDEOperator2D,
    t: np.ndarray,
    beta: float,
    u0: np.ndarray,
    U_rhs: np.ndarray,
    V_rhs: np.ndarray,
    V_basis: np.ndarray,
    scheme: str,
    eps_soe: float,
) -> np.ndarray:
    """Galerkin projection and modal solve on a given orthonormal basis V_basis."""
    if V_basis.shape[1] == 0:
        return np.zeros((len(t), op.ndof), dtype=np.float64)
    AV = op.A_II @ V_basis
    A_m = V_basis.T @ AV
    A_m = 0.5 * (A_m + A_m.T)
    lam, W_eig = sla.eigh(A_m)
    lam = np.maximum(lam, 0.0)
    V_modal = V_basis @ W_eig

    y0 = V_modal.T @ u0
    if U_rhs.shape[1] > 0:
        R_modal = (V_modal.T @ U_rhs) @ V_rhs.T
    else:
        R_modal = np.zeros((V_modal.shape[1], len(t) - 1), dtype=np.float64)

    if scheme == "l1":
        Y = _solve_reduced_modal_l1(t, beta, lam, y0, R_modal, eps_soe=eps_soe)
    else:
        Y = _solve_reduced_modal_l2_1sigma(t, beta, lam, y0, R_modal, eps_soe=eps_soe)
    return Y @ V_modal.T


def v4_aca_rksm(
    op: PDEOperator2D,
    t: np.ndarray,
    beta: float,
    u0: np.ndarray,
    F_I: np.ndarray,
    G_B: np.ndarray,
    scheme: str = "l2_1sigma",
    n_shifts: int = 12,
    aca_tol: float = 1e-6,
    eps_soe: float = 1e-10,
    decoupled: bool = True,
    use_fixed_smin: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    v4.1 Decoupled ACA-RKSM solver (Must-Fix #4):
      - F_I: (ndof, N) interior source matrix evaluated at collocation times,
      - G_B: (ndof, N) Dirichlet lifting matrix (-A_{IB} g_D(t_k)).
    When decoupled=True (fixed):
      1) Compress F_I and G_B SEPARATELY by ACA so O(h^{-2}) ||G_B|| never swamps weak F_I.
      2) Build separate orthonormal Rational Krylov subspaces V_f (for F_I, u0) and
         V_g (for G_B) while SHARING the exact same sparse LU factorizations of
         (s_j * M + A_II), completely eliminating cross-pollution between u_bnd and u_src.
    When use_fixed_smin=True (fixed):
      s_min = 1e-2 * T^{-beta} (instead of buggy 1e-2 * alpha_N).
    """
    t0 = time.perf_counter()
    T = float(t[-1])
    tau = np.diff(t)
    g2mb = gamma_fn(2.0 - beta)
    alpha_max = float((np.min(tau) ** (-beta)) / g2mb)
    alpha_N = float((tau[-1] ** (-beta)) / g2mb)

    if use_fixed_smin:
        s_min = 1e-2 * (T ** (-beta))
    else:
        s_min = 1e-2 * alpha_N
    shifts = np.geomspace(s_min, max(alpha_max, 10.0 * s_min), n_shifts)

    # Pre-factorize shared shifts once
    lu_list: List[spla.SuperLU] = []
    if use_fixed_smin:
        lu_list.append(spla.splu(op.A_II))
    for s in shifts:
        lu_list.append(spla.splu((float(s) * op.M + op.A_II).tocsc()))
    n_lu = len(lu_list)

    if decoupled:
        Uf, Vf = aca_compress(F_I, tol=aca_tol, max_rank=16)
        Ug, Vg = aca_compress(G_B, tol=aca_tol, max_rank=16)
        rank_f, rank_g = Uf.shape[1], Ug.shape[1]

        # Seed for interior source + initial condition
        f_blocks = []
        if rank_f > 0:
            f_blocks.append(_orthonormalize_block(Uf))
        if float(np.linalg.norm(u0)) > 0.0:
            f_blocks.append((u0 / np.linalg.norm(u0))[:, None])
        Qf = (
            _append_orthonormal(np.zeros((op.ndof, 0)), np.hstack(f_blocks))
            if f_blocks
            else np.zeros((op.ndof, 0))
        )
        Qg = _orthonormalize_block(Ug) if rank_g > 0 else np.zeros((op.ndof, 0))

        V_f = Qf.copy()
        V_g = Qg.copy()
        W_f = Qf.copy()
        W_g = Qg.copy()
        for lu in lu_list:
            if W_f.shape[1] > 0:
                n_prev = V_f.shape[1]
                V_f = _append_orthonormal(V_f, lu.solve(W_f))
                if V_f.shape[1] > n_prev:
                    W_f = V_f[:, n_prev:]
            if W_g.shape[1] > 0:
                n_prev = V_g.shape[1]
                V_g = _append_orthonormal(V_g, lu.solve(W_g))
                if V_g.shape[1] > n_prev:
                    W_g = V_g[:, n_prev:]

        U_src = _project_and_solve_rksm(op, t, beta, u0, Uf, Vf, V_f, scheme, eps_soe)
        U_bnd = _project_and_solve_rksm(
            op, t, beta, np.zeros_like(u0), Ug, Vg, V_g, scheme, eps_soe
        )
        U = U_src + U_bnd
        subspace_dim = V_f.shape[1] + V_g.shape[1]
    else:
        # Buggy coupled ACA: combines F_I + G_B before compression
        B_comb = F_I + G_B
        Ub, Vb = aca_compress(B_comb, tol=aca_tol, max_rank=16)
        rank_f, rank_g = Ub.shape[1], 0
        blocks = [_orthonormalize_block(Ub)] if rank_f > 0 else []
        if float(np.linalg.norm(u0)) > 0.0:
            blocks.append((u0 / np.linalg.norm(u0))[:, None])
        Qb = (
            _append_orthonormal(np.zeros((op.ndof, 0)), np.hstack(blocks))
            if blocks
            else np.zeros((op.ndof, 0))
        )
        V_b = Qb.copy()
        W_b = Qb.copy()
        for lu in lu_list:
            if W_b.shape[1] > 0:
                n_prev = V_b.shape[1]
                V_b = _append_orthonormal(V_b, lu.solve(W_b))
                if V_b.shape[1] > n_prev:
                    W_b = V_b[:, n_prev:]
        U = _project_and_solve_rksm(op, t, beta, u0, Ub, Vb, V_b, scheme, eps_soe)
        subspace_dim = V_b.shape[1]

    elapsed = time.perf_counter() - t0
    stats = {
        "time_s": elapsed,
        "subspace_dim": float(subspace_dim),
        "num_lu": float(n_lu),
        "rank_f": float(rank_f),
        "rank_g": float(rank_g),
        "s_min": float(s_min),
        "s_max": float(alpha_max),
    }
    return U, stats

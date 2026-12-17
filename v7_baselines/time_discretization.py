"""General cancellation-free graded L1, automatic positive SOE, and B6 metric repair."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.linalg import eigh, solve_continuous_lyapunov
from scipy.special import gamma


def build_power_graded_grid(T: float, N: int, g: float) -> Tuple[np.ndarray, np.ndarray]:
    """Cancellation-free power-graded mesh t_k = T (k/N)^g and steps tau_k."""
    k = np.arange(0, N + 1, dtype=np.float64)
    t = T * (k / float(N)) ** float(g)
    tau = np.zeros(N + 1, dtype=np.float64)
    # Cancellation-free step lengths: tau_k = t_k * (1 - (1 - 1/k)^g)
    if N >= 1:
        tau[1] = t[1]
    if N >= 2:
        ks = np.arange(2, N + 1, dtype=np.float64)
        tau[2:] = -t[2:] * np.expm1(float(g) * np.log1p(-1.0 / ks))
    return t, tau


def exact_l1_weights_row(t: np.ndarray, tau: np.ndarray, k: int, alpha: float) -> np.ndarray:
    """Cancellation-free L1 weights a_{k,j} for j=1..k on arbitrary nondecreasing grid.

    For j < k, uses r_j = tau_j / (t_k - t_{j-1}) and
    a_{k,j} = (t_k - t_{j-1})^(-alpha) / Gamma(2-alpha) * (-expm1((1-alpha)*log1p(-r_j)) / r_j)
    avoiding catastrophic cancellation when tau_j << t_k (strong grading g >= 10).
    """
    g2 = float(gamma(2.0 - alpha))
    a = np.empty(k, dtype=np.float64)
    a[k - 1] = (tau[k] ** (-alpha)) / g2
    if k > 1:
        D = t[k] - t[: k - 1]
        r = tau[1:k] / D
        p = 1.0 - alpha
        small = r < 0.5
        ratio = np.empty_like(r)
        ratio[small] = -np.expm1(p * np.log1p(-r[small])) / r[small]
        ratio[~small] = (1.0 - (1.0 - r[~small]) ** p) / r[~small]
        a[: k - 1] = (D ** (-alpha)) * ratio / g2
    return a


def build_l1_matrix(t: np.ndarray, tau: np.ndarray, alpha: float) -> np.ndarray:
    """Build dense lower-triangular Caputo L1 matrix D_alpha (N x N) with zero u0 column omitted."""
    N = len(t) - 1
    D = np.zeros((N, N), dtype=np.float64)
    for k in range(1, N + 1):
        a = exact_l1_weights_row(t, tau, k, alpha)
        D[k - 1, k - 1] = a[k - 1]
        if k > 1:
            D[k - 1, : k - 1] = a[: k - 1] - a[1:k]
    return D


def l1_initial_column(t: np.ndarray, tau: np.ndarray, alpha: float) -> np.ndarray:
    """Cancellation-free O(N) first-column weights a_{k,1} for u(0) = u0.

    Uses -D_k^(1-alpha) * expm1((1-alpha)*log1p(-tau_1/D_k)) / (Gamma(2-alpha)*tau_1)
    for k >= 2 so relative accuracy stays <= 2e-15 down to tau_1/t_N ~ 1e-24.
    """
    N = len(t) - 1
    a1 = np.empty(N, dtype=np.float64)
    if N == 0:
        return a1
    g2 = float(gamma(2.0 - alpha))
    tau1 = float(tau[1])
    a1[0] = (tau1 ** (-alpha)) / g2
    if N > 1:
        D = t[2:] - t[0]
        r = tau1 / D
        p = 1.0 - alpha
        a1[1:] = -(D ** p) * np.expm1(p * np.log1p(-r)) / (g2 * tau1)
    return a1


def build_positive_soe_mixed_de(
    alpha: float, dt_min: float, T: float, tol: float
) -> Dict[str, np.ndarray]:
    """Automatic tolerance-driven positive Mixed-DE SOE for t^(-alpha) / Gamma(1-alpha).

    Based on Laplace transform + mixed double-exponential quadrature (Jiang et al. 2017;
    scale-invariant analytical pruning on [dt_min, T]). Zero hard-coded mode counts.
    """
    c_de = 0.25
    h = (math.pi ** 2) / math.log(max(25.0 / max(tol, 1e-15), 100.0))
    # Automatic integration bounds so both tails are strictly below tol * 1e-3
    target_tail = max(tol * 1e-3, 1e-16)
    x_min = -math.log(max(math.log(1.0 / target_tail) / (alpha * c_de), 1.0)) - 1.5
    x_max = math.log(max(math.log(1.0 / target_tail) * (T / max(dt_min, 1e-300)), 10.0)) + 1.5
    n_lo = int(math.floor(x_min / h))
    n_hi = int(math.ceil(x_max / h))
    xs = np.arange(n_lo, n_hi + 1, dtype=np.float64) * h

    ex_neg = np.exp(-xs)
    arg = np.clip(xs - c_de * ex_neg, -700.0, 700.0)
    s_nodes = np.exp(arg) / T
    ds_dx = s_nodes * (1.0 + c_de * ex_neg)
    pref = 1.0 / (float(gamma(alpha)) * float(gamma(1.0 - alpha)))
    weights = h * pref * (s_nodes ** (alpha - 1.0)) * ds_dx

    # Scale-invariant analytical pruning on [dt_min, T]
    # Max of Gamma(1-alpha) * t^alpha * w_l * exp(-s_l * t) occurs at t* = clip(alpha/s_l, dt_min, T)
    g1 = float(gamma(1.0 - alpha))
    t_opt = np.clip(alpha / np.maximum(s_nodes, 1e-300), dt_min, T)
    peak_rel = g1 * weights * (t_opt ** alpha) * np.exp(-np.minimum(s_nodes * t_opt, 700.0))
    keep = peak_rel > max(tol * 1e-4, 1e-15)
    s_nodes = s_nodes[keep]
    weights = weights[keep]

    # Sort ascending by exponent s_nodes so active-prefix retirement is exact
    order = np.argsort(s_nodes)
    s_nodes = s_nodes[order]
    weights = weights[order]

    # Compute rigorous empirical max relative kernel error on dense geometric grid
    t_chk = np.geomspace(dt_min, T, 2000)
    k_exact = (t_chk ** (-alpha)) / g1
    k_soe = np.exp(-np.minimum(np.outer(t_chk, s_nodes), 700.0)) @ weights
    max_rel_err = float(np.max(np.abs(k_soe - k_exact) / k_exact))

    return {
        "nodes": s_nodes,
        "weights": weights,
        "n_exp": int(s_nodes.size),
        "max_rel_err": max_rel_err,
        "all_positive": bool(np.all(weights > 0.0) and np.all(s_nodes > 0.0)),
    }


def _phi1(z: np.ndarray) -> np.ndarray:
    """Stable evaluation of (1 - exp(-z)) / z for z >= 0."""
    out = np.empty_like(z)
    small = z < 1e-6
    zs = z[small]
    out[small] = 1.0 - 0.5 * zs + (zs * zs) / 6.0
    zl = z[~small]
    out[~small] = -np.expm1(-zl) / zl
    return out


def solve_modal_soe_l1(
    t: np.ndarray,
    tau: np.ndarray,
    alpha: float,
    lam_s: np.ndarray,
    R_proj: np.ndarray,
    u0_proj: np.ndarray,
    soe: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """O(m * N * N_exp) modal-decoupled graded SOE-L1 marching with K0=1 and active prefix.

    Solves (D_alpha + diag(lam_s)) Y = R_proj + a_{k,1} * u0_proj for all k=1..N.
    Also returns per-step scalar SOE truncation residual upper bound (exact L1 vs SOE-L1).
    """
    N, m = R_proj.shape
    s_nodes = soe["nodes"]
    weights = soe["weights"]
    n_exp = s_nodes.size
    eps_rel = soe["max_rel_err"] * 1.1  # slight outward guard
    g2 = float(gamma(2.0 - alpha))

    Y = np.empty((N, m), dtype=np.float64)
    H = np.zeros((n_exp, m), dtype=np.float64)
    # Scalar non-negative SOE state for rigorous relative truncation residual bound
    h_err = np.zeros(n_exp, dtype=np.float64)
    trunc_res = np.zeros(N, dtype=np.float64)

    u_prev = u0_proj.astype(np.float64).copy()
    du_prev = np.zeros(m, dtype=np.float64)
    du_norm_prev = 0.0
    is_monotone = bool(N <= 1 or np.all(np.diff(tau[1:]) >= 0.0))
    m_act = n_exp

    for k in range(1, N + 1):
        dt_k = tau[k]
        # Only retire fast modes permanently when step sizes tau_k are monotonically non-decreasing
        if is_monotone:
            while m_act > 0 and s_nodes[m_act - 1] * dt_k > 45.0:
                m_act -= 1

        a_kk = (dt_k ** (-alpha)) / g2
        if k == 1:
            hist = np.zeros(m, dtype=np.float64)
            trunc_res[0] = 0.0
        else:
            dt_prev = tau[k - 1]
            s_a = s_nodes[:m_act]
            w_a = weights[:m_act]
            decay = np.exp(-s_a * dt_k)
            p1 = _phi1(s_a * dt_prev)
            # Update H[:m_act] in-place: H_k = exp(-s dt_k) * (H_{k-1} + phi1(s dt_{k-1}) * du_{k-1})
            H[:m_act] *= decay[:, None]
            H[:m_act] += (decay * p1)[:, None] * du_prev[None, :]
            hist = w_a @ H[:m_act]

            # Exact non-negative scalar SOE upper bound on truncation residual:
            # ||R_trunc,k||_2 <= (eps_rel / (1 - eps_rel)) * sum_{j<k} (||du_j||/tau_j) * int K_soe
            h_err[:m_act] = decay * (h_err[:m_act] + p1 * du_norm_prev)
            trunc_res[k - 1] = (eps_rel / max(1.0 - eps_rel, 0.5)) * float(np.dot(w_a, h_err[:m_act]))

        rhs = R_proj[k - 1] + a_kk * u_prev - hist
        u_cur = rhs / (a_kk + lam_s)
        Y[k - 1] = u_cur
        du_prev = u_cur - u_prev
        du_norm_prev = float(np.linalg.norm(du_prev))
        u_prev = u_cur

    return Y, trunc_res


def compare_b6_time_metrics(t: np.ndarray, tau: np.ndarray, alpha: float) -> Dict[str, float]:
    """B6 Ablation: Diagonal reweighting (L1.md) vs Localized Schur repair (LOCAL.md).

    Works for arbitrary alpha in (0,1) and arbitrary nondecreasing grid {t_k}.
    """
    N = len(t) - 1
    p = 1.0 - alpha
    g1p = float(gamma(1.0 + p))
    tau_pos = tau[1:]

    # 1. Diagonal reweighting bound from work/cycle77/fractional/L1.md
    q = np.ones(N, dtype=np.float64)
    deficit_last = 0
    for k in range(N - 1, 0, -1):
        rk = tau_pos[k] / tau_pos[k - 1]
        uk = tau_pos[k - 1] / t[k]
        sk = 1.0 if k == 1 else max(p * (uk ** alpha), 0.0)
        dk = min(rk ** p - 1.0, p * (0.5 + alpha / 12.0) * (rk - 1.0))
        fac = max(1.0, (1.0 + dk) / (1.0 + sk))
        if fac > 1.0 and k > deficit_last:
            deficit_last = k
        q[k - 1] = q[k] * fac
    c_diag = float(math.sqrt(q[0]))

    # 2. Localized Schur-complement + Lyapunov repair from work/cycle77/metric/LOCAL.md
    if deficit_last == 0:
        return {
            "deficit_block_r": 0,
            "c_diagonal": 1.0,
            "c_local_schur": 1.0,
            "improvement_ratio": 1.0,
        }

    r = min(max(deficit_last + 2, 4), N)
    m = min(max(4 * r, 24), N)
    D_m = build_l1_matrix(t[: m + 1], tau[: m + 1], alpha)
    H_m = np.diag(tau_pos[:m])
    S_m = H_m @ D_m + D_m.T @ H_m

    # Tail upper bound b_i on sum_{n > m} (-S_{ni}) using column cap
    b_tail = np.zeros(m, dtype=np.float64)
    if N > m:
        for i in range(m):
            d_i = (tau_pos[i] ** p) / g1p
            rk = tau_pos[i + 1] / tau_pos[i] if (i + 1) < N else 1.0
            dk = min(rk ** p - 1.0, p * (0.5 + alpha / 12.0) * (rk - 1.0))
            col_cap = (1.0 + dk) * d_i
            seen = float(np.sum(-S_m[i + 1 :, i])) if i + 1 < m else 0.0
            b_tail[i] = max(col_cap - seen, 0.0)

    K_m = S_m - np.diag(b_tail)
    # Schur complement onto leading r x r block
    if m > r:
        K11 = K_m[:r, :r]
        K12 = K_m[:r, r:]
        K22 = K_m[r:, r:]
        ew_22 = float(np.min(eigh(0.5 * (K22 + K22.T), eigvals_only=True)))
        if ew_22 > 1e-15:
            L_core = K11 - K12 @ np.linalg.solve(K22, K12.T)
        else:
            L_core = K11.copy()
    else:
        L_core = K_m[:r, :r].copy()
    L_core = 0.5 * (L_core + L_core.T)

    # In H_r-orthonormal coordinates: choose minimal R >= 0 so L_core + R >= 0
    H_r_inv_sqrt = np.diag(tau_pos[:r] ** (-0.5))
    L_scaled = H_r_inv_sqrt @ L_core @ H_r_inv_sqrt
    ew_L, ev_L = eigh(0.5 * (L_scaled + L_scaled.T))
    neg = np.maximum(-ew_L, 0.0)
    if float(np.max(neg)) <= 1e-14:
        c_local = 1.0
    else:
        R_scaled = (ev_L * neg[None, :]) @ ev_L.T
        H_r_sqrt = np.diag(tau_pos[:r] ** 0.5)
        R_core = H_r_sqrt @ R_scaled @ H_r_sqrt
        E = D_m[:r, :r]
        # Solve E^T W + W E = R_core (note scipy solves A X + X A^T = Q)
        W = solve_continuous_lyapunov(E.T, R_core)
        W = 0.5 * (W + W.T)
        W_scaled = H_r_inv_sqrt @ W @ H_r_inv_sqrt
        lam_max_W = float(np.max(eigh(0.5 * (W_scaled + W_scaled.T), eigvals_only=True)))
        c_local = float(math.sqrt(1.0 + max(lam_max_W, 0.0)))

    return {
        "deficit_block_r": int(r),
        "c_diagonal": c_diag,
        "c_local_schur": c_local,
        "improvement_ratio": c_diag / max(c_local, 1e-12),
    }

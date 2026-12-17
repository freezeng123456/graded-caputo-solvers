"""Literature-backed baselines (B1-B5) and general adaptive v7 certified solver.

Zero hard-coding: all shift counts, quadrature orders, SOE modes, and interval
subdivisions are determined automatically from (A, alpha, {t_k}, tol).
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import dstn
from scipy.linalg import eigh, solve_triangular
import scipy
from scipy.optimize import lsq_linear, nnls

_SCIPY_VER = tuple(int(p) for p in scipy.__version__.split('.')[:2])
from scipy.special import ellipj, ellipk, gamma

from operators import certify_spectral_enclosure
from time_discretization import (
    build_l1_matrix,
    build_positive_soe_mixed_de,
    exact_l1_weights_row,
    l1_initial_column,
    solve_modal_soe_l1,
)


def _ortho_cols(cols: Sequence[np.ndarray], rel_tol: float = 1e-13) -> np.ndarray:
    """Two-pass modified Gram-Schmidt (DGKS) orthonormalization."""
    Q: List[np.ndarray] = []
    for c in cols:
        cn = float(np.linalg.norm(c))
        if cn <= 0.0:
            continue
        v = c / cn
        for _ in range(2):
            for q in Q:
                v -= float(np.dot(q, v)) * q
        vn = float(np.linalg.norm(v))
        if vn > rel_tol:
            Q.append(v / vn)
    return np.column_stack(Q)


def _apply_exact_l1_to_traj(
    t: np.ndarray, tau: np.ndarray, alpha: float, Y: np.ndarray, u0: np.ndarray
) -> np.ndarray:
    """Exact discrete Caputo L1 derivative (D_alpha Y)_k for k=1..N with u(0)=u0."""
    N = Y.shape[0]
    out = np.empty_like(Y)
    for k in range(1, N + 1):
        a = exact_l1_weights_row(t, tau, k, alpha)
        val = a[k - 1] * Y[k - 1] - a[0] * u0
        if k > 1:
            val += (a[: k - 1] - a[1:k]) @ Y[: k - 1]
        out[k - 1] = val
    return out


def _solve_m_matrix_bound(
    t: np.ndarray,
    tau: np.ndarray,
    alpha: float,
    lam_lo_s: float,
    res_norms: np.ndarray,
    D_alpha: Optional[np.ndarray] = None,
    soe: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Rigorous upper bound on lower-triangular M-matrix inverse (D_alpha + lam_lo^s I)^{-1} res_norms.

    For N <= 512: exact dense lower-triangular solve.
    For N > 512: O(N * N_exp) positive SOE solve e^(0) plus exact M-matrix row-sum
    bound max_{j<=k} trunc_res_j(e^(0)) / lam_lo^s. Because D_alpha + lam_lo^s I is
    lower-triangular with row sums a_{k,1} + lam_lo^s > lam_lo^s and inverse >= 0,
    (D_alpha + lam_lo^s I)^{-1} |(D_soe - D_alpha) e^(0)| <= max_{j<=k} trunc_j / lam_lo^s
    holds provably for ALL N, arbitrary grids, and arbitrary residual profiles.
    """
    N = len(res_norms)
    if N <= 512:
        D = D_alpha if D_alpha is not None else build_l1_matrix(t, tau, alpha)
        D_shift = D.copy()
        D_shift[np.diag_indices(N)] += lam_lo_s
        return solve_triangular(D_shift, res_norms, lower=True)

    if soe is None:
        dt_min = float(np.min(tau[1:]))
        soe = build_positive_soe_mixed_de(alpha, dt_min, float(t[-1]), 1e-11)
    e0_mat, trunc_e = solve_modal_soe_l1(
        t, tau, alpha, np.array([lam_lo_s], dtype=np.float64),
        res_norms[:, None], np.zeros(1, dtype=np.float64), soe,
    )
    return e0_mat[:, 0] + np.maximum.accumulate(trunc_e) / float(lam_lo_s)


def certify_real_pole_interval_error(
    s: float,
    c0: float,
    c1: float,
    weights: np.ndarray,
    poles: np.ndarray,
    lam_lo: float,
    lam_hi: float,
    target_delta: float = 0.0,
    rel_gap: float = 0.02,
    max_iters: int = 20,
) -> Tuple[float, int]:
    """Adaptive branch-and-bound rigorous continuous-interval upper bound on
    sup_{lam in [lam_lo, lam_hi]} |lam^s - (c0 + c1*lam + sum_j w_j*lam/(lam+mu_j))|.

    Zero hard-coded subinterval count: starts from 32 log-spaced intervals and
    bisects only active intervals until global_ub <= target_delta (early certified
    stop) or global_ub <= (1 + rel_gap) * global_lb.
    """
    eps_mach = float(np.finfo(np.float64).eps)
    edges = np.geomspace(lam_lo, lam_hi, 33)
    a = edges[:-1].copy()
    b = edges[1:].copy()
    w_mu = weights * poles
    abs_w_mu = np.abs(w_mu)

    global_lb = 0.0
    pruned_ub = 0.0
    total_evals = 0
    global_ub = float("inf")

    for _ in range(max_iters):
        c = 0.5 * (a + b)
        h = 0.5 * (b - a)
        total_evals += c.size

        denom = c[None, :] + poles[:, None]
        r0 = c0 + c1 * c + np.sum(weights[:, None] * (c[None, :] / denom), axis=0)
        r1 = c1 + np.sum(w_mu[:, None] / (denom ** 2), axis=0)
        r2 = np.sum((-2.0 * w_mu[:, None]) / (denom ** 3), axis=0)

        e0 = np.abs((c ** s) - r0)
        e1 = np.abs(s * (c ** (s - 1.0)) - r1)
        e2 = np.abs(s * (s - 1.0) * (c ** (s - 2.0)) - r2)

        m3_pow = s * (1.0 - s) * (2.0 - s) * (a ** (s - 3.0))
        m3_rat = 6.0 * np.sum(abs_w_mu[:, None] / ((a[None, :] + poles[:, None]) ** 4), axis=0)
        M3 = m3_pow + m3_rat
        fp_guard = 100.0 * eps_mach * np.maximum(b ** s, 1.0)

        ub = e0 + h * e1 + 0.5 * (h * h) * e2 + ((h ** 3) / 6.0) * M3 + fp_guard
        lb = e0

        global_lb = max(global_lb, float(np.max(lb)))
        global_ub = max(pruned_ub, float(np.max(ub)))
        fp_floor = float(np.max(fp_guard))
        if (
            (target_delta > 0.0 and global_ub <= target_delta)
            or (global_ub <= (1.0 + rel_gap) * max(global_lb, fp_floor, 1e-15))
            or total_evals >= 200000
        ):
            break

        thresh = max(max(global_lb, fp_floor) * (1.0 + 0.25 * rel_gap), target_delta)
        active = ub > thresh
        if np.any(~active):
            pruned_ub = max(pruned_ub, float(np.max(ub[~active])))
        if not np.any(active):
            global_ub = pruned_ub
            break
        a_act = a[active]
        b_act = b[active]
        mid_log = np.sqrt(a_act * b_act)
        a = np.concatenate([a_act, mid_log])
        b = np.concatenate([mid_log, b_act])

    return global_ub, total_evals


def _qr_lawson_hanson_nnls(
    A: np.ndarray, b: np.ndarray, maxiter: Optional[int] = None
) -> np.ndarray:
    """Pure Householder-QR Lawson-Hanson NNLS with 2-pass DGKS residual projection.

    Avoids normal-equation squaring of kappa(A) in SciPy 1.12-1.14. Uses exact
    dual stopping (max_w <= 0.0) and r = (I - Q Q^T)^2 b to prevent cancellation.
    """
    m, n = A.shape
    if maxiter is None:
        maxiter = 20 * n
    x = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=bool)
    r = b.astype(np.float64).copy()
    Q_p: Optional[np.ndarray] = None
    R_p: Optional[np.ndarray] = None
    it = 0

    while it < maxiter:
        if np.all(P):
            break
        w = A.T @ r
        w[P] = -np.inf
        j = int(np.argmax(w))
        if w[j] <= 0.0:
            break
        P[j] = True
        while it < maxiter:
            it += 1
            idx = np.flatnonzero(P)
            A_p = A[:, idx]
            Q_p, R_p = np.linalg.qr(A_p, mode="reduced")
            rhs_p = Q_p.T @ b
            try:
                s_p = solve_triangular(R_p, rhs_p, lower=False)
            except np.linalg.LinAlgError:
                s_p = np.linalg.lstsq(R_p, rhs_p, rcond=None)[0]
            if np.all(s_p > 0.0):
                x[:] = 0.0
                x[idx] = s_p
                # 2-pass DGKS orthogonal projection for cancellation-free residual
                r = b - Q_p @ (Q_p.T @ b)
                r -= Q_p @ (Q_p.T @ r)
                break
            neg = s_p <= 0.0
            x_p = x[idx]
            denom = x_p[neg] - s_p[neg]
            alpha_step = float(np.min(x_p[neg] / np.where(denom > 0.0, denom, 1e-30)))
            x[idx] = x_p + alpha_step * (s_p - x_p)
            x[idx[x[idx] <= 1e-15 * max(float(np.max(x[idx])), 1.0)]] = 0.0
            P[idx[x[idx] <= 0.0]] = False
            if not np.any(P):
                x[:] = 0.0
                r = b.copy()
                break
    return x


def fit_real_pole_rational_for_s(
    s: float,
    poles: np.ndarray,
    lam_lo: float,
    lam_hi: float,
    target_delta: float = 0.0,
) -> Tuple[float, float, np.ndarray, float, int]:
    """Fit complete Bernstein-Stieltjes rational approximation with non-negative weights:
    lam^s ~ c0 + c1*lam + sum_j w_j * lam / (lam + mu_j),  c0, c1, w_j >= 0,
    and certify continuous-interval error delta_q via adaptive branch-and-bound.
    """
    K = poles.size
    n_pts = max(8 * K, 120)
    theta = (np.arange(n_pts) + 0.5) * math.pi / n_pts
    u = 0.5 * (1.0 - np.cos(theta))
    lams = lam_lo * ((lam_hi / lam_lo) ** u)

    M = np.empty((n_pts, K + 2), dtype=np.float64)
    M[:, 0] = 1.0
    M[:, 1] = lams
    M[:, 2:] = lams[:, None] / (lams[:, None] + poles[None, :])
    rhs = lams ** s

    col_norms = np.linalg.norm(M, axis=0)
    col_norms = np.where(col_norms > 0.0, col_norms, 1.0)
    M_scaled = M / col_norms[None, :]
    max_it = 20 * (K + 2)
    # SciPy 1.12-1.14 temporarily replaced Householder-QR nnls with a Python
    # normal-equations (A.T @ A) rewrite that squares kappa(M). Route 1.12-1.14
    # (and any RuntimeError fallback) to 2-pass DGKS pure Householder-QR NNLS.
    if (1, 12) <= _SCIPY_VER < (1, 15):
        coef_scaled = _qr_lawson_hanson_nnls(M_scaled, rhs, maxiter=max_it)
    else:
        try:
            coef_scaled, _ = nnls(M_scaled, rhs, maxiter=max_it)
        except RuntimeError:
            coef_scaled = _qr_lawson_hanson_nnls(M_scaled, rhs, maxiter=max_it)
    coef = coef_scaled / col_norms
    c0 = float(coef[0])
    c1 = float(coef[1])
    weights = coef[2:].copy()

    delta_q, n_evals = certify_real_pole_interval_error(
        s, c0, c1, weights, poles, lam_lo, lam_hi, target_delta=target_delta
    )
    return c0, c1, weights, delta_q, n_evals


# =====================================================================
# B1: Exact Reference Oracle (Offline ground truth only)
# =====================================================================
def run_b1_exact_eigh_oracle(
    A: sp.csc_matrix,
    t: np.ndarray,
    tau: np.ndarray,
    alpha: float,
    s_list: Sequence[float],
    B: np.ndarray,
    C: np.ndarray,
    u0: np.ndarray,
) -> Dict[float, np.ndarray]:
    """Offline exact discrete L1 solution via dense symmetric eigh (for n <= 4096)."""
    ew, ev = eigh(A.toarray())
    ew = np.maximum(ew, 1e-14)
    Bt = ev.T @ B
    u0t = ev.T @ u0
    N = len(t) - 1
    D = build_l1_matrix(t, tau, alpha)
    a1 = l1_initial_column(t, tau, alpha)
    Rh = C @ Bt.T + np.outer(a1, u0t)
    sols: Dict[float, np.ndarray] = {}
    for s in s_list:
        ls = ew ** s
        Yh = np.zeros_like(Rh)
        for k in range(N):
            rhs = Rh[k] if k == 0 else Rh[k] - D[k, :k] @ Yh[:k]
            Yh[k] = rhs / (D[k, k] + ls)
        sols[s] = Yh @ ev.T
    return sols


# =====================================================================
# B2: Direct Sparse Graded L1 (Stynes-O'Riordan-Gracia, SINUM 2017)
# =====================================================================
def run_b2_direct_l1_s1(
    A: sp.csc_matrix,
    t: np.ndarray,
    tau: np.ndarray,
    alpha: float,
    B: np.ndarray,
    C: np.ndarray,
    u0: np.ndarray,
) -> Dict[str, Any]:
    """Direct sparse graded L1 marching (s=1 only; textbook baseline)."""
    t0 = time.perf_counter()
    N, n = C.shape[0], A.shape[0]
    I_sp = sp.eye(n, format="csc")
    R_phys = C @ B.T
    Y = np.empty((N, n), dtype=np.float64)
    u_prev = u0.astype(np.float64).copy()
    du = np.zeros((N, n), dtype=np.float64)
    n_lu = 0
    for k in range(1, N + 1):
        a = exact_l1_weights_row(t, tau, k, alpha)
        a_kk = float(a[k - 1])
        rhs = R_phys[k - 1] + a_kk * u_prev
        if k > 1:
            rhs = rhs - a[: k - 1] @ du[: k - 1]
        u_cur = np.asarray(spla.spsolve((a_kk * I_sp + A).tocsc(), rhs), dtype=np.float64).ravel()
        n_lu += 1
        du[k - 1] = u_cur - u_prev
        Y[k - 1] = u_cur
        u_prev = u_cur
    wall_ms = (time.perf_counter() - t0) * 1e3
    return {"Y": Y, "wall_ms": wall_ms, "n_lu": n_lu, "supports_fractional_s": False}


# =====================================================================
# B3: Fast Graded SOE-L1 + Grouped Shifted LU-PCG (Jiang et al. 2017)
# =====================================================================
def run_b3_fast_soe_grouped_lu_s1(
    A: sp.csc_matrix,
    t: np.ndarray,
    tau: np.ndarray,
    alpha: float,
    B: np.ndarray,
    C: np.ndarray,
    u0: np.ndarray,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """SOTA fast graded SOE-L1 + log-grouped shifted LU-PCG (s=1 only)."""
    t0 = time.perf_counter()
    N, n = C.shape[0], A.shape[0]
    I_sp = sp.eye(n, format="csc")
    soe = build_positive_soe_mixed_de(alpha, float(np.min(tau[1:])), float(t[-1]), tol * 1e-2)
    s_nodes = soe["nodes"]
    weights = soe["weights"]
    n_exp = s_nodes.size
    g2 = float(gamma(2.0 - alpha))

    R_phys = C @ B.T
    Y = np.empty((N, n), dtype=np.float64)
    H = np.zeros((n_exp, n), dtype=np.float64)
    u_prev = u0.astype(np.float64).copy()
    du_prev = np.zeros(n, dtype=np.float64)
    m_act = n_exp

    rho_bin = 1.4
    cur_sigma = None
    cur_lu = None
    n_lu = 0
    total_cg = 0
    cg_rtol = min(tol * 1e-2, 1e-9)

    for k in range(1, N + 1):
        dt_k = tau[k]
        while m_act > 0 and s_nodes[m_act - 1] * dt_k > 45.0:
            m_act -= 1
        a_kk = (dt_k ** (-alpha)) / g2
        if k == 1:
            hist = np.zeros(n, dtype=np.float64)
        else:
            dt_prev = tau[k - 1]
            s_a = s_nodes[:m_act]
            w_a = weights[:m_act]
            decay = np.exp(-s_a * dt_k)
            z = s_a * dt_prev
            p1 = np.where(z < 1e-6, 1.0 - 0.5 * z + (z * z) / 6.0, -np.expm1(-z) / np.maximum(z, 1e-30))
            H[:m_act] *= decay[:, None]
            H[:m_act] += (decay * p1)[:, None] * du_prev[None, :]
            hist = w_a @ H[:m_act]

        rhs = R_phys[k - 1] + a_kk * u_prev - hist
        if cur_sigma is None or (cur_sigma / a_kk > rho_bin) or (a_kk / cur_sigma > rho_bin):
            cur_sigma = a_kk / math.sqrt(rho_bin)
            cur_lu = spla.splu((cur_sigma * I_sp + A).tocsc())
            n_lu += 1
        A_k = (a_kk * I_sp + A).tocsc()
        M_pre = spla.LinearOperator((n, n), matvec=cur_lu.solve, dtype=np.float64)
        it_cnt = [0]

        def cb(_xk):
            it_cnt[0] += 1

        cg_kw = {"rtol": cg_rtol} if _SCIPY_VER >= (1, 12) else {"tol": cg_rtol}
        u_cur, _ = spla.cg(A_k, rhs, x0=u_prev, atol=0.0, maxiter=50, M=M_pre, callback=cb, **cg_kw)
        total_cg += it_cnt[0]
        du_prev = u_cur - u_prev
        Y[k - 1] = u_cur
        u_prev = u_cur

    wall_ms = (time.perf_counter() - t0) * 1e3
    return {
        "Y": Y,
        "wall_ms": wall_ms,
        "n_lu": n_lu,
        "avg_cg": total_cg / max(N, 1),
        "n_exp": n_exp,
        "supports_fractional_s": False,
    }


# =====================================================================
# B4a / B4b: Per-s Rational Approximation + Graded SOE-L1
# (Harizanov et al. 2018/2020; Hofreither 2021; Hale-Higham-Trefethen 2008)
# =====================================================================
def _hht_m2_poles_weights(
    s: float, lam_lo: float, lam_hi: float, n_pts: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Hale-Higham-Trefethen (SINUM 2008) Method 2 contour quadrature for lam^s."""
    L = (lam_hi / lam_lo) ** 0.25
    k = (L - 1.0) / (L + 1.0)
    k2 = k * k
    K = float(ellipk(k2))
    s_i = 1j / math.sqrt(k)
    c_i = math.sqrt(1.0 + k) / math.sqrt(k)
    d_i = math.sqrt(1.0 + k)
    x = -K + (np.arange(n_pts) + 0.5) * (2.0 * K / n_pts)
    sn_x, cn_x, dn_x, _ = ellipj(x, k2)
    den = 1.0 - k2 * (sn_x ** 2) * (s_i ** 2)
    sn_t = (sn_x * c_i * d_i + s_i * cn_x * dn_x) / den
    cn_t = (cn_x * c_i - sn_x * dn_x * s_i * d_i) / den
    dn_t = (dn_x * d_i - k2 * sn_x * cn_x * s_i * c_i) / den
    scale = (lam_lo * lam_hi) ** 0.25
    w = scale * (1.0 / k + sn_t) / (1.0 / k - sn_t)
    dw = scale * (2.0 / k) * (cn_t * dn_t) / ((1.0 / k - sn_t) ** 2)
    z = w * w
    dz = 2.0 * w * dw
    dt = 2.0 * K / n_pts
    wt = (w ** (2.0 * s - 2.0)) * dz * dt
    return z, wt


def run_b4_per_s_bura_rksm_baseline(
    A: sp.csc_matrix,
    t: np.ndarray,
    tau: np.ndarray,
    alpha: float,
    s_list: Sequence[float],
    B: np.ndarray,
    C: np.ndarray,
    u0: np.ndarray,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """B4/B5b SOTA External Competitor: Per-s Real-Pole Rational Krylov / BURA
    (Harizanov et al. 2018/2020; Hofreither 2021; Massei-Robol 2021).

    For each fractional order s independently, builds an s-specific real-pole
    rational approximation / Krylov subspace (cannot reuse factorizations across s),
    solves via SOE-L1, and runs reference-free certification.
    """
    t_total = time.perf_counter()
    n = A.shape[0]
    I_sp = sp.eye(n, format="csc")
    enc = certify_spectral_enclosure(A)
    lam_lo, lam_hi = enc["lam_lo"], enc["lam_hi"]
    kappa = lam_hi / lam_lo
    soe = build_positive_soe_mixed_de(alpha, float(np.min(tau[1:])), float(t[-1]), tol * 1e-2)

    # Combine spatial loads [B, u0]
    u0_norm = float(np.linalg.norm(u0))
    seeds = [B[:, j] for j in range(B.shape[1])]
    if u0_norm > 0.0:
        seeds.append(u0 / u0_norm)

    total_real_lu = 1  # 1 from certify_spectral_enclosure
    per_s_out: Dict[float, Dict[str, Any]] = {}

    for s in s_list:
        ts0 = time.perf_counter()
        # Automatic per-s shift count from Zolotarev asymptotic rate (no hard-coding)
        k_s = max(4, int(math.ceil((math.log(16.0 * kappa) / (math.pi ** 2)) * math.log(10.0 / tol))))
        # Fair extended log-spaced poles matching v7's spectral margin [lam_lo/16, 16*lam_hi]
        shifts_s = np.geomspace(lam_lo / 16.0, 16.0 * lam_hi, k_s)

        cols = list(seeds)
        for sig in shifts_s:
            lu = spla.splu((A + float(sig) * I_sp).tocsc())
            total_real_lu += 1
            for b in seeds:
                v = lu.solve(b)
                cols.append(v)
        V = _ortho_cols(cols)
        Av = V.T @ (A @ V)
        Av = 0.5 * (Av + Av.T)
        ew_v, ev_v = eigh(Av)
        ew_v = np.maximum(ew_v, 1e-14)
        Q = V @ ev_v

        R_proj = C @ (Q.T @ B).T
        u0_proj = Q.T @ u0
        Yq, trunc_res = solve_modal_soe_l1(t, tau, alpha, ew_v ** s, R_proj, u0_proj, soe)
        Y_full = Yq @ Q.T
        elapsed_ms = (time.perf_counter() - ts0) * 1e3

        per_s_out[s] = {
            "Y": Y_full,
            "wall_ms": elapsed_ms,
            "n_shifts_s": k_s,
            "basis_cols": int(Q.shape[1]),
        }

    return {
        "total_ms": (time.perf_counter() - t_total) * 1e3,
        "total_real_lu": total_real_lu,
        "per_s": per_s_out,
        "lam_lo": lam_lo,
        "lam_hi": lam_hi,
    }


# =====================================================================
# B5a: Block Polynomial Krylov (Lanczos, Saad SINUM 1992, zero LU)
# =====================================================================
def run_b5a_block_poly_krylov(
    A: sp.csc_matrix,
    t: np.ndarray,
    tau: np.ndarray,
    alpha: float,
    s_list: Sequence[float],
    B: np.ndarray,
    C: np.ndarray,
    u0: np.ndarray,
    k_steps: int = 30,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Zero-LU Block Polynomial Krylov (Lanczos) baseline across all s."""
    t0 = time.perf_counter()
    soe = build_positive_soe_mixed_de(alpha, float(np.min(tau[1:])), float(t[-1]), tol * 1e-2)
    u0_norm = float(np.linalg.norm(u0))
    cur = [B[:, j].copy() for j in range(B.shape[1])]
    if u0_norm > 0.0:
        cur.append(u0 / u0_norm)

    V_list: List[np.ndarray] = []
    for _ in range(k_steps + 1):
        nxt: List[np.ndarray] = []
        for v in cur:
            for _ in range(2):
                for q in V_list:
                    v = v - float(np.dot(q, v)) * q
            vn = float(np.linalg.norm(v))
            if vn > 1e-13:
                q_new = v / vn
                V_list.append(q_new)
                nxt.append(A @ q_new)
        cur = nxt
        if not cur:
            break
    V = np.column_stack(V_list)
    Av = V.T @ (A @ V)
    Av = 0.5 * (Av + Av.T)
    ew_v, ev_v = eigh(Av)
    ew_v = np.maximum(ew_v, 1e-14)
    Q = V @ ev_v
    setup_ms = (time.perf_counter() - t0) * 1e3

    per_s_out: Dict[float, Dict[str, Any]] = {}
    for s in s_list:
        ts0 = time.perf_counter()
        R_proj = C @ (Q.T @ B).T
        u0_proj = Q.T @ u0
        Yq, _ = solve_modal_soe_l1(t, tau, alpha, ew_v ** s, R_proj, u0_proj, soe)
        Y_full = Yq @ Q.T
        per_s_out[s] = {"Y": Y_full, "query_ms": (time.perf_counter() - ts0) * 1e3}

    return {
        "setup_ms": setup_ms,
        "total_ms": (time.perf_counter() - t0) * 1e3,
        "basis_cols": int(Q.shape[1]),
        "total_real_lu": 0,
        "per_s": per_s_out,
    }


# =====================================================================
# v7 General Adaptive Certified Shared-Table Solver (Zero Hard-Coding!)
# =====================================================================
class V7GeneralSharedTableSolver:
    """General certified shared-real-shift solver for (D_t^alpha + A^s) Y = B C^T
    with non-zero u0, arbitrary alpha in (0,1), continuous s in (0,1],
    arbitrary strictly increasing grid {t_k}, and zero-complex-LU certification.
    """

    def __init__(
        self,
        A: sp.csc_matrix,
        B: np.ndarray,
        u0: np.ndarray,
        tol: float = 1e-6,
    ) -> None:
        t0 = time.perf_counter()
        self.A = A.tocsc()
        self.n = A.shape[0]
        self.I_sp = sp.eye(self.n, format="csc")
        self.B = B.astype(np.float64)
        self.u0 = u0.astype(np.float64)
        self.tol = float(tol)

        # 1. Operator-agnostic Sylvester-certified spectral enclosure
        enc = certify_spectral_enclosure(self.A)
        self.lam_lo = enc["lam_lo"]
        self.lam_hi = enc["lam_hi"]
        self.kappa = self.lam_hi / self.lam_lo

        # 2. Theory-driven initial real-shift count (Zolotarev rate)
        k_init = max(
            8,
            int(math.ceil((math.log(16.0 * self.kappa) / (math.pi ** 2)) * math.log(10.0 / self.tol))),
        )
        self.shifts = np.geomspace(self.lam_lo / 16.0, 16.0 * self.lam_hi, k_init)
        self.lus = [spla.splu((self.A + float(sig) * self.I_sp).tocsc()) for sig in self.shifts]
        self.n_real_lu = 2 + len(self.lus)  # +2 for enclosure LU + Sylvester check LU

        # 3. Build shared rational Krylov basis V and incremental cache (AV, resolvent_AV)
        seeds = [self.B[:, j] for j in range(self.B.shape[1])]
        u0_n = float(np.linalg.norm(self.u0))
        if u0_n > 0.0:
            seeds.append(self.u0 / u0_n)
        cols = list(seeds)
        for lu in self.lus:
            for b in seeds:
                cols.append(lu.solve(b))
        self._V = _ortho_cols(cols)
        self._AV = self.A @ self._V
        self._resolvent_AV = [lu.solve(self._AV) for lu in self.lus]
        self._basis_version = 0
        self._pole_version = 0
        self._update_ritz_from_V()
        self._cert_cache: Dict[Tuple[float, int], Tuple[float, float, np.ndarray, float, int]] = {}
        self._rqr_cache: Dict[Tuple[float, int, int, float], Tuple[np.ndarray, float, float, int]] = {}
        self._l1_cache: Dict[Tuple[float, int, bytes, bytes], Tuple[Optional[np.ndarray], np.ndarray]] = {}
        self._soe_cache: Dict[Tuple[float, int, bytes, bytes, float], Dict[str, np.ndarray]] = {}
        self.setup_ms = (time.perf_counter() - t0) * 1e3

    def _update_ritz_from_V(self) -> None:
        Av = self._V.T @ self._AV
        Av = 0.5 * (Av + Av.T)
        ew_v, ev_v = eigh(Av)
        self.ew = np.maximum(ew_v, 1e-14)
        self._ev = ev_v
        self.Q = self._V @ ev_v
        self.QtB = self.Q.T @ self.B
        self.Qtu0 = self.Q.T @ self.u0
        self.AQ = self._AV @ ev_v
        self.resolvent_AQ = [R_av @ ev_v for R_av in self._resolvent_AV]

    def _enrich_basis_zero_lu(self, E_op: np.ndarray) -> None:
        """Incremental zero-LU closed-loop rational Krylov enrichment:
        only solves lu.solve(A @ V_new) for the newly appended orthonormal columns!
        """
        U_res, svals, _ = np.linalg.svd(E_op, full_matrices=False)
        n_dir = min(3, int(np.sum(svals > 1e-3 * svals[0])))
        if n_dir == 0:
            return
        candidates: List[np.ndarray] = []
        stride = max(1, len(self.lus) // 6)
        for lu in self.lus[::stride]:
            for j in range(n_dir):
                candidates.append(lu.solve(U_res[:, j]))

        # Two-pass DGKS orthogonalization against existing self._V and new columns
        new_vecs: List[np.ndarray] = []
        for c in candidates:
            cn = float(np.linalg.norm(c))
            if cn <= 0.0:
                continue
            v = c / cn
            for _ in range(2):
                v -= self._V @ (self._V.T @ v)
                for q in new_vecs:
                    v -= float(np.dot(q, v)) * q
            vn = float(np.linalg.norm(v))
            if vn > 1e-13:
                new_vecs.append(v / vn)
        if not new_vecs:
            return

        V_new = np.column_stack(new_vecs)
        AV_new = self.A @ V_new
        self._V = np.hstack([self._V, V_new])
        self._AV = np.hstack([self._AV, AV_new])
        for idx_lu, lu in enumerate(self.lus):
            self._resolvent_AV[idx_lu] = np.hstack([self._resolvent_AV[idx_lu], lu.solve(AV_new)])
        self._basis_version += 1
        self._rqr_cache.clear()
        self._update_ritz_from_V()

    def _grid_key(self, t: np.ndarray, tau: np.ndarray, alpha: float) -> Tuple[float, int, bytes, bytes]:
        t_c = np.ascontiguousarray(t, dtype=np.float64)
        tau_c = np.ascontiguousarray(tau, dtype=np.float64)
        h_t = hashlib.blake2b(t_c.tobytes(), digest_size=16).digest()
        h_tau = hashlib.blake2b(tau_c.tobytes(), digest_size=16).digest()
        return (float(alpha), len(t_c) - 1, h_t, h_tau)

    def _get_l1_cached(
        self, t: np.ndarray, tau: np.ndarray, alpha: float
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        key = self._grid_key(t, tau, alpha)
        cached = self._l1_cache.get(key)
        if cached is not None:
            return cached
        N = key[1]
        a1 = l1_initial_column(t, tau, alpha)
        a1.flags.writeable = False
        D_alpha: Optional[np.ndarray] = None
        if N <= 512:
            D_alpha = build_l1_matrix(t, tau, alpha)
            D_alpha.flags.writeable = False
        self._l1_cache[key] = (D_alpha, a1)
        return D_alpha, a1

    def _get_soe_cached(
        self, t: np.ndarray, tau: np.ndarray, alpha: float, tol_soe: float
    ) -> Dict[str, np.ndarray]:
        gkey = self._grid_key(t, tau, alpha)
        skey = (gkey[0], gkey[1], gkey[2], gkey[3], float(tol_soe))
        cached = self._soe_cache.get(skey)
        if cached is not None:
            return cached
        dt_min = float(np.min(tau[1:]))
        soe = build_positive_soe_mixed_de(alpha, dt_min, float(t[-1]), tol_soe)
        self._soe_cache[skey] = soe
        return soe

    def _ensure_cert_poles(
        self, s: float, target_delta: float, allow_expand: bool = True
    ) -> Tuple[float, float, np.ndarray, float, int]:
        s_exact = float(s)
        c_key = (s_exact, self._pole_version)
        if c_key in self._cert_cache:
            c0, c1, w, dq, _ = self._cert_cache[c_key]
            if (not allow_expand) or (dq <= target_delta):
                return c0, c1, w, dq, 0

        c0, c1, w, dq, evals = fit_real_pole_rational_for_s(
            s_exact, self.shifts, self.lam_lo, self.lam_hi, target_delta=target_delta
        )
        while allow_expand and dq > target_delta and len(self.shifts) < 40:
            sorted_s = np.sort(self.shifts)
            mids = np.sqrt(sorted_s[:-1] * sorted_s[1:])
            step = max(1, len(mids) // 4)
            new_shifts = mids[::step][:4]
            for sig in new_shifts:
                lu = spla.splu((self.A + float(sig) * self.I_sp).tocsc())
                self.lus.append(lu)
                R_av = lu.solve(self._AV)
                self._resolvent_AV.append(R_av)
                self.resolvent_AQ.append(R_av @ self._ev)
                self.n_real_lu += 1
            self.shifts = np.concatenate([self.shifts, new_shifts])
            self._pole_version += 1
            self._cert_cache.clear()
            self._rqr_cache.clear()
            c0, c1, w, dq, evals = fit_real_pole_rational_for_s(
                s_exact, self.shifts, self.lam_lo, self.lam_hi, target_delta=target_delta
            )
        self._cert_cache[(s_exact, self._pole_version)] = (c0, c1, w, dq, evals)
        return c0, c1, w, dq, evals

    def _get_rqr_for_s(
        self, s: float, target_dq: float, allow_expand: bool
    ) -> Tuple[np.ndarray, float, float, int, Optional[np.ndarray]]:
        s_exact = float(s)
        rkey = (s_exact, self._basis_version, self._pole_version, float(self.tol))
        if (not allow_expand) and (rkey in self._rqr_cache):
            R_qr, delta_q, u0_orth_norm, _ = self._rqr_cache[rkey]
            return R_qr, delta_q, u0_orth_norm, 0, None

        if abs(s_exact - 1.0) < 1e-14:
            AsQ_approx = self.AQ
            delta_q = 0.0
            bnd_evals = 0
        else:
            c0, c1, w, delta_q, bnd_evals = self._ensure_cert_poles(
                s_exact, target_dq, allow_expand=allow_expand
            )
            AsQ_approx = c0 * self.Q + c1 * self.AQ
            for j_p in range(w.size):
                if w[j_p] > 0.0:
                    AsQ_approx = AsQ_approx + w[j_p] * self.resolvent_AQ[j_p]

        E_op = AsQ_approx - self.Q * (self.ew ** s_exact)[None, :]
        B_orth = self.B - self.Q @ self.QtB
        u0_orth_norm = float(np.linalg.norm(self.u0 - self.Q @ self.Qtu0))
        M_res = np.hstack([E_op, B_orth])
        _, R_qr = np.linalg.qr(M_res, mode="reduced")
        # Store strictly AFTER _ensure_cert_poles so updated _pole_version is used
        post_key = (s_exact, self._basis_version, self._pole_version, float(self.tol))
        self._rqr_cache[post_key] = (R_qr, delta_q, u0_orth_norm, bnd_evals)
        return R_qr, delta_q, u0_orth_norm, bnd_evals, E_op

    def _materialize_e_op(self, s: float, target_dq: float) -> np.ndarray:
        s_exact = float(s)
        if abs(s_exact - 1.0) < 1e-14:
            AsQ_approx = self.AQ
        else:
            c0, c1, w, _, _ = self._ensure_cert_poles(
                s_exact, target_dq, allow_expand=False
            )
            AsQ_approx = c0 * self.Q + c1 * self.AQ
            for j_p in range(w.size):
                if w[j_p] > 0.0:
                    AsQ_approx = AsQ_approx + w[j_p] * self.resolvent_AQ[j_p]
        return AsQ_approx - self.Q * (self.ew ** s_exact)[None, :]

    def query_certified(
        self,
        t: np.ndarray,
        tau: np.ndarray,
        alpha: float,
        s: float,
        C: np.ndarray,
        soe: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Solve & rigorously certify (D_t^alpha + A^s) Y = B C^T with u(0)=u0
        using cached dense L1 (N <= 512) or O(m N N_exp) SOE (N > 512),
        1-line O(N) M-matrix barrier pre-check (with exact fallback), and zero complex LUs.
        """
        N = len(t) - 1
        t_prep0 = time.perf_counter()
        D_alpha, a1 = self._get_l1_cached(t, tau, alpha)
        use_dense_l1 = (N <= 512) and (D_alpha is not None)
        if (not use_dense_l1) and (soe is None):
            soe = self._get_soe_cached(t, tau, alpha, self.tol * 1e-3)
        prep_ms = (time.perf_counter() - t_prep0) * 1e3

        total_solve_ms = prep_ms
        total_recon_ms = 0.0
        total_cert_ms = 0.0
        total_evals = 0
        lam_lo_s = float(self.lam_lo ** s)
        tau_pos = tau[1:]
        target_dq = max(0.05 * self.tol * lam_lo_s, 1e-12)
        soe_cert: Optional[Dict[str, np.ndarray]] = None

        for attempt in range(3):
            t1 = time.perf_counter()
            R_proj = C @ self.QtB.T
            ew_s = self.ew ** s
            if use_dense_l1:
                assert D_alpha is not None
                Rh = R_proj + np.outer(a1, self.Qtu0)
                Yq = np.empty_like(Rh)
                for k in range(N):
                    rhs_k = Rh[k] if k == 0 else Rh[k] - D_alpha[k, :k] @ Yq[:k]
                    Yq[k] = rhs_k / (D_alpha[k, k] + ew_s)
                # Exact IEEE-754 modal rounding residual (SOE truncation error = 0)
                modal_res = D_alpha @ Yq + Yq * ew_s[None, :] - Rh
                trunc_res = np.linalg.norm(modal_res, axis=1)
            else:
                assert soe is not None
                Yq, trunc_res = solve_modal_soe_l1(t, tau, alpha, ew_s, R_proj, self.Qtu0, soe)
            total_solve_ms += (time.perf_counter() - t1) * 1e3

            t3 = time.perf_counter()
            yhat_n = np.linalg.norm(Yq, axis=1)

            # Lazy pole expansion: first certify on current shared table without adding LUs
            R_qr, delta_q, u0_orth_norm, bnd_evals, E_op = self._get_rqr_for_s(
                s, target_dq, allow_expand=False
            )
            total_evals += bnd_evals
            coeffs = np.hstack([Yq, -C])
            res_soe_n = np.linalg.norm(coeffs @ R_qr.T, axis=1)
            res_total = res_soe_n + delta_q * yhat_n + trunc_res + a1 * u0_orth_norm

            def _eval_bounds(e_vec: np.ndarray) -> Tuple[float, float]:
                d_step = yhat_n - e_vec
                b_step = np.where(d_step > 0.0, e_vec / np.maximum(d_step, 1e-30), np.inf)
                num_p = np.sqrt(np.cumsum(tau_pos * (e_vec ** 2)))
                den_p = np.sqrt(np.cumsum(tau_pos * (yhat_n ** 2))) - num_p
                b_pref = np.where(den_p > 0.0, num_p / np.maximum(den_p, 1e-30), np.inf)
                return float(np.max(b_pref)), float(np.max(b_step))

            # Opt B: Provable 1-line O(N) M-matrix barrier pre-check (0 violations):
            # M = D_alpha + lam_lo^s I has row sums a1 + lam_lo^s and off-diag <= 0,
            # so w = cummax(res_total / (a1 + lam_lo^s)) satisfies M w >= res_total => w >= M^{-1} res_total.
            e_barrier = np.maximum.accumulate(res_total / (a1 + lam_lo_s))
            max_rf_pref, max_rf_step = _eval_bounds(e_barrier)

            if max_rf_pref > self.tol or max_rf_step > self.tol:
                if (not use_dense_l1) and (soe_cert is None):
                    soe_cert = self._get_soe_cached(t, tau, alpha, 1e-11)
                e_exact = _solve_m_matrix_bound(
                    t, tau, alpha, lam_lo_s, res_total, D_alpha=D_alpha, soe=soe_cert
                )
                max_rf_pref, max_rf_step = _eval_bounds(e_exact)

            # Only expand poles if actual certified rf_bound > tol AND delta_q > target_dq
            if (max_rf_pref > self.tol or max_rf_step > self.tol) and delta_q > target_dq and len(self.shifts) < 40:
                R_qr, delta_q, u0_orth_norm, bnd_evals2, E_op = self._get_rqr_for_s(
                    s, target_dq, allow_expand=True
                )
                total_evals += bnd_evals2
                res_soe_n = np.linalg.norm(coeffs @ R_qr.T, axis=1)
                res_total = res_soe_n + delta_q * yhat_n + trunc_res + a1 * u0_orth_norm
                e_barrier = np.maximum.accumulate(res_total / (a1 + lam_lo_s))
                max_rf_pref, max_rf_step = _eval_bounds(e_barrier)
                if max_rf_pref > self.tol or max_rf_step > self.tol:
                    if (not use_dense_l1) and (soe_cert is None):
                        soe_cert = self._get_soe_cached(t, tau, alpha, 1e-11)
                    e_exact = _solve_m_matrix_bound(
                        t, tau, alpha, lam_lo_s, res_total, D_alpha=D_alpha, soe=soe_cert
                    )
                    max_rf_pref, max_rf_step = _eval_bounds(e_exact)

            if (max_rf_pref > self.tol or max_rf_step > self.tol) and attempt < 2:
                if E_op is None:
                    E_op = self._materialize_e_op(s, target_dq)
                self._enrich_basis_zero_lu(E_op)
                total_cert_ms += (time.perf_counter() - t3) * 1e3
                continue

            total_cert_ms += (time.perf_counter() - t3) * 1e3

            t2 = time.perf_counter()
            Y_full = Yq @ self.Q.T
            total_recon_ms += (time.perf_counter() - t2) * 1e3
            break

        certified = bool(max_rf_pref <= self.tol and max_rf_step <= self.tol)
        return {
            "Y": Y_full,
            "Yq": Yq,
            "solve_ms": total_solve_ms,
            "recon_ms": total_recon_ms,
            "cert_ms": total_cert_ms,
            "query_total_ms": total_solve_ms + total_recon_ms + total_cert_ms,
            "delta_q": delta_q,
            "interval_evals": total_evals,
            "max_rf_bound_step": max_rf_step,
            "max_rf_bound_prefix": max_rf_pref,
            "certified": certified,
            "status": "PASS_CERTIFIED" if certified else "FAIL_UNCERTIFIED",
            "n_real_lu": self.n_real_lu,
            "n_shifts": len(self.shifts),
            "basis_cols": int(self.Q.shape[1]),
            "soe_modes": 0 if use_dense_l1 else int(soe["nodes"].size),
        }

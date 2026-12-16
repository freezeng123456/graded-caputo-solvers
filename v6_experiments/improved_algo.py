"""Project 03 (graded-caputo-solvers) v6.1 Core Algorithm Implementation.

Components:
1. PositivitySOECompressor: Analytic sinc/log-uniform initial poles + one-shot
   relative-weighted column-normalized NNLS for strictly positive SOE
   approximation of t^{-alpha} on [R^{-1}, 1] (and scaled [delta, T]).
2. MultiscaleHistoryManager: L2-1_sigma shift-aware (sigma = 1 - alpha/2)
   monotonic high-frequency mode truncation (only when tau_{n+1} >= tau_n),
   in-place vectorized updates, and single BLAS-2 dgemv history contraction.
3. AdaptiveShiftedSolver: Zero-LU shift-invariant structured semi-coarsening
   geometric-algebraic multigrid (GMG) + 3rd-order symmetric Chebyshev
   smoother/preconditioner with CG on the coarsest level and in-place CSR
   data updates K_k.data[:] = sigma_n * M_k_data + A_k_data.
4. FastCaputoPDESolver: Unified fast L1 and fast L2-1_sigma graded-mesh PDE
   solver with cancellation-free graded time-step computation.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.linalg import blas as sp_blas
from scipy.optimize import nnls
from scipy.special import gamma


# =============================================================================
# 1. PositivitySOECompressor
# =============================================================================

class PositivitySOECompressor:
    """One-shot relative-weighted NNLS positivity-preserving SOE compressor.

    Approximates the standard Caputo power-law kernel t^{-alpha} (0 < alpha < 1)
    on [R^{-1}, 1] via:
        t^{-alpha} ~= sum_{l=1}^{N_exp} w_l * exp(-s_l * t),  w_l > 0, s_l > 0.
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_terms: int = 70,
        n_initial_poles: Optional[int] = None,
    ) -> None:
        if tol <= 0.0:
            raise ValueError("tol must be positive.")
        if max_terms < 8:
            raise ValueError("max_terms must be at least 8.")
        self.tol = float(tol)
        self.max_terms = int(max_terms)
        self.n_initial_poles = n_initial_poles

    def compress_normalized(
        self,
        alpha: float,
        R: float,
        tol: Optional[float] = None,
        max_terms: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Compress t^{-alpha} on [1/R, 1] with strictly positive (w_l, s_l).

        Returns
        -------
        s_poles : np.ndarray (ascending, strictly positive)
        w_poles : np.ndarray (strictly positive)
        info : dict with n_exp, max_rel_err, compress_time_ms, R, alpha
        """
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        R_eff = max(float(R), 10.0)
        tol_eff = self.tol if tol is None else float(tol)
        max_t = self.max_terms if max_terms is None else int(max_terms)

        t0 = time.perf_counter()

        # Analytic sinc / log-uniform pole placement based on strip |Im x| < pi/2
        # of the Laplace integral int_{-inf}^{inf} exp(alpha*x - t*exp(x)) dx.
        s_max = 18.0 * R_eff
        s_geom_min = 0.05
        h_sinc = (math.pi ** 2) / (math.log(1.0 / tol_eff) + 3.0)

        if self.n_initial_poles is not None:
            n_geom = max(12, min(int(self.n_initial_poles) - 2, max_t - 2))
        else:
            n_geom = int(math.ceil(math.log(s_max / s_geom_min) / h_sinc)) + 1
            n_geom = max(12, min(n_geom, max_t - 2))

        # Two low-frequency anchor poles absorb the s -> 0 tail for small alpha
        s_anchors = np.array([1e-5, 1e-3], dtype=np.float64)
        s_geom = np.geomspace(s_geom_min, s_max, n_geom, dtype=np.float64)
        s_cand = np.concatenate([s_anchors, s_geom])
        n_cand = s_cand.size

        # Chebyshev-in-log(t) collocation grid on [1/R, 1]
        n_pts = max(4 * n_cand, 280)
        u = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_pts, dtype=np.float64) / (n_pts - 1)))
        t_col = np.exp(math.log(1.0 / R_eff) * (1.0 - u))

        # Relative-weighted design matrix: A[i, j] = t_i^alpha * exp(-s_j * t_i)
        # Column normalization eliminates 15+ orders of magnitude scale disparity.
        A = (t_col[:, None] ** alpha) * np.exp(-np.outer(t_col, s_cand))
        col_norms = np.linalg.norm(A, axis=0)
        col_norms = np.where(col_norms > 0.0, col_norms, 1.0)
        A_scaled = A / col_norms[None, :]
        b = np.ones(n_pts, dtype=np.float64)

        w_scaled, _ = nnls(A_scaled, b, maxiter=30 * n_cand, atol=1e-14)
        w_all = w_scaled / col_norms

        # Automatically drop zero-weight poles; enforce strict positivity
        mask = w_all > 0.0
        s_act = s_cand[mask]
        w_act = w_all[mask]

        # Sort ascending by s_l so high-frequency modes form a trailing suffix
        order = np.argsort(s_act)
        s_act = np.ascontiguousarray(s_act[order], dtype=np.float64)
        w_act = np.ascontiguousarray(w_act[order], dtype=np.float64)

        compress_ms = (time.perf_counter() - t0) * 1000.0

        # Independent fine-grid verification of max relative error
        t_val = np.geomspace(1.0 / R_eff, 1.0, 2000, dtype=np.float64)
        approx = np.exp(-np.outer(t_val, s_act)) @ w_act
        exact = t_val ** (-alpha)
        max_rel_err = float(np.max(np.abs(approx - exact) / exact))

        info = {
            "alpha": float(alpha),
            "R": R_eff,
            "n_cand": int(n_cand),
            "n_exp": int(s_act.size),
            "max_rel_err": max_rel_err,
            "min_w": float(w_act.min()),
            "min_s": float(s_act.min()),
            "compress_time_ms": float(compress_ms),
        }
        return s_act, w_act, info

    def compress(
        self,
        alpha: float,
        delta: float,
        T: float,
        tol: Optional[float] = None,
        max_terms: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Compress t^{-alpha} on [delta, T] via exact scale invariance."""
        if delta <= 0.0 or T <= 0.0:
            raise ValueError("delta and T must be positive.")
        R = max(float(T) / float(delta), 10.0)
        s_norm, w_norm, info = self.compress_normalized(alpha, R, tol=tol, max_terms=max_terms)
        s_poles = np.ascontiguousarray(s_norm / T, dtype=np.float64)
        w_poles = np.ascontiguousarray(w_norm * (T ** (-alpha)), dtype=np.float64)
        info["delta"] = float(delta)
        info["T"] = float(T)
        return s_poles, w_poles, info


# =============================================================================
# 2. MultiscaleHistoryManager
# =============================================================================

def _phi1(z: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Compute phi_1(z) = (1 - exp(-z)) / z stably into out."""
    small = z < 1e-5
    if np.any(small):
        zs = z[small]
        out[small] = 1.0 - 0.5 * zs + (zs * zs) / 6.0 - (zs * zs * zs) / 24.0
    large = ~small
    if np.any(large):
        zl = z[large]
        out[large] = -np.expm1(-zl) / zl
    return out


def _psi_quad(z: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Compute psi(z) = int_0^1 exp(-z*xi) * (1 - 2*xi) dxi stably into out."""
    small = z < 1e-4
    if np.any(small):
        zs = z[small]
        z2 = zs * zs
        out[small] = zs / 6.0 - z2 / 12.0 + (z2 * zs) / 40.0 - (z2 * z2) / 180.0
    large = ~small
    if np.any(large):
        zl = z[large]
        ez = np.exp(-zl)
        out[large] = ((zl - 2.0) + (zl + 2.0) * ez) / (zl * zl)
    return out


class MultiscaleHistoryManager:
    """Shift-aware multiscale SOE history manager with BLAS-2 dgemv contraction.

    High-frequency modes (large s_l, stored at the tail of the ascending pole
    array) are monotonically deactivated ONLY when tau_n >= tau_{n-1} and:
        s_l * (sigma * tau_n) - alpha * ln(max(1, s_l * sigma * tau_n))
            >= ln(1 / eps_cut),  eps_cut = 1e-15.
    """

    def __init__(
        self,
        alpha: float,
        s_poles: np.ndarray,
        w_poles: np.ndarray,
        n_dof: int,
        sigma: Optional[float] = None,
        eps_cut: float = 1e-15,
    ) -> None:
        self.alpha = float(alpha)
        self.sigma = float(1.0 - 0.5 * alpha) if sigma is None else float(sigma)
        self.eps_cut = float(eps_cut)
        self.cutoff_thresh = math.log(1.0 / self.eps_cut)
        self.inv_gamma_1ma = 1.0 / float(gamma(1.0 - self.alpha))

        # Ensure ascending order in s_poles
        order = np.argsort(s_poles)
        self.s = np.ascontiguousarray(s_poles[order], dtype=np.float64)
        self.w = np.ascontiguousarray(w_poles[order], dtype=np.float64)
        self.n_exp = int(self.s.size)
        self.n_dof = int(n_dof)
        self.active_count = self.n_exp
        self.prev_tau = 0.0

        # Preallocated contiguous history buffer H[l, i] (C-contiguous: (n_exp, n_dof))
        # In Fortran layout, H[:k] is an (n_dof, k) matrix, enabling zero-copy dgemv!
        self.H = np.zeros((self.n_exp, self.n_dof), dtype=np.float64)

        # Preallocated 1D scratch buffers (zero per-step allocations)
        self._z = np.empty(self.n_exp, dtype=np.float64)
        self._decay = np.empty(self.n_exp, dtype=np.float64)
        self._c1 = np.empty(self.n_exp, dtype=np.float64)
        self._c2 = np.empty(self.n_exp, dtype=np.float64)
        self._eval_coef = np.empty(self.n_exp, dtype=np.float64)
        self._hist_out = np.empty(self.n_dof, dtype=np.float64)

    def reset(self) -> None:
        self.H.fill(0.0)
        self.active_count = self.n_exp
        self.prev_tau = 0.0

    def maybe_truncate(self, tau_curr: float) -> int:
        """Monotonically deactivate high-frequency modes when tau_curr >= prev_tau."""
        if tau_curr >= self.prev_tau and self.active_count > 0:
            shift_dt = self.sigma * tau_curr
            alpha = self.alpha
            thresh = self.cutoff_thresh
            s = self.s
            k = self.active_count
            while k > 0:
                x = float(s[k - 1]) * shift_dt
                if x - alpha * math.log(max(1.0, x)) >= thresh:
                    k -= 1
                else:
                    break
            self.active_count = k
        self.prev_tau = float(tau_curr)
        return self.active_count

    def eval_history(self, lag_dt: float) -> np.ndarray:
        """Evaluate (1/Gamma(1-alpha)) * sum_{l<k} w_l * exp(-s_l * lag_dt) * H_l.

        Uses a single BLAS-2 dgemv call without copying H[:k].
        """
        k = self.active_count
        if k == 0:
            self._hist_out.fill(0.0)
            return self._hist_out

        coef = self._eval_coef[:k]
        np.multiply(self.s[:k], -lag_dt, out=coef)
        np.exp(coef, out=coef)
        coef *= self.w[:k]
        coef *= self.inv_gamma_1ma

        # H[:k] is C-contiguous (k, n_dof), so H[:k].T is F-contiguous (n_dof, k).
        # Calling BLAS-2 dgemv(1.0, H[:k].T, coef) computes H[:k].T @ coef in one call.
        self._hist_out[:] = sp_blas.dgemv(1.0, self.H[:k].T, coef)
        return self._hist_out

    def update_l1(self, tau_n: float, du: np.ndarray) -> None:
        """In-place history update for Fast L1: H_l^n = e^{-s_l tau_n} H_l^{n-1} + phi1(s_l tau_n) du."""
        k = self.active_count
        if k == 0:
            return
        z = self._z[:k]
        decay = self._decay[:k]
        c1 = self._c1[:k]

        np.multiply(self.s[:k], tau_n, out=z)
        np.exp(-z, out=decay)
        _phi1(z, c1)

        Hk = self.H[:k]
        Hk *= decay[:, None]
        Hk += np.outer(c1, du)

    def update_l21sigma(
        self,
        tau_prev: float,
        tau_curr: float,
        du_prev_rate: np.ndarray,
        du_diff_rate: np.ndarray,
    ) -> None:
        """In-place history update for Fast L2-1_sigma over [t_{n-2}, t_{n-1}].

        H_l^{n-1} = exp(-z) H_l^{n-2}
                    + tau_{n-1} phi1(z) * du_prev_rate
                    + (tau_{n-1}^2 / (tau_{n-1} + tau_n)) psi(z) * du_diff_rate,
        where z = s_l * tau_{n-1}.
        """
        k = self.active_count
        if k == 0:
            return
        z = self._z[:k]
        decay = self._decay[:k]
        c1 = self._c1[:k]
        c2 = self._c2[:k]

        np.multiply(self.s[:k], tau_prev, out=z)
        np.exp(-z, out=decay)
        _phi1(z, c1)
        _psi_quad(z, c2)

        c1 *= tau_prev
        c2 *= (tau_prev * tau_prev) / (tau_prev + tau_curr)

        Hk = self.H[:k]
        Hk *= decay[:, None]
        Hk += np.outer(c1, du_prev_rate)
        Hk += np.outer(c2, du_diff_rate)


# =============================================================================
# 3. AdaptiveShiftedSolver (Zero-LU Shift-Invariant Semi-Coarsening GMG + PCG)
# =============================================================================

def _prolong_1d(nf: int) -> sp.csr_matrix:
    """1D full-weighting linear prolongation operator from nc=(nf+1)//2 to nf."""
    nc = (nf + 1) // 2
    j = np.arange(nc, dtype=np.int64)
    i = 2 * j
    rows = [i]
    cols = [j]
    vals = [np.ones(nc, dtype=np.float64)]

    mask_l = i - 1 >= 0
    if np.any(mask_l):
        rows.append(i[mask_l] - 1)
        cols.append(j[mask_l])
        vals.append(np.full(int(np.sum(mask_l)), 0.5, dtype=np.float64))

    mask_r = i + 1 < nf
    if np.any(mask_r):
        rows.append(i[mask_r] + 1)
        cols.append(j[mask_r])
        vals.append(np.full(int(np.sum(mask_r)), 0.5, dtype=np.float64))

    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nf, nc),
        dtype=np.float64,
    )


def _align_csr_pair(
    A: sp.spmatrix, M: sp.spmatrix
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized CSR union-pattern alignment for zero-reordering in-place shifts."""
    A_csr = A.tocsr()
    M_csr = M.tocsr()
    A_csr.sum_duplicates()
    A_csr.sort_indices()
    M_csr.sum_duplicates()
    M_csr.sort_indices()

    A_ones = sp.csr_matrix(
        (np.ones(A_csr.nnz, dtype=np.float64), A_csr.indices, A_csr.indptr),
        shape=A_csr.shape,
    )
    M_ones = sp.csr_matrix(
        (np.ones(M_csr.nnz, dtype=np.float64), M_csr.indices, M_csr.indptr),
        shape=M_csr.shape,
    )
    pat = (A_ones + M_ones).tocsr()
    pat.sum_duplicates()
    pat.sort_indices()

    nrows, ncols = pat.shape
    pat_rows = np.repeat(np.arange(nrows, dtype=np.int64), np.diff(pat.indptr))
    pat_keys = pat_rows * ncols + pat.indices.astype(np.int64)

    def _map_data(X: sp.csr_matrix) -> np.ndarray:
        x_rows = np.repeat(np.arange(nrows, dtype=np.int64), np.diff(X.indptr))
        x_keys = x_rows * ncols + X.indices.astype(np.int64)
        pos = np.searchsorted(pat_keys, x_keys)
        out = np.zeros(pat.nnz, dtype=np.float64)
        out[pos] = X.data
        return out

    A_data = _map_data(A_csr)
    M_data = _map_data(M_csr)
    K = sp.csr_matrix((A_data.copy(), pat.indices.copy(), pat.indptr.copy()), shape=pat.shape)

    diag_keys = np.arange(nrows, dtype=np.int64) * (ncols + 1)
    diag_pos = np.searchsorted(pat_keys, diag_keys)
    return K, A_data, M_data, diag_pos


def _chebyshev_smooth(
    K: sp.csr_matrix,
    diag_inv: np.ndarray,
    x: Optional[np.ndarray],
    b: np.ndarray,
    lmax: float,
    lmin: float,
    degree: int = 3,
    zero_init: bool = False,
) -> np.ndarray:
    """Symmetric 1st-kind Chebyshev polynomial smoother on [lmin, lmax] for D^{-1} K."""
    theta = 0.5 * (lmax + lmin)
    delta = 0.5 * (lmax - lmin)
    if delta <= 1e-14 * theta:
        # Nearly diagonal: damped Jacobi is exact
        if zero_init or x is None:
            return (1.0 / theta) * (diag_inv * b)
        return x + (1.0 / theta) * (diag_inv * (b - K @ x))

    sigma1 = theta / delta
    rho = 1.0 / sigma1
    if zero_init or x is None:
        d_vec = (1.0 / theta) * (diag_inv * b)
        x_out = d_vec.copy()
    else:
        r = b - K @ x
        d_vec = (1.0 / theta) * (diag_inv * r)
        x_out = x + d_vec

    for _ in range(1, degree):
        rho_new = 1.0 / (2.0 * sigma1 - rho)
        r = b - K @ x_out
        d_vec = (rho_new * rho) * d_vec + (2.0 * rho_new / delta) * (diag_inv * r)
        x_out = x_out + d_vec
        rho = rho_new
    return x_out


class _MGLevel:
    """Single level in the shift-invariant Galerkin multigrid hierarchy."""

    def __init__(
        self,
        A: sp.spmatrix,
        M: sp.spmatrix,
        P: Optional[sp.csr_matrix] = None,
        R: Optional[sp.csr_matrix] = None,
    ) -> None:
        self.K, self.A_data, self.M_data, self.diag_pos = _align_csr_pair(A, M)
        self.P = P
        self.R = R
        self.n = int(A.shape[0])
        self.A_diag = self.A_data[self.diag_pos].copy()
        self.M_diag = self.M_data[self.diag_pos].copy()
        # Rigorous row abs-sum bounds for O(n) shift-dependent Gershgorin lmax
        self.A_row_abs = np.asarray(np.abs(A).sum(axis=1)).ravel()
        self.M_row_abs = np.asarray(np.abs(M).sum(axis=1)).ravel()
        self.diag_inv = np.empty(self.n, dtype=np.float64)
        self.lmax = 2.0

    def update_shift(self, sigma: float) -> None:
        """In-place CSR data update: K.data[:] = sigma * M_data + A_data."""
        np.multiply(self.M_data, sigma, out=self.K.data)
        self.K.data += self.A_data
        d = sigma * self.M_diag + self.A_diag
        np.divide(1.0, d, out=self.diag_inv)
        # Guaranteed upper bound on lambda_max(D^{-1} K) via Gershgorin
        row_bound = (sigma * self.M_row_abs + self.A_row_abs) * self.diag_inv
        self.lmax = max(float(np.max(row_bound)), 1.01)


class AdaptiveShiftedSolver:
    """Zero-LU adaptive shifted solver for (sigma_n M + A) u = b.

    - Zone I (lambda_max(A) / sigma_n <= 4.0): 3rd-order SPD Chebyshev-PCG.
    - Zone II (lambda_max(A) / sigma_n > 4.0): Shift-invariant structured
      semi-coarsening GMG (Galerkin P^T A P, P^T M P) + 3rd-order symmetric
      Chebyshev smoother, with Jacobi-PCG on the coarsest level (zero LU).
    """

    def __init__(
        self,
        A: sp.spmatrix,
        M: Optional[sp.spmatrix],
        grid_shape: Tuple[int, ...],
        axis_couplings: Optional[Sequence[float]] = None,
        zone1_threshold: float = 4.0,
        theta_semi: float = 0.25,
        max_coarse: int = 128,
        cheb_degree: int = 3,
    ) -> None:
        t0 = time.perf_counter()
        self.n = int(A.shape[0])
        self.grid_shape = tuple(int(s) for s in grid_shape)
        if int(np.prod(self.grid_shape)) != self.n:
            raise ValueError(f"grid_shape {self.grid_shape} does not match A.shape {A.shape}.")

        A_csr = A.tocsr()
        M_csr = sp.eye(self.n, format="csr", dtype=np.float64) if M is None else M.tocsr()
        self.zone1_threshold = float(zone1_threshold)
        self.cheb_degree = int(cheb_degree)

        # Gershgorin upper bound on lambda_max(A) (conservative for Zone I check)
        self.lambda_max_A = float(np.max(np.asarray(np.abs(A_csr).sum(axis=1)).ravel()))
        self.max_A_diag = float(np.max(A_csr.diagonal()))

        if axis_couplings is None:
            couplings = [1.0] * len(self.grid_shape)
        else:
            couplings = [float(c) for c in axis_couplings]

        # Build static shift-invariant semi-coarsening hierarchy ONCE
        self.levels: List[_MGLevel] = []
        cur_A = A_csr
        cur_M = M_csr
        cur_shape = list(self.grid_shape)
        cur_c = list(couplings)

        while int(np.prod(cur_shape)) > max_coarse:
            c_max = max(cur_c)
            coarsen = [
                (cur_shape[d] > 2) and (cur_c[d] >= theta_semi * c_max)
                for d in range(len(cur_shape))
            ]
            if not any(coarsen):
                coarsen = [cur_shape[d] > 2 for d in range(len(cur_shape))]
            if not any(coarsen):
                break

            P_1d: List[sp.csr_matrix] = []
            new_shape: List[int] = []
            new_c: List[float] = []
            for d in range(len(cur_shape)):
                if coarsen[d]:
                    Pd = _prolong_1d(cur_shape[d])
                    P_1d.append(Pd)
                    new_shape.append(int(Pd.shape[1]))
                    new_c.append(cur_c[d] * 0.25)
                else:
                    P_1d.append(sp.eye(cur_shape[d], format="csr", dtype=np.float64))
                    new_shape.append(cur_shape[d])
                    new_c.append(cur_c[d])

            P = P_1d[0]
            for Pd in P_1d[1:]:
                P = sp.kron(P, Pd, format="csr")
            R = P.T.tocsr()

            self.levels.append(_MGLevel(cur_A, cur_M, P=P, R=R))
            cur_A = (R @ cur_A @ P).tocsr()
            cur_M = (R @ cur_M @ P).tocsr()
            cur_shape = new_shape
            cur_c = new_c

        self.levels.append(_MGLevel(cur_A, cur_M))
        self.setup_time = time.perf_counter() - t0
        self._last_sigma: Optional[float] = None
        self._last_zone: Optional[int] = None

        # Telemetry
        self.zone1_solves = 0
        self.zone2_solves = 0
        self.total_cg_iters = 0
        self.max_cg_iters = 0
        self.max_true_rel_res = 0.0
        self.solve_time = 0.0

    def _coarse_cg(self, lvl: _MGLevel, b: np.ndarray) -> np.ndarray:
        """Zero-LU Jacobi-PCG solver on the coarsest grid."""
        x = np.zeros_like(b)
        b_norm = float(np.linalg.norm(b))
        if b_norm == 0.0:
            return x
        r = b.copy()
        z = lvl.diag_inv * r
        p = z.copy()
        rz = float(np.dot(r, z))
        tol_abs = 1e-12 * b_norm
        max_it = min(lvl.n, 80)
        for _ in range(max_it):
            Ap = lvl.K @ p
            pAp = float(np.dot(p, Ap))
            if pAp <= 0.0:
                break
            alpha = rz / pAp
            x += alpha * p
            r -= alpha * Ap
            if float(np.linalg.norm(r)) <= tol_abs:
                break
            z = lvl.diag_inv * r
            rz_new = float(np.dot(r, z))
            if rz <= 0.0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x

    def _vcycle(self, b: np.ndarray, level_idx: int = 0) -> np.ndarray:
        lvl = self.levels[level_idx]
        if level_idx == len(self.levels) - 1:
            return self._coarse_cg(lvl, b)

        lmax = lvl.lmax
        lmin = 0.125 * lmax
        x = _chebyshev_smooth(
            lvl.K, lvl.diag_inv, None, b, lmax=lmax, lmin=lmin,
            degree=self.cheb_degree, zero_init=True,
        )
        r = b - lvl.K @ x
        rc = lvl.R @ r
        ec = self._vcycle(rc, level_idx + 1)
        x += lvl.P @ ec
        x = _chebyshev_smooth(
            lvl.K, lvl.diag_inv, x, b, lmax=lmax, lmin=lmin,
            degree=self.cheb_degree, zero_init=False,
        )
        return x

    def _pcg(
        self,
        K: sp.csr_matrix,
        precond: Callable[[np.ndarray], np.ndarray],
        b: np.ndarray,
        x0: Optional[np.ndarray],
        tol: float,
        maxiter: int,
    ) -> Tuple[np.ndarray, int, float]:
        b_norm = float(np.linalg.norm(b))
        if b_norm == 0.0:
            return np.zeros_like(b), 0, 0.0

        if x0 is not None:
            x = x0.copy()
            r = b - K @ x
        else:
            x = np.zeros_like(b)
            r = b.copy()

        r_norm = float(np.linalg.norm(r))
        if r_norm <= tol * b_norm:
            return x, 0, r_norm / b_norm

        z = precond(r)
        p = z.copy()
        rz = float(np.dot(r, z))
        tol_abs = tol * b_norm
        iters = 0

        for k in range(1, maxiter + 1):
            iters = k
            Ap = K @ p
            pAp = float(np.dot(p, Ap))
            if pAp <= 0.0:
                break
            alpha = rz / pAp
            x += alpha * p
            r -= alpha * Ap
            if float(np.linalg.norm(r)) <= tol_abs:
                # Verify true residual before stopping
                true_r = b - K @ x
                true_rel = float(np.linalg.norm(true_r)) / b_norm
                if true_rel <= tol:
                    return x, iters, true_rel
                r = true_r
            z = precond(r)
            rz_new = float(np.dot(r, z))
            if rz <= 0.0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new

        true_rel = float(np.linalg.norm(b - K @ x)) / b_norm
        return x, iters, true_rel

    def solve(
        self,
        sigma_n: float,
        b: np.ndarray,
        x0: Optional[np.ndarray] = None,
        tol: float = 1e-11,
        maxiter: int = 40,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Solve (sigma_n M + A) x = b with automatic Zone I / Zone II routing."""
        t0 = time.perf_counter()
        sigma_n = float(sigma_n)
        in_zone1 = (self.lambda_max_A / sigma_n) <= self.zone1_threshold

        fine = self.levels[0]
        if in_zone1:
            # Zone I: only update finest level in-place + 3rd-order SPD Chebyshev-PCG
            if self._last_sigma != sigma_n or self._last_zone != 1:
                fine.update_shift(sigma_n)
                self._last_sigma = sigma_n
                self._last_zone = 1

            # Spectral bounds of D^{-1} K in Zone I:
            # lmin >= sigma_n / (sigma_n + max_A_diag), lmax <= fine.lmax
            lmin_z1 = max(sigma_n / (sigma_n + self.max_A_diag), 0.1)
            lmax_z1 = fine.lmax

            def precond_z1(r: np.ndarray) -> np.ndarray:
                return _chebyshev_smooth(
                    fine.K, fine.diag_inv, None, r,
                    lmax=lmax_z1, lmin=lmin_z1,
                    degree=self.cheb_degree, zero_init=True,
                )

            x, iters, true_rel = self._pcg(fine.K, precond_z1, b, x0, tol, maxiter)
            self.zone1_solves += 1
            zone = 1
        else:
            # Zone II: update all multigrid levels in-place (zero LU, zero reordering)
            if self._last_sigma != sigma_n or self._last_zone != 2:
                for lvl in self.levels:
                    lvl.update_shift(sigma_n)
                self._last_sigma = sigma_n
                self._last_zone = 2

            x, iters, true_rel = self._pcg(fine.K, self._vcycle, b, x0, tol, maxiter)
            self.zone2_solves += 1
            zone = 2

        dt = time.perf_counter() - t0
        self.solve_time += dt
        self.total_cg_iters += iters
        if iters > self.max_cg_iters:
            self.max_cg_iters = iters
        if true_rel > self.max_true_rel_res:
            self.max_true_rel_res = true_rel

        return x, {
            "zone": zone,
            "iters": iters,
            "true_rel_res": true_rel,
            "solve_time": dt,
        }


# =============================================================================
# 4. Graded Mesh & Unified Fast Caputo PDE Solver (L1 and L2-1_sigma)
# =============================================================================

def build_graded_mesh(T: float, N: int, r: float) -> Tuple[np.ndarray, np.ndarray]:
    """Construct graded mesh t_n = T * (n/N)^r with cancellation-free steps tau_n."""
    idx = np.arange(N + 1, dtype=np.float64)
    t = T * ((idx / float(N)) ** r)
    tau = np.zeros(N + 1, dtype=np.float64)
    tau[1] = t[1]
    if N >= 2:
        n_arr = np.arange(2, N + 1, dtype=np.float64)
        # tau_n = t_n * (1 - (1 - 1/n)^r) = -t_n * expm1(r * log1p(-1/n))
        tau[2:] = -t[2:] * np.expm1(r * np.log1p(-1.0 / n_arr))
    return t, tau


def build_1d_laplacian(n: int, h: float) -> sp.csr_matrix:
    """1D homogeneous Dirichlet finite-difference negative Laplacian."""
    diag = np.full(n, 2.0 / (h * h), dtype=np.float64)
    off = np.full(max(n - 1, 0), -1.0 / (h * h), dtype=np.float64)
    return sp.diags([off, diag, off], [-1, 0, 1], shape=(n, n), format="csr", dtype=np.float64)


def build_fd_operator(
    grid_shape: Tuple[int, ...],
    diff_coeffs: Optional[Sequence[float]] = None,
) -> Tuple[sp.csr_matrix, sp.csr_matrix, Tuple[float, ...]]:
    """Build 2D or 3D structured Dirichlet diffusion matrix A, identity M, and couplings."""
    ndim = len(grid_shape)
    if ndim not in (2, 3):
        raise ValueError("grid_shape must be 2D or 3D.")
    if diff_coeffs is None:
        coeffs = [1.0] * ndim
    else:
        coeffs = [float(c) for c in diff_coeffs]

    hs = [1.0 / (n + 1) for n in grid_shape]
    As = [coeffs[d] * build_1d_laplacian(grid_shape[d], hs[d]) for d in range(ndim)]
    Is = [sp.eye(grid_shape[d], format="csr", dtype=np.float64) for d in range(ndim)]
    couplings = tuple(coeffs[d] / (hs[d] * hs[d]) for d in range(ndim))

    if ndim == 2:
        A = (sp.kron(As[0], Is[1], format="csr") + sp.kron(Is[0], As[1], format="csr")).tocsr()
    else:
        A = (
            sp.kron(sp.kron(As[0], Is[1], format="csr"), Is[2], format="csr")
            + sp.kron(sp.kron(Is[0], As[1], format="csr"), Is[2], format="csr")
            + sp.kron(sp.kron(Is[0], Is[1], format="csr"), As[2], format="csr")
        ).tocsr()

    n_dof = int(np.prod(grid_shape))
    M = sp.eye(n_dof, format="csr", dtype=np.float64)
    return A, M, couplings


class FastCaputoPDESolver:
    """Fast graded-mesh Caputo PDE solver supporting L1 and L2-1_sigma."""

    def __init__(
        self,
        A: sp.spmatrix,
        M: Optional[sp.spmatrix],
        grid_shape: Tuple[int, ...],
        axis_couplings: Optional[Sequence[float]] = None,
        soe_tol: float = 1e-8,
        soe_max_terms: int = 70,
        cg_tol: float = 1e-11,
        cg_maxiter: int = 40,
    ) -> None:
        self.A = A.tocsr()
        self.n_dof = int(self.A.shape[0])
        self.M = sp.eye(self.n_dof, format="csr", dtype=np.float64) if M is None else M.tocsr()
        self.cg_tol = float(cg_tol)
        self.cg_maxiter = int(cg_maxiter)
        self.compressor = PositivitySOECompressor(tol=soe_tol, max_terms=soe_max_terms)
        self.linear_solver = AdaptiveShiftedSolver(
            self.A, self.M, grid_shape=grid_shape, axis_couplings=axis_couplings
        )

    def solve(
        self,
        alpha: float,
        T: float,
        N: int,
        r: float,
        u0: np.ndarray,
        rhs_fn: Optional[Callable[[float], np.ndarray]] = None,
        scheme: str = "L2-1sigma",
        record_min_u: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Time-march D_t^alpha u + A u = f(t) on a graded mesh to t = T."""
        if scheme not in ("L1", "L2-1sigma"):
            raise ValueError(f"Unsupported scheme: {scheme}")

        t_grid, tau = build_graded_mesh(T, N, r)
        sigma = 1.0 if scheme == "L1" else (1.0 - 0.5 * alpha)
        g1ma = float(gamma(1.0 - alpha))
        g2ma = float(gamma(2.0 - alpha))

        # Determine minimum kernel argument actually queried by the SOE history
        if scheme == "L1":
            delta_min = float(tau[2]) if N >= 2 else float(tau[1])
        else:
            delta_min = float(tau[2] + sigma * tau[3]) if N >= 3 else float(tau[1])

        s_poles, w_poles, soe_info = self.compressor.compress(alpha, delta_min, T)
        hist = MultiscaleHistoryManager(alpha, s_poles, w_poles, self.n_dof, sigma=sigma)

        u_prev2 = np.zeros(self.n_dof, dtype=np.float64)
        u_prev = np.array(u0, dtype=np.float64, copy=True)
        u_curr = u_prev.copy()
        min_u_all = float(np.min(u_prev)) if record_min_u else 0.0

        t_march_start = time.perf_counter()

        if scheme == "L1":
            for n in range(1, N + 1):
                tau_n = float(tau[n])
                hist.maybe_truncate(tau_n)
                g_n = (tau_n ** (-alpha)) / g2ma
                f_n = rhs_fn(float(t_grid[n])) if rhs_fn is not None else None

                if n >= 2:
                    hist_val = hist.eval_history(tau_n)
                    rhs = g_n * u_prev - hist_val
                else:
                    rhs = g_n * u_prev
                if f_n is not None:
                    rhs = rhs + f_n

                u_curr, _ = self.linear_solver.solve(
                    g_n, rhs, x0=u_prev, tol=self.cg_tol, maxiter=self.cg_maxiter
                )
                if record_min_u:
                    cur_min = float(np.min(u_curr))
                    if cur_min < min_u_all:
                        min_u_all = cur_min

                hist.update_l1(tau_n, u_curr - u_prev)
                u_prev[:] = u_curr
        else:
            # Fast L2-1_sigma
            for n in range(1, N + 1):
                tau_n = float(tau[n])
                t_sig = float(t_grid[n - 1]) + sigma * tau_n
                f_sig = rhs_fn(t_sig) if rhs_fn is not None else None

                if n == 1:
                    hist.maybe_truncate(tau_n)
                    g_n = (sigma ** (1.0 - alpha)) * (tau_n ** (-alpha)) / g2ma
                    sigma_n = g_n / sigma
                    rhs = sigma_n * u_prev - ((1.0 - sigma) / sigma) * (self.A @ u_prev)
                    if f_sig is not None:
                        rhs = rhs + (1.0 / sigma) * f_sig

                    u_curr, _ = self.linear_solver.solve(
                        sigma_n, rhs, x0=u_prev, tol=self.cg_tol, maxiter=self.cg_maxiter
                    )
                    if record_min_u:
                        cur_min = float(np.min(u_curr))
                        if cur_min < min_u_all:
                            min_u_all = cur_min

                    u_prev2[:] = u_prev
                    u_prev[:] = u_curr
                else:
                    hist.maybe_truncate(tau_n)
                    tau_prev = float(tau[n - 1])
                    a = sigma * tau_n
                    ratio = tau_prev / a
                    J0 = (a ** (1.0 - alpha)) * math.expm1((1.0 - alpha) * math.log1p(ratio)) / g2ma
                    J2 = (a ** (2.0 - alpha)) * math.expm1((2.0 - alpha) * math.log1p(ratio)) / (
                        g1ma * (2.0 - alpha)
                    )
                    b_val = a + tau_prev
                    J1 = (a + b_val) * J0 - 2.0 * J2

                    c_loc = (sigma ** (1.0 - alpha)) * (tau_n ** (1.0 - alpha)) / g2ma
                    c_cur = c_loc + J1 / (tau_prev + tau_n)
                    g_n = c_cur / tau_n
                    sigma_n = g_n / sigma

                    du_prev_rate = (u_prev - u_prev2) / tau_prev
                    adj_known = (J0 - J1 / (tau_prev + tau_n)) * du_prev_rate

                    rhs = g_n * u_prev - adj_known
                    if n >= 3:
                        rhs -= hist.eval_history(tau_prev + sigma * tau_n)
                    if f_sig is not None:
                        rhs += f_sig
                    rhs *= 1.0 / sigma
                    rhs -= ((1.0 - sigma) / sigma) * (self.A @ u_prev)

                    u_curr, _ = self.linear_solver.solve(
                        sigma_n, rhs, x0=u_prev, tol=self.cg_tol, maxiter=self.cg_maxiter
                    )
                    if record_min_u:
                        cur_min = float(np.min(u_curr))
                        if cur_min < min_u_all:
                            min_u_all = cur_min

                    du_curr_rate = (u_curr - u_prev) / tau_n
                    hist.update_l21sigma(tau_prev, tau_n, du_prev_rate, du_curr_rate - du_prev_rate)

                    u_prev2[:] = u_prev
                    u_prev[:] = u_curr

        march_time = time.perf_counter() - t_march_start
        stats: Dict[str, object] = {
            "scheme": scheme,
            "alpha": float(alpha),
            "T": float(T),
            "N": int(N),
            "r": float(r),
            "T_over_tau1": float(T / tau[1]),
            "soe_info": soe_info,
            "end_active_modes": int(hist.active_count),
            "setup_time": float(self.linear_solver.setup_time),
            "march_time": float(march_time),
            "solve_time": float(self.linear_solver.solve_time),
            "total_time": float(self.linear_solver.setup_time + march_time),
            "zone1_solves": int(self.linear_solver.zone1_solves),
            "zone2_solves": int(self.linear_solver.zone2_solves),
            "max_cg_iters": int(self.linear_solver.max_cg_iters),
            "total_cg_iters": int(self.linear_solver.total_cg_iters),
            "max_true_rel_res": float(self.linear_solver.max_true_rel_res),
        }
        if record_min_u:
            stats["min_u"] = float(min_u_all)
            stats["max_undershoot"] = float(max(0.0, -min_u_all))
        return u_curr, stats

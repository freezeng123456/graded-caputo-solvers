"""Suite 5: Large-Scale 2D (64^2, 128^2) & 3D (15^3, 19^3) Non-Separable Scaling
+ Vectorized Block-V-Cycle 3D Shifted Multigrid-PCG with Rigorous Certification.

Zero hard-coding: all spectral enclosures, shift counts, SOE modes, and
multigrid tolerances are determined automatically from (A, alpha, {t_k}, tol).
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from operators import (
    build_2d_varcoeff_discontinuous,
    certify_spectral_enclosure,
)
from solvers_baselines import (
    V7GeneralSharedTableSolver,
    _ortho_cols,
    _solve_m_matrix_bound,
    fit_real_pole_rational_for_s,
    run_b3_fast_soe_grouped_lu_s1,
    run_b4_per_s_bura_rksm_baseline,
)
from time_discretization import (
    build_positive_soe_mixed_de,
    build_power_graded_grid,
    l1_initial_column,
    solve_modal_soe_l1,
)


def make_general_forcing_and_u0(n: int, N: int, rank: int = 2, seed: int = 42):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, rank))
    B /= np.linalg.norm(B, axis=0, keepdims=True)
    t_idx = np.linspace(0.0, 1.0, N)
    C = np.column_stack([np.sin(2.0 * math.pi * (j + 1) * t_idx) + 0.5 for j in range(rank)])
    u0 = rng.standard_normal(n)
    u0 = 0.5 * u0 / np.linalg.norm(u0)
    return B, C, u0


# =====================================================================
# 3D Non-Separable Discontinuous Variable-Coefficient SPD Operator
# =====================================================================
def build_3d_discontinuous_spd(m: int, contrast: float = 25.0) -> sp.csc_matrix:
    """3D -div(kappa(x,y,z) grad u) on (0,1)^3 with Dirichlet BC, discontinuous
    inclusion (contrast:1) + smooth background variation. Non-separable.
    """
    h = 1.0 / (m + 1)
    coords = np.linspace(h, 1.0 - h, m)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    in_box = (
        (X >= 0.25) & (X <= 0.65)
        & (Y >= 0.25) & (Y <= 0.65)
        & (Z >= 0.25) & (Z <= 0.65)
    )
    kappa = np.where(
        in_box,
        float(contrast),
        1.0 + 0.5 * np.sin(math.pi * X) * np.cos(math.pi * Y) * np.sin(math.pi * Z),
    )
    inv_h2 = 1.0 / (h * h)
    n = m * m * m

    def idx(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return (i * m + j) * m + k

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    diag = np.zeros(n, dtype=np.float64)

    def add_axis(a0: np.ndarray, a1: np.ndarray, id0: np.ndarray, id1: np.ndarray) -> None:
        kf = (2.0 * a0 * a1 / (a0 + a1)) * inv_h2
        rows.extend([id0, id1])
        cols.extend([id1, id0])
        vals.extend([-kf, -kf])
        np.add.at(diag, id0, kf)
        np.add.at(diag, id1, kf)

    ii, jj, kk = np.meshgrid(np.arange(m - 1), np.arange(m), np.arange(m), indexing="ij")
    add_axis(kappa[:-1, :, :].ravel(), kappa[1:, :, :].ravel(), idx(ii, jj, kk).ravel(), idx(ii + 1, jj, kk).ravel())

    ii, jj, kk = np.meshgrid(np.arange(m), np.arange(m - 1), np.arange(m), indexing="ij")
    add_axis(kappa[:, :-1, :].ravel(), kappa[:, 1:, :].ravel(), idx(ii, jj, kk).ravel(), idx(ii, jj + 1, kk).ravel())

    ii, jj, kk = np.meshgrid(np.arange(m), np.arange(m), np.arange(m - 1), indexing="ij")
    add_axis(kappa[:, :, :-1].ravel(), kappa[:, :, 1:].ravel(), idx(ii, jj, kk).ravel(), idx(ii, jj, kk + 1).ravel())

    I_all, J_all, K_all = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    for face_mask, face_k in [
        (I_all == 0, kappa[0, :, :]),
        (I_all == m - 1, kappa[-1, :, :]),
        (J_all == 0, kappa[:, 0, :]),
        (J_all == m - 1, kappa[:, -1, :]),
        (K_all == 0, kappa[:, :, 0]),
        (K_all == m - 1, kappa[:, :, -1]),
    ]:
        np.add.at(diag, idx(I_all[face_mask], J_all[face_mask], K_all[face_mask]), face_k.ravel() * inv_h2)

    all_ids = np.arange(n)
    rows.append(all_ids)
    cols.append(all_ids)
    vals.append(diag)

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsc()
    A = 0.5 * (A + A.T)
    return A.tocsc()


# =====================================================================
# Vectorized 3D Shifted Geometric Multigrid (V-cycle) + Multi-RHS PCG
# =====================================================================
def _build_1d_prolongation(n_fine: int) -> sp.csc_matrix:
    n_c = (n_fine - 1) // 2
    if n_c < 1:
        return sp.csc_matrix((n_fine, 0))
    rows, cols, vals = [], [], []
    for j in range(n_c):
        fc = 2 * j + 1
        rows.append(fc); cols.append(j); vals.append(1.0)
        if fc - 1 >= 0:
            rows.append(fc - 1); cols.append(j); vals.append(0.5)
        if fc + 1 < n_fine:
            rows.append(fc + 1); cols.append(j); vals.append(0.5)
    return sp.coo_matrix((vals, (rows, cols)), shape=(n_fine, n_c)).tocsc()


def _build_3d_prolongation(m_fine: int) -> Tuple[sp.csc_matrix, int]:
    P1 = _build_1d_prolongation(m_fine)
    P3 = sp.kron(sp.kron(P1, P1, format="csc"), P1, format="csc")
    return P3, P1.shape[1]


class ShiftedGeometricMG3D:
    """Galerkin 3D Geometric Multigrid hierarchy supporting batched multi-RHS V-cycles."""

    def __init__(self, A: sp.csc_matrix, m: int, min_coarse: int = 5) -> None:
        self.levels: List[Dict[str, Any]] = []
        A_l = A.tocsc()
        M_l = sp.eye(A.shape[0], format="csc")
        m_l = m
        while m_l > min_coarse and (m_l - 1) // 2 >= 2:
            P, m_c = _build_3d_prolongation(m_l)
            R = P.T.tocsc()
            self.levels.append({"A": A_l, "M": M_l, "P": P, "R": R, "m": m_l})
            A_l = (R @ A_l @ P).tocsc()
            M_l = (R @ M_l @ P).tocsc()
            m_l = m_c
        self.levels.append({"A": A_l, "M": M_l, "P": None, "R": None, "m": m_l})

    def make_shifted_vcycle(self, sigma: float):
        lvl_data: List[Dict[str, Any]] = []
        for idx_l, lv in enumerate(self.levels):
            As = (lv["A"] + float(sigma) * lv["M"]).tocsc()
            if idx_l == len(self.levels) - 1:
                lvl_data.append({"As": As, "lu": spla.splu(As)})
            else:
                inv_diag = 1.0 / np.maximum(As.diagonal(), 1e-30)
                lvl_data.append({"As": As, "inv_diag": inv_diag, "P": lv["P"], "R": lv["R"]})

        omega = 0.67

        def vcycle_mat(lvl: int, B: np.ndarray) -> np.ndarray:
            d = lvl_data[lvl]
            if lvl == len(lvl_data) - 1:
                return d["lu"].solve(B)
            As = d["As"]
            inv_d = d["inv_diag"][:, None] if B.ndim == 2 else d["inv_diag"]
            X = omega * (inv_d * B)
            X = X + omega * (inv_d * (B - As @ X))
            R_res = B - As @ X
            Ec = vcycle_mat(lvl + 1, d["R"] @ R_res)
            X = X + d["P"] @ Ec
            X = X + omega * (inv_d * (B - As @ X))
            X = X + omega * (inv_d * (B - As @ X))
            return X

        return lvl_data[0]["As"], lambda B: vcycle_mat(0, B)


def batched_pcg(
    A: sp.csc_matrix,
    B: np.ndarray,
    M_apply,
    rtol: float = 1e-9,
    maxiter: int = 80,
) -> Tuple[np.ndarray, int, float]:
    """Simultaneous column-independent PCG on (n, k) matrix B using SpMM!
    Returns (X, iters, residual_frobenius_norm).
    """
    n, k = B.shape
    X = np.zeros((n, k), dtype=np.float64)
    R = B.copy()
    b_norms = np.maximum(np.linalg.norm(B, axis=0), 1e-30)
    Z = M_apply(R)
    P = Z.copy()
    rz = np.sum(R * Z, axis=0)
    iters = 0
    for it in range(1, maxiter + 1):
        iters = it
        AP = A @ P
        pAp = np.sum(P * AP, axis=0)
        safe = pAp > 1e-30
        alpha = np.where(safe, rz / np.where(safe, pAp, 1.0), 0.0)
        X += P * alpha[None, :]
        R -= AP * alpha[None, :]
        rel = np.linalg.norm(R, axis=0) / b_norms
        if float(np.max(rel)) <= rtol:
            break
        Z = M_apply(R)
        rz_new = np.sum(R * Z, axis=0)
        beta = np.where(rz > 1e-30, rz_new / np.where(rz > 1e-30, rz, 1.0), 0.0)
        P = Z + P * beta[None, :]
        rz = rz_new
    res_frob = float(np.linalg.norm(B - A @ X, ord="fro"))
    return X, iters, res_frob


class V7InexactMG3DSolver:
    """3D Certified Shared-Table Solver using Batched Shifted Geometric MG-PCG
    (ZERO fine-grid LU!) with rigorous inexactness residual accounting and
    incremental closed-loop basis enrichment.
    """

    def __init__(
        self,
        A: sp.csc_matrix,
        m_grid: int,
        B: np.ndarray,
        u0: np.ndarray,
        tol: float = 1e-6,
    ) -> None:
        t0 = time.perf_counter()
        self.A = A.tocsc()
        self.n = A.shape[0]
        self.B = B.astype(np.float64)
        self.u0 = u0.astype(np.float64)
        self.tol = float(tol)

        self.mg = ShiftedGeometricMG3D(self.A, m_grid)

        # Operator-agnostic spectral enclosure via Gershgorin + MG-PCG inverse power (zero fine LU!)
        abs_row = np.asarray(np.abs(self.A).sum(axis=1)).ravel()
        self.lam_hi = float(np.max(abs_row))
        A0, M0_apply = self.mg.make_shifted_vcycle(0.0)
        rng = np.random.default_rng(7)
        v = rng.standard_normal((self.n, 1))
        v /= np.linalg.norm(v)
        for _ in range(15):
            w, _, _ = batched_pcg(A0, v, M0_apply, rtol=1e-9, maxiter=60)
            v = w / np.linalg.norm(w)
        v1 = v[:, 0]
        Av = self.A @ v1
        rq = float(np.dot(v1, Av))
        res_ev = float(np.linalg.norm(Av - rq * v1))
        self.lam_lo = max(rq - res_ev, 1e-12 * self.lam_hi)
        self.kappa = self.lam_hi / self.lam_lo

        k_init = max(
            8,
            int(math.ceil((math.log(16.0 * self.kappa) / (math.pi ** 2)) * math.log(10.0 / self.tol))),
        )
        self.shifts = np.geomspace(self.lam_lo / 16.0, 16.0 * self.lam_hi, k_init)
        self.shifted_ops = [self.mg.make_shifted_vcycle(float(sig)) for sig in self.shifts]

        u0_n = float(np.linalg.norm(self.u0))
        seed_mat = np.column_stack([self.B, self.u0 / u0_n]) if u0_n > 0.0 else self.B.copy()
        cols = [seed_mat[:, j] for j in range(seed_mat.shape[1])]
        self.total_cg_steps = 0
        for A_s, M_s in self.shifted_ops:
            X_b, its, _ = batched_pcg(A_s, seed_mat, M_s, rtol=min(self.tol * 1e-2, 1e-8), maxiter=60)
            self.total_cg_steps += its
            for j in range(X_b.shape[1]):
                cols.append(X_b[:, j])

        self._V = _ortho_cols(cols)
        self._AV = self.A @ self._V
        self._resolvent_AV: List[np.ndarray] = []
        self._resolvent_res_sq = np.zeros(len(self.shifts), dtype=np.float64)
        self.resolvent_err_bound = np.zeros(len(self.shifts), dtype=np.float64)
        for j_s, (A_s, M_s) in enumerate(self.shifted_ops):
            X_j, its, res_frob = batched_pcg(A_s, self._AV, M_s, rtol=min(self.tol * 1e-5, 1e-11), maxiter=100)
            self.total_cg_steps += its
            self._resolvent_AV.append(X_j)
            self._resolvent_res_sq[j_s] = res_frob * res_frob
            self.resolvent_err_bound[j_s] = res_frob / (self.lam_lo + float(self.shifts[j_s]))
        self._update_ritz_from_V()
        self.setup_ms = (time.perf_counter() - t0) * 1e3

    def _update_ritz_from_V(self) -> None:
        Av_mat = self._V.T @ self._AV
        Av_mat = 0.5 * (Av_mat + Av_mat.T)
        ew_v, ev_v = np.linalg.eigh(Av_mat)
        self.ew = np.maximum(ew_v, 1e-14)
        self._ev = ev_v
        self.Q = self._V @ ev_v
        self.QtB = self.Q.T @ self.B
        self.Qtu0 = self.Q.T @ self.u0
        self.AQ = self._AV @ ev_v
        self.resolvent_AQ = [R_av @ ev_v for R_av in self._resolvent_AV]

    def _enrich_basis_mg(self, E_op: np.ndarray) -> None:
        """Incremental zero-fine-LU closed-loop enrichment using existing MG-PCG operators."""
        U_res, svals, _ = np.linalg.svd(E_op, full_matrices=False)
        n_dir = min(3, int(np.sum(svals > 1e-3 * svals[0])))
        if n_dir == 0:
            return
        U_sub = U_res[:, :n_dir]
        stride = max(1, len(self.shifted_ops) // 5)
        candidates: List[np.ndarray] = []
        for A_s, M_s in self.shifted_ops[::stride]:
            X_u, its, _ = batched_pcg(A_s, U_sub, M_s, rtol=min(self.tol * 1e-2, 1e-8), maxiter=60)
            self.total_cg_steps += its
            for j in range(X_u.shape[1]):
                candidates.append(X_u[:, j])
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
        for j_s, (A_s, M_s) in enumerate(self.shifted_ops):
            X_new, its, res_new = batched_pcg(A_s, AV_new, M_s, rtol=min(self.tol * 1e-5, 1e-11), maxiter=100)
            self.total_cg_steps += its
            self._resolvent_AV[j_s] = np.hstack([self._resolvent_AV[j_s], X_new])
            self._resolvent_res_sq[j_s] += res_new * res_new
            self.resolvent_err_bound[j_s] = math.sqrt(self._resolvent_res_sq[j_s]) / (self.lam_lo + float(self.shifts[j_s]))
        self._update_ritz_from_V()

    def query_certified(
        self,
        t: np.ndarray,
        tau: np.ndarray,
        alpha: float,
        s: float,
        C: np.ndarray,
        soe: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        total_solve_ms = 0.0
        total_cert_ms = 0.0
        total_recon_ms = 0.0
        a1 = l1_initial_column(t, tau, alpha)

        for attempt in range(3):
            t1 = time.perf_counter()
            R_proj = C @ self.QtB.T
            Yq, trunc_res = solve_modal_soe_l1(t, tau, alpha, self.ew ** s, R_proj, self.Qtu0, soe)
            total_solve_ms += (time.perf_counter() - t1) * 1e3

            t3 = time.perf_counter()
            tau_pos = tau[1:]
            yhat_n = np.linalg.norm(Yq, axis=1)

            if abs(s - 1.0) < 1e-14:
                AsQ_approx = self.AQ
                delta_q = 0.0
                inexact_err = 0.0
            else:
                target_dq = max(0.05 * self.tol * (self.lam_lo ** s), 1e-12)
                c0, c1, w, delta_q, _ = fit_real_pole_rational_for_s(
                    s, self.shifts, self.lam_lo, self.lam_hi, target_delta=target_dq
                )
                AsQ_approx = c0 * self.Q + c1 * self.AQ
                for j_p in range(w.size):
                    if w[j_p] > 0.0:
                        AsQ_approx = AsQ_approx + w[j_p] * self.resolvent_AQ[j_p]
                inexact_err = float(np.dot(np.abs(w), self.resolvent_err_bound))

            E_op = AsQ_approx - self.Q * (self.ew ** s)[None, :]
            B_orth = self.B - self.Q @ self.QtB
            u0_orth_norm = float(np.linalg.norm(self.u0 - self.Q @ self.Qtu0))
            M_res = np.hstack([E_op, B_orth])
            _, R_qr = np.linalg.qr(M_res, mode="reduced")
            coeffs = np.hstack([Yq, -C])
            res_soe_n = np.linalg.norm(coeffs @ R_qr.T, axis=1)

            res_total = res_soe_n + (delta_q + inexact_err) * yhat_n + trunc_res + a1 * u0_orth_norm
            e_step = _solve_m_matrix_bound(t, tau, alpha, self.lam_lo ** s, res_total)
            denom_step = yhat_n - e_step
            b_step_rf = np.where(denom_step > 0.0, e_step / np.maximum(denom_step, 1e-30), np.inf)

            num_pref = np.sqrt(np.cumsum(tau_pos * (e_step ** 2)))
            den_pref = np.sqrt(np.cumsum(tau_pos * (yhat_n ** 2))) - num_pref
            b_prefix_rf = np.where(den_pref > 0.0, num_pref / np.maximum(den_pref, 1e-30), np.inf)
            max_rf_pref = float(np.max(b_prefix_rf))
            max_rf_step = float(np.max(b_step_rf))

            if (max_rf_pref > self.tol or max_rf_step > self.tol) and attempt < 2:
                self._enrich_basis_mg(E_op)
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
            "solve_ms": total_solve_ms,
            "recon_ms": total_recon_ms,
            "cert_ms": total_cert_ms,
            "query_total_ms": total_solve_ms + total_recon_ms + total_cert_ms,
            "delta_q": delta_q,
            "inexact_err": inexact_err,
            "max_rf_bound_prefix": max_rf_pref,
            "max_rf_bound_step": max_rf_step,
            "certified": certified,
            "status": "PASS_CERTIFIED" if certified else "FAIL_UNCERTIFIED",
        }


def run_suite_5a_large_2d() -> List[Dict[str, Any]]:
    alpha, g, N, T = 0.2, 9.0, 64, 1.0
    tol = 1e-6
    t, tau = build_power_graded_grid(T, N, g)
    soe = build_positive_soe_mixed_de(alpha, float(np.min(tau[1:])), float(t[-1]), tol * 1e-3)
    s_list = [1.0, 2.0 / 3.0, 1.0 / 8.0]
    s_scan_20 = np.linspace(0.15, 0.95, 20)

    rows: List[Dict[str, Any]] = []
    for nx in [64, 128]:
        print(f"[Suite 5A] Running 2D {nx}x{nx}...", flush=True)
        A = build_2d_varcoeff_discontinuous(nx, contrast=100.0)[0]
        n = A.shape[0]
        B, C, u0 = make_general_forcing_and_u0(n, N, rank=2, seed=42)

        b3 = run_b3_fast_soe_grouped_lu_s1(A, t, tau, alpha, B, C, u0, tol=tol)
        b4 = run_b4_per_s_bura_rksm_baseline(A, t, tau, alpha, s_list, B, C, u0, tol=tol)
        b4_per_q_ms = sum(b4["per_s"][s]["wall_ms"] for s in s_list) / 3.0
        b4_setup_ms = b4["total_ms"] - sum(b4["per_s"][s]["wall_ms"] for s in s_list)
        b4_lu_per_q = (b4["total_real_lu"] - 1) / 3.0

        v7 = V7GeneralSharedTableSolver(A, B, u0, tol=tol)
        v7_3q_ms = 0.0
        v7_cert_3 = True
        s1_diff_vs_b3 = 0.0
        for s in s_list:
            res = v7.query_certified(t, tau, alpha, s, C, soe=soe)
            v7_3q_ms += res["query_total_ms"]
            v7_cert_3 = v7_cert_3 and res["certified"]
            if abs(s - 1.0) < 1e-12:
                diff = np.linalg.norm(res["Y"] - b3["Y"], axis=1)
                refn = np.linalg.norm(b3["Y"], axis=1)
                s1_diff_vs_b3 = float(np.max(diff / np.maximum(refn, 1e-30)))

        t_q20 = time.perf_counter()
        cert_20 = 0
        for s in s_scan_20:
            res = v7.query_certified(t, tau, alpha, float(s), C, soe=soe)
            if res["certified"]:
                cert_20 += 1
        v7_20q_query_ms = (time.perf_counter() - t_q20) * 1e3
        v7_20q_total_ms = v7.setup_ms + v7_20q_query_ms
        b4_20q_est_ms = b4_setup_ms + b4_per_q_ms * 20.0

        rows.append({
            "grid": f"{nx}x{nx}",
            "n_dofs": n,
            "kappa": round(v7.kappa, 1),
            "b3_s1_only_ms": round(b3["wall_ms"], 2),
            "b4_3orders_ms": round(b4["total_ms"], 2),
            "b4_3orders_lu": b4["total_real_lu"],
            "v7_setup_ms": round(v7.setup_ms, 2),
            "v7_3orders_total_ms": round(v7.setup_ms + v7_3q_ms, 2),
            "v7_total_lu": v7.n_real_lu,
            "v7_3orders_certified": v7_cert_3,
            "v7_s1_rel_diff_vs_b3": s1_diff_vs_b3,
            "v7_20q_total_ms": round(v7_20q_total_ms, 2),
            "v7_20q_certified": f"{cert_20}/20",
            "b4_20q_est_ms": round(b4_20q_est_ms, 2),
            "b4_20q_est_lu": int(round(b4_lu_per_q * 20)),
            "speedup_3orders_vs_b4": round(b4["total_ms"] / (v7.setup_ms + v7_3q_ms), 2),
            "speedup_20q_vs_b4": round(b4_20q_est_ms / v7_20q_total_ms, 2),
        })
        del v7, b3, b4, A
        gc.collect()
    return rows


def run_suite_5b_3d_mg_vs_lu() -> List[Dict[str, Any]]:
    alpha, g, N, T = 0.2, 9.0, 64, 1.0
    tol = 1e-6
    t, tau = build_power_graded_grid(T, N, g)
    soe = build_positive_soe_mixed_de(alpha, float(np.min(tau[1:])), float(t[-1]), tol * 1e-3)
    s_list = [1.0, 2.0 / 3.0, 1.0 / 8.0]

    rows: List[Dict[str, Any]] = []
    for m_grid in [15, 19]:
        print(f"[Suite 5B] Running 3D {m_grid}^3...", flush=True)
        A = build_3d_discontinuous_spd(m_grid, contrast=25.0)
        n = A.shape[0]
        B, C, u0 = make_general_forcing_and_u0(n, N, rank=2, seed=99)

        t_lu1 = time.perf_counter()
        _ = spla.splu((A + 10.0 * sp.eye(n, format="csc")).tocsc())
        one_3d_splu_ms = (time.perf_counter() - t_lu1) * 1e3

        v7_lu = V7GeneralSharedTableSolver(A, B, u0, tol=tol)
        v7_lu_q_ms = 0.0
        v7_lu_cert = True
        lu_sols: Dict[float, np.ndarray] = {}
        for s in s_list:
            r = v7_lu.query_certified(t, tau, alpha, s, C, soe=soe)
            v7_lu_q_ms += r["query_total_ms"]
            v7_lu_cert = v7_lu_cert and r["certified"]
            lu_sols[s] = r["Y"]

        v7_mg = V7InexactMG3DSolver(A, m_grid, B, u0, tol=tol)
        v7_mg_q_ms = 0.0
        v7_mg_cert = True
        max_diff_mg_vs_lu = 0.0
        max_rf_mg = 0.0
        max_inexact = 0.0
        for s in s_list:
            r = v7_mg.query_certified(t, tau, alpha, s, C, soe=soe)
            v7_mg_q_ms += r["query_total_ms"]
            v7_mg_cert = v7_mg_cert and r["certified"]
            max_rf_mg = max(max_rf_mg, r["max_rf_bound_prefix"])
            max_inexact = max(max_inexact, r["inexact_err"])
            diff = np.linalg.norm(r["Y"] - lu_sols[s], axis=1)
            refn = np.linalg.norm(lu_sols[s], axis=1)
            max_diff_mg_vs_lu = max(max_diff_mg_vs_lu, float(np.max(diff / np.maximum(refn, 1e-30))))

        v7_lu_total = v7_lu.setup_ms + v7_lu_q_ms
        v7_mg_total = v7_mg.setup_ms + v7_mg_q_ms

        rows.append({
            "grid": f"{m_grid}^3",
            "n_dofs": n,
            "kappa": round(v7_lu.kappa, 1),
            "single_3d_splu_ms": round(one_3d_splu_ms, 2),
            "v7_splu_n_lu": v7_lu.n_real_lu,
            "v7_splu_setup_ms": round(v7_lu.setup_ms, 2),
            "v7_splu_3orders_total_ms": round(v7_lu_total, 2),
            "v7_splu_certified": v7_lu_cert,
            "v7_mg_fine_lu": 0,
            "v7_mg_setup_ms": round(v7_mg.setup_ms, 2),
            "v7_mg_3orders_total_ms": round(v7_mg_total, 2),
            "v7_mg_total_cg_steps": v7_mg.total_cg_steps,
            "v7_mg_certified": v7_mg_cert,
            "v7_mg_max_rf_bound": max_rf_mg,
            "v7_mg_max_inexact_err": max_inexact,
            "v7_mg_max_rel_diff_vs_splu": max_diff_mg_vs_lu,
            "speedup_mg_vs_splu_3orders": round(v7_lu_total / v7_mg_total, 2),
        })
        del v7_lu, v7_mg, lu_sols, A
        gc.collect()
    return rows


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "suite_5a_large_2d": run_suite_5a_large_2d(),
        "suite_5b_3d_mg_vs_lu": run_suite_5b_3d_mg_vs_lu(),
    }
    results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = Path(__file__).resolve().parent / "results_large_scale_3d.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

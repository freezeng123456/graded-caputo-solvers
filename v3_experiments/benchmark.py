"""
Comprehensive Single-Threaded Benchmark & Verification Suite (v3)
=================================================================
Run with:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from decimal import Decimal, getcontext
from typing import Any, Dict, List

# Enforce single-threaded BLAS before importing numpy/scipy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.special import gamma

from improved_algo import (
    build_graded_mesh,
    build_mms_weakly_singular_problem,
    build_nonseparable_step_problem,
    build_separable_step_problem,
    build_soe_mixed_de,
    exact_l1_weights_row,
    naive_l1_weights_row,
    solve_2d_direct_l1_lu,
    solve_2d_v3_block_rksm_soe,
    solve_2d_v3_grouped_lu_soe,
    verify_soe_kernel_error,
)


def decimal_l1_weights_row(N: int, g: int, k: int, beta_str: str, T: float = 1.0) -> np.ndarray:
    """60-digit Decimal ground truth for exact L1 weights a_{k, j}, j=1..k."""
    getcontext().prec = 60
    beta_d = Decimal(beta_str)
    one_m_b = Decimal(1) - beta_d
    g2b = Decimal(str(gamma(2.0 - float(beta_str))))
    T_d = Decimal(str(T))
    N_d = Decimal(N)

    t_d = [T_d * ((Decimal(i) / N_d) ** g) for i in range(k + 1)]
    t_k = t_d[k]
    a_ref = np.empty(k, dtype=np.float64)
    for j in range(1, k + 1):
        dt_j = t_d[j] - t_d[j - 1]
        d1 = t_k - t_d[j - 1]
        d2 = t_k - t_d[j]
        num = (d1 ** one_m_b) - (d2 ** one_m_b if d2 > 0 else Decimal(0))
        a_ref[j - 1] = float(num / (g2b * dt_j))
    return a_ref


def run_exp1_v2_regression() -> Dict[str, Any]:
    """Experiment 1: Cancellation-free L1 weights & Mixed-DE SOE kernel guard."""
    N, g, k = 512, 14, 512
    t, dt = build_graded_mesh(N, g, T=1.0)
    a_ref = decimal_l1_weights_row(N, g, k, "0.1", T=1.0)
    a_v3 = exact_l1_weights_row(t, dt, k, 0.1, g=g)
    a_naive = naive_l1_weights_row(t, dt, k, 0.1)

    l1_guard = {
        "beta": 0.1,
        "g": g,
        "N": N,
        "naive_zero_count": int(np.sum(a_naive == 0.0)),
        "naive_max_rel_err": float(np.max(np.abs(a_naive - a_ref) / np.abs(a_ref))),
        "v3_zero_count": int(np.sum(a_v3 == 0.0)),
        "v3_max_rel_err": float(np.max(np.abs(a_v3 - a_ref) / np.abs(a_ref))),
    }

    soe_kernels = []
    for beta in [0.2, 0.5, 0.8]:
        for gg in [1, 6, 12]:
            _, dt_k = build_graded_mesh(2048, gg, T=1.0)
            s, w = build_soe_mixed_de(beta, float(dt_k[0]), T=1.0, tol=1e-9)
            kerr = verify_soe_kernel_error(s, w, beta, float(dt_k[0]), T=1.0)
            soe_kernels.append({
                "beta": beta,
                "g": gg,
                "N": 2048,
                "dt_min": float(dt_k[0]),
                "n_exp": int(len(s)),
                "kernel_max_rel_err": kerr,
            })

    return {"l1_cancellation_guard": l1_guard, "soe_kernels_N2048": soe_kernels}


def run_exp2_mms_verification() -> Dict[str, Any]:
    """
    Experiment 2: Independent Manufactured Solution (MMS) with t^beta weak
    singularity on smooth 25:1 variable-coefficient Robin + non-homogeneous
    Dirichlet 2D PDE.
    """
    # 2A: Spatial O(h^2) convergence across M in {16, 32, 64, 100} at N=256, g=6, beta=0.5
    spatial_rows = []
    Ms = [16, 32, 64, 100]
    t, dt = build_graded_mesh(256, 6.0, T=1.0)
    for M in Ms:
        prob = build_mms_weakly_singular_problem(M, beta=0.5, gamma_robin=2.0)
        u_ex = prob["u_exact_fn"](1.0)
        norm_ex = float(np.linalg.norm(u_ex))

        u_v3, st_v3 = solve_2d_v3_grouped_lu_soe(
            prob["A"], prob["u0"], t, dt, 0.5, prob["rhs_vec_fn"],
            lam_min_est=float(prob["bc_info"]["c_min"]),
        )
        err_v3_ex = float(np.linalg.norm(u_v3 - u_ex) / norm_ex)
        row_sp: Dict[str, Any] = {
            "M": M,
            "dof": M * M,
            "h": 1.0 / M,
            "sym_err": float(prob["bc_info"]["sym_err"]),
            "v3_vs_exact_rel_L2": err_v3_ex,
            "fallback_steps": int(st_v3["fallback_steps"]),
            "local_window_K0": int(st_v3["local_window_K0"]),
            "n_lu_v3": int(st_v3["n_lu_factors"]),
            "time_v3_s": float(st_v3["time_total_s"]),
        }
        if M <= 64:
            u_dir, st_dir = solve_2d_direct_l1_lu(
                prob["A"], prob["u0"], t, dt, 0.5, prob["rhs_vec_fn"], g=6.0
            )
            row_sp["direct_vs_exact_rel_L2"] = float(np.linalg.norm(u_dir - u_ex) / norm_ex)
            row_sp["v3_vs_direct_rel_L2"] = float(np.linalg.norm(u_v3 - u_dir) / np.linalg.norm(u_dir))
            row_sp["n_lu_direct"] = int(st_dir["n_lu_factors"])
            row_sp["time_direct_s"] = float(st_dir["time_total_s"])
        spatial_rows.append(row_sp)

    for i in range(1, len(spatial_rows)):
        r_prev, r_curr = spatial_rows[i - 1], spatial_rows[i]
        order = math.log(r_prev["v3_vs_exact_rel_L2"] / r_curr["v3_vs_exact_rel_L2"]) / math.log(
            r_prev["h"] / r_curr["h"]
        )
        r_curr["empirical_spatial_order"] = round(order, 3)

    # 2B: Temporal convergence with t^beta weak singularity (M=64)
    temporal_rows = []
    M_t = 64
    for beta in [0.2, 0.5, 0.8]:
        prob = build_mms_weakly_singular_problem(M_t, beta=beta, gamma_robin=2.0)
        u_ex = prob["u_exact_fn"](1.0)
        norm_ex = float(np.linalg.norm(u_ex))
        for g in [1, 6, 12]:
            for N in [32, 64, 128, 256]:
                t_n, dt_n = build_graded_mesh(N, float(g), T=1.0)
                u_v3, st_v3 = solve_2d_v3_grouped_lu_soe(
                    prob["A"], prob["u0"], t_n, dt_n, beta, prob["rhs_vec_fn"],
                    lam_min_est=float(prob["bc_info"]["c_min"]),
                    u_exact_fn=prob["u_exact_fn"],
                )
                err_v3_ex = float(np.linalg.norm(u_v3 - u_ex) / norm_ex)
                row: Dict[str, Any] = {
                    "M": M_t,
                    "beta": beta,
                    "g": g,
                    "N": N,
                    "v3_vs_exact_rel_L2": err_v3_ex,
                    "v3_vs_exact_max_time_rel_L2": float(st_v3["max_time_rel_L2_err"]),
                    "fallback_steps": int(st_v3["fallback_steps"]),
                    "local_window_K0": int(st_v3["local_window_K0"]),
                    "n_lu_v3": int(st_v3["n_lu_factors"]),
                    "time_v3_s": float(st_v3["time_total_s"]),
                }
                if N == 64:
                    u_dir, _ = solve_2d_direct_l1_lu(
                        prob["A"], prob["u0"], t_n, dt_n, beta, prob["rhs_vec_fn"], g=float(g)
                    )
                    row["v3_vs_direct_rel_L2"] = float(
                        np.linalg.norm(u_v3 - u_dir) / np.linalg.norm(u_dir)
                    )
                temporal_rows.append(row)

    return {
        "spatial_convergence_beta05_g6_N256": spatial_rows,
        "temporal_weak_singularity_M64": temporal_rows,
    }


def _eval_nonseparable_case(
    prob: Dict[str, Any],
    M: int,
    beta: float,
    g: int,
    N: int,
) -> Dict[str, Any]:
    t, dt = build_graded_mesh(N, float(g), T=1.0)
    u_dir, st_dir = solve_2d_direct_l1_lu(
        prob["A"], prob["u0"], t, dt, beta, prob["rhs_vec_fn"], g=float(g)
    )
    u_v3, st_v3 = solve_2d_v3_grouped_lu_soe(
        prob["A"], prob["u0"], t, dt, beta, prob["rhs_vec_fn"],
        lam_min_est=float(prob["bc_info"]["c_min"]),
    )
    rel_err = float(np.linalg.norm(u_v3 - u_dir) / np.linalg.norm(u_dir))
    t_dir = float(st_dir["time_total_s"])
    t_v3 = float(st_v3["time_total_s"])
    return {
        "M": M,
        "dof": M * M,
        "beta": beta,
        "g": g,
        "N": N,
        "sym_err": float(prob["bc_info"]["sym_err"]),
        "n_exp": int(st_v3["n_exp"]),
        "n_exp_avg_active": round(float(st_v3["n_exp_avg_active"]), 2),
        "fallback_steps": int(st_v3["fallback_steps"]),
        "local_window_K0": int(st_v3["local_window_K0"]),
        "n_lu_direct": int(st_dir["n_lu_factors"]),
        "n_lu_v3": int(st_v3["n_lu_factors"]),
        "diag_fast_steps": int(st_v3["diag_fast_steps"]),
        "avg_pcg_iters": round(float(st_v3["avg_pcg_iters"]), 2),
        "v3_vs_direct_rel_L2": rel_err,
        "time_direct_s": t_dir,
        "time_v3_setup_s": float(st_v3["time_setup_s"]),
        "time_v3_step_s": float(st_v3["time_step_s"]),
        "time_v3_total_s": t_v3,
        "speedup_total": t_dir / max(t_v3, 1e-12),
    }


def _compute_slopes(records: List[Dict[str, Any]], M: int) -> List[Dict[str, Any]]:
    slopes = []
    pairs = sorted({(r["beta"], r["g"]) for r in records if r["M"] == M})
    for beta, g in pairs:
        sub = [r for r in records if r["M"] == M and r["beta"] == beta and r["g"] == g]
        sub.sort(key=lambda r: r["N"])
        if len(sub) < 3:
            continue
        Ns = np.array([r["N"] for r in sub], dtype=np.float64)
        log_N = np.log(Ns)
        s_dir = float(np.polyfit(log_N, np.log([r["time_direct_s"] for r in sub]), 1)[0])
        s_v3 = float(np.polyfit(log_N, np.log([r["time_v3_total_s"] for r in sub]), 1)[0])
        slopes.append({
            "M": M,
            "beta": beta,
            "g": g,
            "Ns": [int(x) for x in Ns],
            "slope_direct": round(s_dir, 3),
            "slope_v3_total": round(s_v3, 3),
        })
    return slopes


def run_exp3_nonseparable_2d_sweep() -> Dict[str, Any]:
    """
    Experiment 3: 2D discontinuous 25:1 step-coefficient Robin + non-homogeneous
    Dirichlet PDE with genuinely non-separable f(x,y,t) across 32x32, 64x64,
    100x100 grids, N in {64, 256, 1024, 2048}, beta in {0.2, 0.5, 0.8}, g in {1, 6, 12}.
    """
    records: List[Dict[str, Any]] = []

    # 3A: 32x32 sweep (26 cases: full N in {64,256,1024,2048} for beta=0.5, all g;
    #     plus beta={0.2,0.8} across all g at N in {64,256} and g=12 at N=1024)
    print("  [3A] 32x32 grid sweep (26 cases)...")
    prob32 = build_nonseparable_step_problem(32)
    for g in [1, 6, 12]:
        for N in [64, 256, 1024, 2048]:
            rec = _eval_nonseparable_case(prob32, 32, 0.5, g, N)
            records.append(rec)
    for beta in [0.2, 0.8]:
        for g in [1, 6, 12]:
            for N in [64, 256]:
                rec = _eval_nonseparable_case(prob32, 32, beta, g, N)
                records.append(rec)
        rec = _eval_nonseparable_case(prob32, 32, beta, 12, 1024)
        records.append(rec)
    print(f"       32x32 done ({len(records)} cases).")

    # 3B: 64x64 sweep (11 cases)
    print("  [3B] 64x64 grid sweep (11 cases)...")
    prob64 = build_nonseparable_step_problem(64)
    for g, Ns in [(1, [64, 256, 1024, 2048]), (6, [64, 256]), (12, [64, 256, 1024])]:
        for N in Ns:
            rec = _eval_nonseparable_case(prob64, 64, 0.5, g, N)
            records.append(rec)
            print(
                f"       64x64  beta=0.5 g={g:2d} N={N:4d}: "
                f"dir={rec['time_direct_s']:.2f}s, v3={rec['time_v3_total_s']:.2f}s, "
                f"speedup={rec['speedup_total']:.2f}x, err={rec['v3_vs_direct_rel_L2']:.2e}"
            )
    for beta in [0.2, 0.8]:
        rec = _eval_nonseparable_case(prob64, 64, beta, 12, 256)
        records.append(rec)

    # 3C: 100x100 sweep (10 cases)
    print("  [3C] 100x100 grid sweep (10 cases)...")
    prob100 = build_nonseparable_step_problem(100)
    for g, Ns in [(1, [64, 256, 1024, 2048]), (6, [64, 256]), (12, [64, 256])]:
        for N in Ns:
            rec = _eval_nonseparable_case(prob100, 100, 0.5, g, N)
            records.append(rec)
            print(
                f"       100x100 beta=0.5 g={g:2d} N={N:4d}: "
                f"dir={rec['time_direct_s']:.2f}s, v3={rec['time_v3_total_s']:.2f}s, "
                f"speedup={rec['speedup_total']:.2f}x, err={rec['v3_vs_direct_rel_L2']:.2e}"
            )
    for beta in [0.2, 0.8]:
        rec = _eval_nonseparable_case(prob100, 100, beta, 12, 64)
        records.append(rec)

    slopes = (
        _compute_slopes(records, 32)
        + _compute_slopes(records, 64)
        + _compute_slopes(records, 100)
    )
    return {"records": records, "complexity_slopes": slopes}


def run_exp4_separable_rksm_comparison() -> Dict[str, Any]:
    """
    Experiment 4: Separable 25:1 step-coefficient Robin + Dirichlet PDE comparing
    Direct-LU-L1 vs v3 Grouped-LU-SOE vs v3 Adaptive Block-RKSM-SOE.
    """
    # Exact 3-way cases (including Direct-LU-L1)
    cases = [
        (64, 0.5, 1, 256),
        (64, 0.5, 6, 256),
        (64, 0.5, 12, 256),
        (64, 0.2, 12, 256),
        (64, 0.8, 12, 256),
        (64, 0.5, 12, 1024),
        (100, 0.5, 12, 256),
    ]
    probs = {64: build_separable_step_problem(64), 100: build_separable_step_problem(100)}
    rows = []
    for M, beta, g, N in cases:
        prob = probs[M]
        t, dt = build_graded_mesh(N, float(g), T=1.0)
        u_dir, st_dir = solve_2d_direct_l1_lu(
            prob["A"], prob["u0"], t, dt, beta, prob["rhs_vec_fn"], g=float(g)
        )
        u_glu, st_glu = solve_2d_v3_grouped_lu_soe(
            prob["A"], prob["u0"], t, dt, beta, prob["rhs_vec_fn"],
            lam_min_est=float(prob["bc_info"]["c_min"]),
        )
        u_rk, st_rk = solve_2d_v3_block_rksm_soe(
            prob["A"], prob["u0"], t, dt, beta,
            prob["separable_spatial"], prob["separable_temporal"],
            g=float(g),
            lam_min_floor=float(prob["bc_info"]["c_min"]),
        )
        norm_dir = float(np.linalg.norm(u_dir))
        err_glu = float(np.linalg.norm(u_glu - u_dir) / norm_dir)
        err_rk = float(np.linalg.norm(u_rk - u_dir) / norm_dir)
        t_dir = float(st_dir["time_total_s"])
        t_glu = float(st_glu["time_total_s"])
        t_rk = float(st_rk["time_total_s"])
        row = {
            "M": M,
            "dof": M * M,
            "beta": beta,
            "g": g,
            "N": N,
            "time_direct_s": t_dir,
            "n_lu_direct": int(st_dir["n_lu_factors"]),
            "time_glu_s": t_glu,
            "n_lu_glu": int(st_glu["n_lu_factors"]),
            "err_glu_vs_direct": err_glu,
            "speedup_glu": t_dir / max(t_glu, 1e-12),
            "time_rksm_s": t_rk,
            "n_poles_rksm": int(st_rk["n_poles"]),
            "subspace_dim_rksm": int(st_rk["subspace_dim"]),
            "pde_res_rksm": float(st_rk["pde_residual_rel"]),
            "err_rksm_vs_direct": err_rk,
            "speedup_rksm": t_dir / max(t_rk, 1e-12),
            "fallback_steps_glu": int(st_glu["fallback_steps"]),
            "fallback_steps_rksm": int(st_rk["fallback_steps"]),
            "local_window_K0": 1,
        }
        rows.append(row)
        print(
            f"  Sep {M:3d}x{M:<3d} beta={beta} g={g:2d} N={N:4d}: "
            f"dir={t_dir:.2f}s | glu={t_glu:.2f}s ({row['speedup_glu']:.2f}x, err={err_glu:.2e}) | "
            f"rksm={t_rk:.2f}s ({row['speedup_rksm']:.2f}x, err={err_rk:.2e})"
        )

    # Large-scale 100x100, N=2048, g=12 cross-check (v3-GLU vs v3-RKSM)
    prob100 = probs[100]
    t_big, dt_big = build_graded_mesh(2048, 12.0, T=1.0)
    u_glu_big, st_glu_big = solve_2d_v3_grouped_lu_soe(
        prob100["A"], prob100["u0"], t_big, dt_big, 0.5, prob100["rhs_vec_fn"],
        lam_min_est=float(prob100["bc_info"]["c_min"]),
    )
    u_rk_big, st_rk_big = solve_2d_v3_block_rksm_soe(
        prob100["A"], prob100["u0"], t_big, dt_big, 0.5,
        prob100["separable_spatial"], prob100["separable_temporal"],
        g=12.0,
        lam_min_floor=float(prob100["bc_info"]["c_min"]),
    )
    cross_err = float(np.linalg.norm(u_rk_big - u_glu_big) / np.linalg.norm(u_glu_big))
    large_scale_100x100_N2048 = {
        "M": 100,
        "dof": 10000,
        "beta": 0.5,
        "g": 12,
        "N": 2048,
        "time_glu_s": float(st_glu_big["time_total_s"]),
        "n_lu_glu": int(st_glu_big["n_lu_factors"]),
        "avg_pcg_iters_glu": round(float(st_glu_big["avg_pcg_iters"]), 2),
        "time_rksm_s": float(st_rk_big["time_total_s"]),
        "n_poles_rksm": int(st_rk_big["n_poles"]),
        "subspace_dim_rksm": int(st_rk_big["subspace_dim"]),
        "pde_res_rksm": float(st_rk_big["pde_residual_rel"]),
        "rksm_vs_glu_rel_L2": cross_err,
        "rksm_over_glu_speedup": float(st_glu_big["time_total_s"]) / max(float(st_rk_big["time_total_s"]), 1e-12),
        "fallback_steps_glu": int(st_glu_big["fallback_steps"]),
        "fallback_steps_rksm": int(st_rk_big["fallback_steps"]),
        "local_window_K0": 1,
    }
    print(
        f"  Sep 100x100 beta=0.5 g=12 N=2048 (v3-GLU vs v3-RKSM): "
        f"glu={large_scale_100x100_N2048['time_glu_s']:.2f}s (lu={large_scale_100x100_N2048['n_lu_glu']}) | "
        f"rksm={large_scale_100x100_N2048['time_rksm_s']:.2f}s (poles={large_scale_100x100_N2048['n_poles_rksm']}, "
        f"cross_err={cross_err:.2e}, pde_res={large_scale_100x100_N2048['pde_res_rksm']:.2e})"
    )
    return {"cases": rows, "large_scale_100x100_N2048": large_scale_100x100_N2048}


def run_assertions(payload: Dict[str, Any]) -> Dict[str, bool]:
    """Hard v3 verification assertions."""
    checks: Dict[str, bool] = {}

    checks["single_threaded_blas"] = os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    assert checks["single_threaded_blas"], "OPENBLAS_NUM_THREADS must be 1"

    l1 = payload["exp1_v2_regression"]["l1_cancellation_guard"]
    checks["l1_cancellation_exact"] = (l1["v3_zero_count"] == 0 and l1["v3_max_rel_err"] < 1e-13)
    assert checks["l1_cancellation_exact"], f"L1 cancellation guard failed: {l1}"

    soe_k = payload["exp1_v2_regression"]["soe_kernels_N2048"]
    checks["soe_kernels_lt_1e-9"] = all(r["kernel_max_rel_err"] < 1e-9 for r in soe_k)
    assert checks["soe_kernels_lt_1e-9"], "SOE kernel error >= 1e-9"

    sp_mms = payload["exp2_mms"]["spatial_convergence_beta05_g6_N256"]
    checks["operator_strictly_symmetric"] = all(r["sym_err"] == 0.0 for r in sp_mms)
    orders = [r["empirical_spatial_order"] for r in sp_mms[1:]]
    checks["mms_spatial_second_order"] = all(1.90 < o < 2.10 for o in orders)
    assert checks["operator_strictly_symmetric"], "Operator asymmetry detected"
    assert checks["mms_spatial_second_order"], f"Spatial order out of bounds: {orders}"

    tm_mms = payload["exp2_mms"]["temporal_weak_singularity_M64"]
    err_b02_g1 = next(r["v3_vs_exact_max_time_rel_L2"] for r in tm_mms if r["beta"] == 0.2 and r["g"] == 1 and r["N"] == 256)
    err_b02_g12 = next(r["v3_vs_exact_max_time_rel_L2"] for r in tm_mms if r["beta"] == 0.2 and r["g"] == 12 and r["N"] == 256)
    checks["mms_graded_beats_uniform_weak_singularity"] = (err_b02_g1 / err_b02_g12) > 10.0
    assert checks["mms_graded_beats_uniform_weak_singularity"], (
        f"Graded mesh did not sufficiently beat uniform: g1={err_b02_g1}, g12={err_b02_g12}"
    )

    nonsep = payload["exp3_nonseparable_2d"]["records"]
    checks["all_nonsep_err_lt_1e-7"] = all(r["v3_vs_direct_rel_L2"] < 1e-7 for r in nonsep)
    checks["all_nonsep_zero_fallback_K0_1"] = all(
        r["fallback_steps"] == 0 and r["local_window_K0"] == 1 for r in nonsep
    )
    assert checks["all_nonsep_err_lt_1e-7"], "At least one non-separable v3 run exceeded 1e-7 error"
    assert checks["all_nonsep_zero_fallback_K0_1"], "Non-zero fallback or K0 != 1 detected"

    sep = payload["exp4_separable_rksm"]["cases"]
    big = payload["exp4_separable_rksm"]["large_scale_100x100_N2048"]
    checks["all_sep_glu_and_rksm_err_lt_1e-7"] = (
        all(r["err_glu_vs_direct"] < 1e-7 and r["err_rksm_vs_direct"] < 1e-7 for r in sep)
        and big["rksm_vs_glu_rel_L2"] < 1e-7
    )
    checks["all_sep_zero_fallback"] = (
        all(r["fallback_steps_glu"] == 0 and r["fallback_steps_rksm"] == 0 for r in sep)
        and big["fallback_steps_glu"] == 0
        and big["fallback_steps_rksm"] == 0
    )
    assert checks["all_sep_glu_and_rksm_err_lt_1e-7"], "Separable solver exceeded 1e-7 error"
    assert checks["all_sep_zero_fallback"], "Separable solver non-zero fallback"

    # Real wall-clock speedup checks
    r100_g12 = next(r for r in nonsep if r["M"] == 100 and r["beta"] == 0.5 and r["g"] == 12 and r["N"] == 256)
    r64_rk = next(r for r in sep if r["M"] == 64 and r["beta"] == 0.5 and r["g"] == 12 and r["N"] == 1024)
    checks["real_speedup_100x100_N256_g12_nonsep"] = r100_g12["speedup_total"] > 3.0
    checks["real_speedup_64x64_N1024_g12_rksm"] = r64_rk["speedup_rksm"] > 20.0
    assert checks["real_speedup_100x100_N256_g12_nonsep"], f"Nonsep speedup too low: {r100_g12}"
    assert checks["real_speedup_64x64_N1024_g12_rksm"], f"RKSM speedup too low: {r64_rk}"

    return checks


def main() -> None:
    t_all = time.perf_counter()
    print("=== Running Graded-Mesh Caputo Solvers v3 Benchmark (Single-Threaded) ===")
    print(f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}")

    payload: Dict[str, Any] = {
        "metadata": {
            "version": "v3",
            "date": "2026-12-15",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        }
    }

    print("[1/4] Running v2 regression guard (L1 cancellation + SOE kernels)...")
    payload["exp1_v2_regression"] = run_exp1_v2_regression()

    print("[2/4] Running independent MMS verification (smooth 25:1 varcoeff + t^beta)...")
    payload["exp2_mms"] = run_exp2_mms_verification()

    print("[3/4] Running 2D discontinuous 25:1 step non-separable sweep (32/64/100)...")
    payload["exp3_nonseparable_2d"] = run_exp3_nonseparable_2d_sweep()

    print("[4/4] Running 2D separable step 3-way comparison (Direct vs GLU vs Block-RKSM)...")
    payload["exp4_separable_rksm"] = run_exp4_separable_rksm_comparison()

    print("[ASSERT] Verifying all v3 hard assertions...")
    payload["assertions"] = run_assertions(payload)
    payload["metadata"]["total_benchmark_wall_s"] = round(time.perf_counter() - t_all, 2)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nALL v3 ASSERTIONS PASSED in {payload['metadata']['total_benchmark_wall_s']:.1f}s!")
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()

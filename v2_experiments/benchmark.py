"""
Comprehensive Single-Threaded Benchmark & Adversarial Regression Suite (v2)
===========================================================================
Run with:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
from dataclasses import asdict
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
    build_laplacian_2d,
    build_rksm_basis,
    build_soe_jzzz_log_gl,
    build_soe_mixed_de,
    dst2_ortho,
    exact_l1_weights_row,
    make_smooth_initial_condition,
    naive_l1_weights_row,
    solve_2d_benchmark_case,
    solve_direct_l1_modes,
    solve_soe_l1_modes,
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


def run_l1_cancellation_regression() -> Dict[str, Any]:
    """Experiment 1: Verify cancellation-free L1 weights vs 60-digit Decimal & naive."""
    results = {}
    for beta_str in ["0.1", "0.95"]:
        beta = float(beta_str)
        N, g, k = 512, 14, 512
        t, dt = build_graded_mesh(N, g, T=1.0)
        a_ref = decimal_l1_weights_row(N, g, k, beta_str, T=1.0)
        a_v2 = exact_l1_weights_row(t, dt, k, beta, g=g)
        a_naive = naive_l1_weights_row(t, dt, k, beta)

        rel_v2 = np.abs(a_v2 - a_ref) / np.abs(a_ref)
        rel_naive = np.abs(a_naive - a_ref) / np.abs(a_ref)

        # Prefix sum (first 128 weights, where r = dt_j / (t_k - t_{j-1}) is tiny)
        pref_ref = float(np.sum(a_ref[:128]))
        pref_v2 = float(np.sum(a_v2[:128]))
        pref_naive = float(np.sum(a_naive[:128]))

        results[f"beta_{beta_str}_g14_N512"] = {
            "beta": beta,
            "g": g,
            "N": N,
            "k": k,
            "dt_min": float(dt[0]),
            "naive_zero_count": int(np.sum(a_naive == 0.0)),
            "naive_max_pointwise_rel_err": float(np.max(rel_naive)),
            "naive_prefix128_rel_err": abs(pref_naive - pref_ref) / abs(pref_ref),
            "v2_zero_count": int(np.sum(a_v2 == 0.0)),
            "v2_max_pointwise_rel_err": float(np.max(rel_v2)),
            "v2_prefix128_rel_err": abs(pref_v2 - pref_ref) / abs(pref_ref),
        }
    return results


def run_soe_ablation_and_pruning_test() -> Dict[str, Any]:
    """Experiment 2: Compare Mixed-DE vs JZZZ Log-GL & verify beta=0.95 pruning fix."""
    betas = [0.1, 0.3, 0.5, 0.8, 0.95]
    gs = [1, 6, 10, 14]
    N = 512
    tol = 1e-9
    table = []
    for beta in betas:
        for g in gs:
            dt_min = (1.0 / N) ** g
            s_de, w_de = build_soe_mixed_de(beta, dt_min, T=1.0, tol=tol)
            err_de = verify_soe_kernel_error(s_de, w_de, beta, dt_min, T=1.0)

            s_gl, w_gl = build_soe_jzzz_log_gl(beta, dt_min, T=1.0, tol=tol)
            err_gl = verify_soe_kernel_error(s_gl, w_gl, beta, dt_min, T=1.0)

            entry = {
                "beta": beta,
                "g": g,
                "N": N,
                "dt_min": dt_min,
                "mixed_de_n_exp": int(len(s_de)),
                "mixed_de_max_rel_err": err_de,
                "jzzz_log_gl_n_exp": int(len(s_gl)),
                "jzzz_log_gl_max_rel_err": err_gl,
                "node_reduction_ratio": float(len(s_gl) / len(s_de)),
            }
            # Demonstrate broken v1 relative-max pruning at beta=0.95, g=14
            if beta == 0.95 and g == 14:
                bad_mask = w_de > 1e-15 * np.max(w_de)
                err_bad = verify_soe_kernel_error(s_de[bad_mask], w_de[bad_mask], beta, dt_min, T=1.0)
                entry["v1_bad_pruning_kept_nodes"] = int(np.sum(bad_mask))
                entry["v1_bad_pruning_max_rel_err"] = err_bad
                entry["v1_vs_v2_error_blowup_factor"] = float(err_bad / max(err_de, 1e-16))
            table.append(entry)
    return {"tol": tol, "N": N, "comparisons": table}


def run_full_boundary_sweep() -> Dict[str, Any]:
    """
    Experiment 3: Full single-threaded sweep over:
      beta in {0.1, 0.3, 0.5, 0.8, 0.95}
      g    in {1, 6, 10, 14}
      N    in {64, 256, 512, 1024, 2048, 4096}
    using a 20-mode stiff spectrum matching the 70x70 2D Laplacian [20, 40000].
    """
    betas = [0.1, 0.3, 0.5, 0.8, 0.95]
    gs = [1, 6, 10, 14]
    Ns = [64, 256, 512, 1024, 2048, 4096]
    tol = 1e-9

    # 20-mode stiff system spanning [20, 40000]
    m_modes = 20
    lam = np.geomspace(20.0, 40000.0, m_modes)
    u0 = np.power(np.arange(1, m_modes + 1, dtype=np.float64), -1.5)
    u0 /= np.linalg.norm(u0)

    # Warmup JIT/BLAS caches once
    t_w, dt_w = build_graded_mesh(64, 1.0, T=1.0)
    solve_direct_l1_modes(lam, u0, t_w, dt_w, 0.5, g=1.0)
    solve_soe_l1_modes(lam, u0, t_w, dt_w, 0.5, tol=tol)

    records: List[Dict[str, Any]] = []
    for beta in betas:
        for g in gs:
            for N in Ns:
                t, dt = build_graded_mesh(N, g, T=1.0)
                u_dir, st_dir = solve_direct_l1_modes(lam, u0, t, dt, beta, g=g)
                u_soe, st_soe = solve_soe_l1_modes(lam, u0, t, dt, beta, tol=tol)

                rel_err = float(np.linalg.norm(u_soe - u_dir) / np.linalg.norm(u_dir))
                t_dir = float(st_dir["time_total_s"])
                t_soe_tot = float(st_soe["time_total_s"])
                t_soe_step = float(st_soe["time_step_s"])

                records.append({
                    "beta": beta,
                    "g": g,
                    "N": N,
                    "n_exp": int(st_soe["n_exp"]),
                    "n_exp_avg_active": round(float(st_soe["n_exp_avg_active"]), 2),
                    "fallback_steps": int(st_soe["fallback_steps"]),
                    "soe_rel_err": rel_err,
                    "time_direct_s": t_dir,
                    "time_soe_setup_s": float(st_soe["time_setup_s"]),
                    "time_soe_step_s": t_soe_step,
                    "time_soe_total_s": t_soe_tot,
                    "speedup_total": t_dir / max(t_soe_tot, 1e-12),
                    "speedup_step": t_dir / max(t_soe_step, 1e-12),
                })

    # Empirical complexity slopes on N in {256, 512, 1024, 2048, 4096}
    slope_Ns = np.array([256, 512, 1024, 2048, 4096], dtype=np.float64)
    log_N = np.log(slope_Ns)
    slopes = []
    for beta in betas:
        for g in gs:
            sub = [r for r in records if r["beta"] == beta and r["g"] == g and r["N"] >= 256]
            sub.sort(key=lambda r: r["N"])
            t_d = np.array([r["time_direct_s"] for r in sub])
            t_s_tot = np.array([r["time_soe_total_s"] for r in sub])
            t_s_step = np.array([r["time_soe_step_s"] for r in sub])

            slope_dir = float(np.polyfit(log_N, np.log(t_d), 1)[0])
            slope_soe_tot = float(np.polyfit(log_N, np.log(t_s_tot), 1)[0])
            slope_soe_step = float(np.polyfit(log_N, np.log(t_s_step), 1)[0])
            slopes.append({
                "beta": beta,
                "g": g,
                "slope_direct": round(slope_dir, 3),
                "slope_soe_total": round(slope_soe_tot, 3),
                "slope_soe_step": round(slope_soe_step, 3),
            })

    return {
        "m_modes": m_modes,
        "tol": tol,
        "records": records,
        "complexity_slopes": slopes,
    }


def run_2d_spatial_validation() -> Dict[str, Any]:
    """
    Experiment 4: 2D DST-I exact discrete reference & adaptive RKSM-SOE
    on 40x40 and 70x70 grids, plus a low-pole (under-resolved) ablation on 70x70
    to expose why v1's same-subspace check masked spatial error.
    """
    cases = [
        {"M": 40, "beta": 0.5, "g": 6.0, "N": 256},
        {"M": 70, "beta": 0.5, "g": 6.0, "N": 256},
        {"M": 70, "beta": 0.1, "g": 14.0, "N": 256},
        {"M": 70, "beta": 0.95, "g": 14.0, "N": 256},
    ]
    results = []
    for c in cases:
        res = solve_2d_benchmark_case(
            M=c["M"],
            beta=c["beta"],
            g=c["g"],
            N=c["N"],
            T=1.0,
            tol_soe=1e-9,
            target_total_tol=1e-6,
            min_poles=10,
            max_poles=28,
        )
        results.append(asdict(res))

    # Under-resolved 70x70 ablation (only 6 poles) to show v1's blind spot
    M = 70
    beta, g, N = 0.5, 6.0, 256
    A, lam = build_laplacian_2d(M)
    u0 = make_smooth_initial_condition(M)
    t, dt = build_graded_mesh(N, g, T=1.0)
    u0_hat = dst2_ortho(u0, M)
    u_hat_exact, _ = solve_direct_l1_modes(lam, u0_hat, t, dt, beta, g=g)
    u_exact = dst2_ortho(u_hat_exact, M)
    norm_exact = float(np.linalg.norm(u_exact))

    poles_small = np.geomspace(float(lam.min()), float(lam.max()), 6)
    V6, H6, _ = build_rksm_basis(A, u0, poles_small)
    mu6, Z6 = np.linalg.eigh(H6)
    z0_6 = Z6.T @ (V6.T @ u0)
    z_dir_6, _ = solve_direct_l1_modes(mu6, z0_6, t, dt, beta, g=g)
    z_soe_6, _ = solve_soe_l1_modes(mu6, z0_6, t, dt, beta, tol=1e-9)
    u_dir_6 = V6 @ (Z6 @ z_dir_6)
    u_soe_6 = V6 @ (Z6 @ z_soe_6)
    err_space_6 = float(np.linalg.norm(u_dir_6 - u_exact) / norm_exact)
    err_time_6 = float(np.linalg.norm(u_soe_6 - u_dir_6) / norm_exact)
    err_total_6 = float(np.linalg.norm(u_soe_6 - u_exact) / norm_exact)

    underresolved_ablation = {
        "grid_M": 70,
        "n_poles": 6,
        "subspace_dim": int(V6.shape[1]),
        "err_space": err_space_6,
        "err_time_same_subspace": err_time_6,
        "err_total_true": err_total_6,
        "underestimation_factor": err_total_6 / max(err_time_6, 1e-16),
    }

    return {
        "adaptive_rksm_cases": results,
        "underresolved_70x70_ablation": underresolved_ablation,
    }


def run_assertions(payload: Dict[str, Any]) -> Dict[str, bool]:
    """Hard adversarial regression assertions required by v2 spec."""
    checks: Dict[str, bool] = {}

    # 1. Cancellation-free L1 weights at beta=0.1, g=14, N=512
    l1_01 = payload["l1_cancellation_regression"]["beta_0.1_g14_N512"]
    checks["l1_weights_beta01_g14_exact"] = (
        l1_01["v2_zero_count"] == 0 and l1_01["v2_max_pointwise_rel_err"] < 1e-13
    )
    assert checks["l1_weights_beta01_g14_exact"], f"L1 weight error too high: {l1_01}"

    # 2. Extreme beta temporal SOE relative error < 1e-7 at g=14, N=512
    sweep = payload["boundary_sweep"]["records"]
    r_01 = next(r for r in sweep if r["beta"] == 0.1 and r["g"] == 14 and r["N"] == 512)
    r_95 = next(r for r in sweep if r["beta"] == 0.95 and r["g"] == 14 and r["N"] == 512)
    checks["soe_beta01_g14_N512_lt_1e-7"] = r_01["soe_rel_err"] < 1e-7
    checks["soe_beta95_g14_N512_lt_1e-7"] = r_95["soe_rel_err"] < 1e-7
    assert checks["soe_beta01_g14_N512_lt_1e-7"], f"beta=0.1, g=14, N=512 failed: {r_01}"
    assert checks["soe_beta95_g14_N512_lt_1e-7"], f"beta=0.95, g=14, N=512 failed: {r_95}"

    # 3. Zero fallback & all 120 sweep cases < 1e-7
    checks["all_120_sweep_soe_lt_1e-7"] = all(r["soe_rel_err"] < 1e-7 for r in sweep)
    checks["zero_fallback_all_120_cases"] = all(r["fallback_steps"] == 0 for r in sweep)
    assert checks["all_120_sweep_soe_lt_1e-7"], "At least one sweep case exceeded 1e-7 SOE error"
    assert checks["zero_fallback_all_120_cases"], "Non-zero fallback steps detected"

    # 4. 2D DST-I residual < 1e-14 and end-to-end total error < 1e-6 on 40x40 and 70x70
    sp_cases = payload["spatial_2d_validation"]["adaptive_rksm_cases"]
    checks["dst_eig_residual_lt_1e-14"] = all(c["dst_eig_residual"] < 1e-14 for c in sp_cases)
    checks["spatial_40x40_and_70x70_total_err_lt_1e-6"] = all(c["err_total"] < 1e-6 for c in sp_cases)
    checks["no_fake_local_repaired_string"] = all(
        "local_repaired" not in json.dumps(c["metric_diag"]) for c in sp_cases
    )
    assert checks["dst_eig_residual_lt_1e-14"], "DST-I eigendecomposition residual >= 1e-14"
    assert checks["spatial_40x40_and_70x70_total_err_lt_1e-6"], "2D total error >= 1e-6"
    assert checks["no_fake_local_repaired_string"], "Fake local_repaired string found!"

    return checks


def main() -> None:
    print("=== Running Graded-Mesh Caputo Solvers v2 Benchmark (Single-Threaded) ===")
    print(f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}")

    payload: Dict[str, Any] = {
        "metadata": {
            "version": "v2",
            "date": "2026-12-14",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        }
    }

    print("[1/4] Running L1 cancellation regression (60-digit Decimal ground truth)...")
    payload["l1_cancellation_regression"] = run_l1_cancellation_regression()

    print("[2/4] Running SOE quadrature ablation & beta=0.95 pruning test...")
    payload["soe_ablation"] = run_soe_ablation_and_pruning_test()

    print("[3/4] Running full 120-case single-threaded boundary & complexity sweep...")
    payload["boundary_sweep"] = run_full_boundary_sweep()

    print("[4/4] Running 2D DST-I exact discrete reference & adaptive RKSM validation...")
    payload["spatial_2d_validation"] = run_2d_spatial_validation()

    print("[ASSERT] Verifying all adversarial regression assertions...")
    payload["assertions"] = run_assertions(payload)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"All assertions PASSED! Results written to {out_path}")

    # Compact console summary
    l1_01 = payload["l1_cancellation_regression"]["beta_0.1_g14_N512"]
    print(f"\n--- L1 Cancellation (beta=0.1, g=14, N=512) ---")
    print(f"  Naive: zeros={l1_01['naive_zero_count']}, max_pt_err={l1_01['naive_max_pointwise_rel_err']:.3e}, pref128_err={l1_01['naive_prefix128_rel_err']:.3e}")
    print(f"  v2   : zeros={l1_01['v2_zero_count']}, max_pt_err={l1_01['v2_max_pointwise_rel_err']:.3e}, pref128_err={l1_01['v2_prefix128_rel_err']:.3e}")

    print(f"\n--- 2D DST-I + Adaptive RKSM ---")
    for c in payload["spatial_2d_validation"]["adaptive_rksm_cases"]:
        print(
            f"  {c['grid_M']}x{c['grid_M']} (beta={c['beta']}, g={c['g']}): "
            f"poles={c['n_poles']} (m={c['subspace_dim']}), n_exp={c['n_exp']} (avg_act={c['n_exp_avg_active']:.1f}), "
            f"dst_res={c['dst_eig_residual']:.2e}, err_space={c['err_space']:.2e}, "
            f"err_time={c['err_time']:.2e}, err_total={c['err_total']:.2e}, pde_res={c['pde_residual_rel']:.2e}"
        )

    print(f"\n--- Complexity Slopes (N in [256..4096]) ---")
    for s in payload["boundary_sweep"]["complexity_slopes"]:
        if s["beta"] in (0.1, 0.5, 0.95):
            print(f"  beta={s['beta']:4.2f}, g={s['g']:2d}: direct={s['slope_direct']:.3f}, soe_total={s['slope_soe_total']:.3f}, soe_step={s['slope_soe_step']:.3f}")


if __name__ == "__main__":
    main()

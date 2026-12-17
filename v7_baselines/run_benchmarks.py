"""Reproducible single-thread v7 literature-backed baseline benchmark suite."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from operators import (
    build_2d_rotated_anisotropic,
    build_2d_varcoeff_discontinuous,
    build_2d_varcoeff_smooth,
)
from solvers_baselines import (
    V7GeneralSharedTableSolver,
    run_b1_exact_eigh_oracle,
    run_b2_direct_l1_s1,
    run_b3_fast_soe_grouped_lu_s1,
    run_b4_per_s_bura_rksm_baseline,
    run_b5a_block_poly_krylov,
)
from time_discretization import (
    build_positive_soe_mixed_de,
    build_power_graded_grid,
    compare_b6_time_metrics,
)


def _eval_true_errors(
    Y_hat: np.ndarray, Y_exact: np.ndarray, tau_pos: np.ndarray
) -> Dict[str, float]:
    diff = Y_hat - Y_exact
    e_n = np.linalg.norm(diff, axis=1)
    y_n = np.linalg.norm(Y_exact, axis=1)
    step_rel = e_n / np.maximum(y_n, 1e-30)
    pref_rel = np.sqrt(
        np.cumsum(tau_pos * (e_n ** 2)) / np.maximum(np.cumsum(tau_pos * (y_n ** 2)), 1e-30)
    )
    return {
        "max_prefix_err": float(np.max(pref_rel)),
        "max_step_err": float(np.max(step_rel)),
    }


def _make_loads_and_u0(X: np.ndarray, Y: np.ndarray, t_pos: np.ndarray, alpha: float):
    b1 = (np.sin(np.pi * X) * np.sin(np.pi * Y) + 0.4 * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)).ravel()
    b1 /= float(np.linalg.norm(b1))
    b2 = np.exp(-30.0 * ((X - 0.35) ** 2 + (Y - 0.65) ** 2)).ravel()
    b2 /= float(np.linalg.norm(b2))
    B = np.column_stack([b1, b2])
    # Non-zero initial condition triggering t^alpha weak singularity!
    u0 = (0.6 * np.sin(np.pi * X) * np.sin(np.pi * Y) + 0.25 * np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)).ravel()
    u0 /= float(np.linalg.norm(u0))
    C = np.column_stack([
        1.0 + np.sin(2.0 * np.pi * t_pos),
        np.exp(-25.0 * (t_pos - 0.3) ** 2) + 0.5 * (t_pos ** alpha),
    ])
    return B, C, u0


def run_suite_1_nonseparable_head_to_head() -> Dict[str, Any]:
    """Suite 1: Non-separable 2D operators (10:1 smooth, 100:1 discontinuous,
    rotated anisotropic) with arbitrary alpha, Stynes optimal grading g=(2-alpha)/alpha,
    non-zero u0, and cross-s in {1.0, 2/3, 1/8}.
    """
    nx = 32
    N = 64
    T = 1.0
    tol = 1e-6
    s_list = [1.0, 2.0 / 3.0, 1.0 / 8.0]

    cases = [
        ("smooth_10x_a05_g3", build_2d_varcoeff_smooth(nx, 10.0), 0.5, 3.0),
        ("discont_100x_a02_g9", build_2d_varcoeff_discontinuous(nx, 100.0), 0.2, 9.0),
        ("aniso_rot30_a03_g5p67", build_2d_rotated_anisotropic(nx, 1e-2, 30.0), 0.3, (2.0 - 0.3) / 0.3),
    ]

    results: Dict[str, Any] = {}
    for name, (A, X, Y), alpha, g in cases:
        t, tau = build_power_graded_grid(T, N, g)
        tau_pos = tau[1:]
        B, C, u0 = _make_loads_and_u0(X, Y, t[1:], alpha)

        # B1: Exact offline reference (dense eigh)
        Y_ex = run_b1_exact_eigh_oracle(A, t, tau, alpha, s_list, B, C, u0)

        # B2: Direct sparse L1 (s=1 only)
        b2 = run_b2_direct_l1_s1(A, t, tau, alpha, B, C, u0)
        b2_err = _eval_true_errors(b2["Y"], Y_ex[1.0], tau_pos)

        # B3: Fast SOE-L1 + Grouped LU-PCG (s=1 only)
        b3 = run_b3_fast_soe_grouped_lu_s1(A, t, tau, alpha, B, C, u0, tol=tol)
        b3_err = _eval_true_errors(b3["Y"], Y_ex[1.0], tau_pos)

        # B4 / B5b: Per-s Real-Pole Rational Krylov / BURA + SOE-L1
        b4 = run_b4_per_s_bura_rksm_baseline(A, t, tau, alpha, s_list, B, C, u0, tol=tol)
        b4_errs = {str(round(s, 4)): _eval_true_errors(b4["per_s"][s]["Y"], Y_ex[s], tau_pos) for s in s_list}

        # B5a: Block Polynomial Krylov (zero LU)
        b5a = run_b5a_block_poly_krylov(A, t, tau, alpha, s_list, B, C, u0, k_steps=30, tol=tol)
        b5a_errs = {str(round(s, 4)): _eval_true_errors(b5a["per_s"][s]["Y"], Y_ex[s], tau_pos) for s in s_list}

        # Our general adaptive v7 solver (zero hard-coding, zero complex LU!)
        soe_v7 = build_positive_soe_mixed_de(alpha, float(tau[1]), T, tol * 1e-3)
        v7_solver = V7GeneralSharedTableSolver(A, B, u0, tol=tol)
        v7_orders: Dict[str, Any] = {}
        v7_query_sum = 0.0
        v7_cert_sum = 0.0
        all_rf_valid = True
        all_certified = True
        for s in s_list:
            res = v7_solver.query_certified(t, tau, alpha, s, C, soe=soe_v7)
            err = _eval_true_errors(res["Y"], Y_ex[s], tau_pos)
            rf_valid = (err["max_prefix_err"] <= res["max_rf_bound_prefix"] + 1e-12) and (
                err["max_step_err"] <= res["max_rf_bound_step"] + 1e-12
            )
            all_rf_valid = all_rf_valid and rf_valid
            all_certified = all_certified and res["certified"]
            v7_query_sum += res["query_total_ms"]
            v7_cert_sum += res["cert_ms"]
            v7_orders[str(round(s, 4))] = {
                "solve_ms": round(res["solve_ms"], 3),
                "recon_ms": round(res["recon_ms"], 3),
                "cert_ms": round(res["cert_ms"], 3),
                "max_prefix_err": err["max_prefix_err"],
                "max_rf_bound_prefix": res["max_rf_bound_prefix"],
                "max_step_err": err["max_step_err"],
                "max_rf_bound_step": res["max_rf_bound_step"],
                "delta_q": res["delta_q"],
                "interval_evals": res["interval_evals"],
                "rf_bound_holds": rf_valid,
                "status": res["status"],
            }

        results[name] = {
            "alpha": alpha,
            "grading_g": round(g, 3),
            "T_over_tau1": float(T / tau[1]),
            "lam_enclosure": [round(v7_solver.lam_lo, 3), round(v7_solver.lam_hi, 2)],
            "kappa": round(v7_solver.kappa, 1),
            "b2_direct_l1_s1": {"wall_ms": round(b2["wall_ms"], 3), "n_lu": b2["n_lu"], **b2_err},
            "b3_fast_soe_s1": {"wall_ms": round(b3["wall_ms"], 3), "n_lu": b3["n_lu"], "avg_cg": round(b3["avg_cg"], 2), **b3_err},
            "b4_per_s_bura_rksm": {
                "total_ms": round(b4["total_ms"], 3),
                "total_real_lu": b4["total_real_lu"],
                "errors": b4_errs,
            },
            "b5a_poly_krylov_k30": {
                "total_ms": round(b5a["total_ms"], 3),
                "basis_cols": b5a["basis_cols"],
                "errors": b5a_errs,
            },
            "v7_general_certified": {
                "setup_ms": round(v7_solver.setup_ms, 3),
                "all3_query_and_cert_ms": round(v7_query_sum, 3),
                "all3_cert_only_ms": round(v7_cert_sum, 3),
                "all3_total_certified_ms": round(v7_solver.setup_ms + v7_query_sum, 3),
                "n_real_lu": v7_solver.n_real_lu,
                "n_shifts": int(v7_solver.shifts.size),
                "basis_cols": int(v7_solver.Q.shape[1]),
                "soe_modes": soe_v7["n_exp"],
                "all_rf_bounds_hold": all_rf_valid,
                "all_certified_1e6": all_certified,
                "orders": v7_orders,
            },
        }
    return results


def run_suite_2_b6_metric_ablation() -> List[Dict[str, Any]]:
    """Suite 2 (B6): Diagonal reweighting vs Localized Schur-complement repair
    across realistic small-alpha optimal gradings g = (2-alpha)/alpha.
    """
    rows = []
    for alpha, g in [(0.5, 3.0), (0.5, 10.0), (0.3, 5.67), (0.2, 9.0), (0.15, 12.33)]:
        t, tau = build_power_graded_grid(1.0, 256, g)
        m = compare_b6_time_metrics(t, tau, alpha)
        rows.append({"alpha": alpha, "g": g, "N": 256, **m})
    return rows


def run_suite_3_temporal_scaling() -> List[Dict[str, Any]]:
    """Suite 3: O(N log N) certified temporal scaling at alpha=0.2, g=9.0
    (Stynes optimal grading, extreme T/tau_1 up to 10^32) for N=64..4096.
    """
    A, X, Y = build_2d_varcoeff_discontinuous(32, 100.0)
    alpha, g, T, tol = 0.2, 9.0, 1.0, 1e-6
    t0, _ = build_power_graded_grid(T, 64, g)
    B, _, u0 = _make_loads_and_u0(X, Y, t0[1:], alpha)
    v7 = V7GeneralSharedTableSolver(A, B, u0, tol=tol)

    rows = []
    for N in (64, 256, 1024, 4096):
        t, tau = build_power_graded_grid(T, N, g)
        _, C, _ = _make_loads_and_u0(X, Y, t[1:], alpha)
        soe = build_positive_soe_mixed_de(alpha, float(tau[1]), T, tol * 1e-3)
        res = v7.query_certified(t, tau, alpha, 2.0 / 3.0, C, soe=soe)
        rows.append({
            "N": N,
            "T_over_tau1": float(T / tau[1]),
            "soe_modes": soe["n_exp"],
            "solve_ms": round(res["solve_ms"], 3),
            "recon_ms": round(res["recon_ms"], 3),
            "cert_ms": round(res["cert_ms"], 3),
            "query_total_ms": round(res["query_total_ms"], 3),
            "max_rf_bound_prefix": res["max_rf_bound_prefix"],
            "certified": res["certified"],
        })
    return rows


def run_suite_4_multiquery_inversion() -> Dict[str, Any]:
    """Suite 4: Multi-query continuous-s MCMC forward sweep (Q=50 real queries,
    100:1 discontinuous 2D operator, alpha=0.2, g=9, N=128) comparing v7 vs B4.
    """
    rng = np.random.default_rng(42)
    nx, N, T, alpha, g, tol = 32, 128, 1.0, 0.2, 9.0, 1e-6
    Q_queries = 50
    A, X, Y = build_2d_varcoeff_discontinuous(nx, 100.0)
    t, tau = build_power_graded_grid(T, N, g)
    B, _, u0 = _make_loads_and_u0(X, Y, t[1:], alpha)
    s_samples = rng.uniform(0.15, 0.95, size=Q_queries).tolist()
    freq_samples = rng.uniform(1.0, 4.0, size=Q_queries).tolist()
    C_list = [
        np.column_stack([
            1.0 + np.sin(2.0 * np.pi * f * t[1:]),
            np.exp(-20.0 * (t[1:] - 0.3) ** 2) + 0.5 * (t[1:] ** alpha),
        ])
        for f in freq_samples
    ]

    # Measure v7: 1 setup + 50 certified queries
    t_v7 = time.perf_counter()
    soe = build_positive_soe_mixed_de(alpha, float(tau[1]), T, tol * 1e-3)
    v7 = V7GeneralSharedTableSolver(A, B, u0, tol=tol)
    n_cert = 0
    for s_q, C_q in zip(s_samples, C_list):
        r = v7.query_certified(t, tau, alpha, s_q, C_q, soe=soe)
        if r["certified"]:
            n_cert += 1
    v7_total_ms = (time.perf_counter() - t_v7) * 1e3
    v7_per_q_ms = (v7_total_ms - v7.setup_ms) / Q_queries

    # Measure B4 (Per-s BURA/RKSM) on first 5 queries to get exact per-query cost
    b4_sample = run_b4_per_s_bura_rksm_baseline(A, t, tau, alpha, s_samples[:5], B, C_list[0], u0, tol=tol)
    b4_per_q_ms = sum(v["wall_ms"] for v in b4_sample["per_s"].values()) / 5.0
    b4_est_50_ms = b4_per_q_ms * Q_queries
    b4_est_2000_ms = b4_per_q_ms * 2000.0
    v7_est_2000_ms = v7.setup_ms + v7_per_q_ms * 2000.0

    return {
        "Q_measured": Q_queries,
        "v7_setup_ms": round(v7.setup_ms, 3),
        "v7_per_query_certified_ms": round(v7_per_q_ms, 3),
        "v7_total_50q_ms": round(v7_total_ms, 3),
        "v7_certified_count": f"{n_cert}/{Q_queries}",
        "v7_total_real_lu": v7.n_real_lu,
        "b4_per_query_ms": round(b4_per_q_ms, 3),
        "b4_est_50q_ms": round(b4_est_50_ms, 3),
        "b4_total_real_lu_50q": int(round((b4_sample["total_real_lu"] - 1) / 5.0 * Q_queries)),
        "speedup_50q": round(b4_est_50_ms / v7_total_ms, 2),
        "speedup_2000q_mcmc": round(b4_est_2000_ms / v7_est_2000_ms, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    report = {
        "env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "suite_1_nonseparable_head_to_head": run_suite_1_nonseparable_head_to_head(),
        "suite_2_b6_metric_ablation": run_suite_2_b6_metric_ablation(),
        "suite_3_temporal_scaling": run_suite_3_temporal_scaling(),
        "suite_4_multiquery_inversion": run_suite_4_multiquery_inversion(),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""
v4.1 Red-Team Counterexample Tests & v3-Aligned Benchmark Suite.

Must be run with single-thread BLAS:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List

import numpy as np
import scipy.sparse.linalg as spla
from scipy.special import gamma as gamma_fn

from improved_algo import (
    HAS_PYAMG,
    ShiftedMultigridPreconditioner,
    build_2d_variable_operator,
    build_3d_operator,
    build_graded_mesh,
    build_quasi_graded_mesh,
    build_soe_kernel,
    compress_soe_unweighted_buggy,
    compress_soe_weighted,
    gl6_quad_exp_integrals,
    pcg_solve,
    phi1_neg,
    psi_quad_exp,
    solve_pde_direct_l1,
    solve_pde_v3_grouped_lu_soe_l1,
    solve_pde_v4_1_soe_l2_1sigma,
    solve_scalar_l2_1sigma_direct,
    solve_scalar_l2_1sigma_soe,
    v4_aca_rksm,
)


def check_single_thread_env() -> Dict[str, str]:
    keys = [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]
    return {k: os.environ.get(k, "UNSET") for k in keys}


# =============================================================================
# Red-Team Test 1: beta=0.9 singular solution + stiff SOE (s_ell * tau_j > 1e3)
#                  + active-window delta_k & t^beta-weighted SOE compression
# =============================================================================


def run_red_team_1() -> Dict[str, Any]:
    print("=== Red-Team 1: beta=0.9 Singular Solution, Stiff SOE, Quasi-Graded L2-1_sigma ===")
    beta = 0.9
    T = 1.0
    lam = 2.0
    gamma = 2.0 / beta  # ~ 2.2222

    # Exact singular solution: u(t) = 1.0 + t^beta + 0.5 * t^2
    # ^C D_t^beta u(t) = Gamma(1+beta) + (1 / Gamma(3-beta)) * t^{2-beta}
    g1pb = gamma_fn(1.0 + beta)
    g3mb = gamma_fn(3.0 - beta)

    def u_exact_fn(t_val: float) -> float:
        return 1.0 + (t_val ** beta) + 0.5 * (t_val ** 2)

    def rhs_fn(t_val: float) -> float:
        caputo = g1pb + (t_val ** (2.0 - beta)) / g3mb
        return caputo + lam * u_exact_fn(t_val)

    # 1A) Direct unit test on stiff modes z = s_ell * tau_j in [1e2, 1e5]
    z_stiff = np.array([1e2, 1e3, 1e4, 1e5], dtype=np.float64)
    i0_gl6, i1_gl6 = gl6_quad_exp_integrals(z_stiff)
    i0_ana = phi1_neg(z_stiff)
    i1_ana = psi_quad_exp(z_stiff)
    gl6_rel_err_i0 = np.abs(i0_gl6 - i0_ana) / np.abs(i0_ana)
    gl6_rel_err_i1 = np.abs(i1_gl6 - i1_ana) / np.abs(i1_ana)

    # 1B) Convergence order on quasi-graded mesh (r_k <= 1.75) vs direct L2-1_sigma & GL6
    N_list = [64, 128, 256, 512]
    conv_rows: List[Dict[str, Any]] = []
    for N in N_list:
        t = build_quasi_graded_mesh(N=N, T=T, beta=beta, gamma=gamma, r_max=1.75)
        tau = np.diff(t)
        r_max_obs = float(np.max(tau[1:] / tau[:-1]))
        assert r_max_obs <= 1.75 + 1e-12, f"Quasi-graded mesh violated r_k <= 1.75: {r_max_obs}"

        u_exact = np.array([u_exact_fn(float(ti)) for ti in t])
        u_dir = solve_scalar_l2_1sigma_direct(t, beta, lam, u_exact[0], rhs_fn)
        u_soe, info_soe = solve_scalar_l2_1sigma_soe(t, beta, lam, u_exact[0], rhs_fn, eps_soe=1e-10, use_gl6=False)
        u_gl6, _ = solve_scalar_l2_1sigma_soe(t, beta, lam, u_exact[0], rhs_fn, eps_soe=1e-10, use_gl6=True)

        err_exact_dir = float(np.max(np.abs(u_dir - u_exact)))
        err_exact_soe = float(np.max(np.abs(u_soe - u_exact)))
        err_soe_vs_dir = float(np.max(np.abs(u_soe - u_dir)))
        err_gl6_vs_dir = float(np.max(np.abs(u_gl6 - u_dir)))

        conv_rows.append(
            {
                "N": N,
                "r_max_obs": r_max_obs,
                "max_stiff_z": info_soe["max_stiff_z"],
                "n_exp": int(info_soe["n_exp"]),
                "err_exact_direct": err_exact_dir,
                "err_exact_soe_phi": err_exact_soe,
                "err_soe_phi_vs_direct": err_soe_vs_dir,
                "err_soe_gl6_vs_direct": err_gl6_vs_dir,
            }
        )

    # Compute empirical convergence orders
    for i in range(len(conv_rows)):
        if i == 0:
            conv_rows[i]["order_soe_phi"] = None
        else:
            e_prev = conv_rows[i - 1]["err_exact_soe_phi"]
            e_curr = conv_rows[i]["err_exact_soe_phi"]
            conv_rows[i]["order_soe_phi"] = float(math.log2(e_prev / e_curr))

    # 1C) Active-window SOE retirement test (Must-Fix #3):
    #     delta_k vs tilde_tau_k and t^beta-weighted vs unweighted compression at beta=0.9
    t_512 = build_quasi_graded_mesh(N=512, T=T, beta=beta, gamma=gamma, r_max=1.75)
    tau_512 = np.diff(t_512)
    sigma = 1.0 - 0.5 * beta
    delta_min = float(np.min(tau_512[1:-1] + sigma * tau_512[2:]))
    tilde_tau_min = float(np.min((1.0 - sigma) * tau_512[1:-1] + sigma * tau_512[2:]))
    soe_512 = build_soe_kernel(beta=beta, delta=delta_min, T=T, eps=1e-10)

    tol_comp = 1e-6
    s_fix, w_fix, err_fix = compress_soe_weighted(soe_512, delta_min, T, tol_comp)
    s_bug, w_bug, perceived_bug, actual_bug = compress_soe_unweighted_buggy(
        soe_512, tilde_tau_min, T, tol_comp
    )
    underest_factor = actual_bug / max(perceived_bug, 1e-30)

    # Assertions for Red-Team 1
    assert float(gl6_rel_err_i0[1]) > 0.99, "Expected GL6 to fail >99% at z=1e3"
    assert conv_rows[-1]["max_stiff_z"] > 1e3, "Expected stiff SOE mode z > 1e3"
    assert conv_rows[-1]["err_soe_phi_vs_direct"] < 1e-9, "Fixed SOE phi_1/phi_2 must match direct L2-1_sigma < 1e-9"
    assert conv_rows[-1]["order_soe_phi"] > 1.85, f"Expected ~2nd order convergence, got {conv_rows[-1]['order_soe_phi']}"
    assert err_fix <= tol_comp, f"Weighted SOE compression exceeded tol: {err_fix}"
    assert actual_bug > 1e-4, f"Expected buggy unweighted compression to severely underestimate error: {actual_bug}"

    print(
        f"  [PASS] z=1e3 GL6 rel_err={gl6_rel_err_i0[1]:.3e} (100% failure); "
        f"N=512 phi_1/phi_2 vs direct={conv_rows[-1]['err_soe_phi_vs_direct']:.3e}, "
        f"order={conv_rows[-1]['order_soe_phi']:.2f}, max_z={conv_rows[-1]['max_stiff_z']:.2e}"
    )
    print(
        f"  [PASS] SOE compression (beta=0.9): fixed weighted err={err_fix:.3e} <= {tol_comp:.0e} "
        f"({len(soe_512.s)}->{len(s_fix)} modes); buggy unweighted perceived={perceived_bug:.2e}, "
        f"actual={actual_bug:.2e} ({underest_factor:.1e}x underestimation)"
    )

    return {
        "passed": True,
        "beta": beta,
        "gamma": gamma,
        "stiff_quadrature": {
            "z_values": z_stiff.tolist(),
            "gl6_rel_err_phi1": gl6_rel_err_i0.tolist(),
            "gl6_rel_err_psi": gl6_rel_err_i1.tolist(),
        },
        "convergence": conv_rows,
        "soe_compression_beta09": {
            "delta_min": delta_min,
            "tilde_tau_min": tilde_tau_min,
            "raw_modes": int(len(soe_512.s)),
            "fixed_modes": int(len(s_fix)),
            "fixed_weighted_rel_err": err_fix,
            "buggy_modes": int(len(s_bug)),
            "buggy_perceived_err": perceived_bug,
            "buggy_actual_weighted_rel_err": actual_bug,
            "underestimation_factor": underest_factor,
        },
    }


# =============================================================================
# Red-Team Test 2: Large stiffness A_0 ~ 1e4 & alpha_hat > 8 + 2D/3D crossover
# =============================================================================


def run_red_team_2() -> Dict[str, Any]:
    print("=== Red-Team 2: Shifted-MG Dimensionless Truncation & 2D/3D Crossover ===")
    op64 = build_2d_variable_operator(64)
    diag_A0 = op64.A_II.diagonal()
    a0_diag_min = float(np.min(diag_A0))
    a0_diag_max = float(np.max(diag_A0))
    a0_diag_mean = float(np.mean(diag_A0))

    mg = ShiftedMultigridPreconditioner(op64.A_II, op64.M, grid_shape=(64, 64), max_levels=5)
    rng = np.random.default_rng(42)
    b = rng.standard_normal(op64.ndof)

    c_trunc = 4.0
    alphas = [10.0, 50.0, 200.0, 1000.0]
    rows: List[Dict[str, Any]] = []

    for alpha in alphas:
        K = (alpha * op64.M + op64.A_II).tocsc()

        # Buggy v4.0 criterion (alpha > c_trunc * ||D^{-1} A||_inf ~ 8)
        M_bug, L_bug, met_bug = mg.build_operator(alpha, c_trunc=c_trunc, use_buggy_criterion=True)
        _, it_bug, res_bug = pcg_solve(K, b, M_bug, tol=1e-10, maxiter=250)

        # Fixed v4.1 dimensionless ratio criterion
        M_fix, L_fix, met_fix = mg.build_operator(alpha, c_trunc=c_trunc, use_buggy_criterion=False)
        _, it_fix, res_fix = pcg_solve(K, b, M_fix, tol=1e-10, maxiter=250)

        assert L_bug == 0, f"Expected buggy criterion to mis-truncate to L_eff=0 for alpha={alpha}"
        assert L_fix > 0, f"Fixed criterion must NOT mis-truncate to L_eff=0 for alpha={alpha}"
        assert it_fix <= 35, f"Fixed Shifted-MG PCG iterations too high: {it_fix}"
        assert res_fix <= 1e-10, f"Fixed Shifted-MG did not converge: {res_fix}"

        rows.append(
            {
                "alpha_hat": alpha,
                "buggy_L_eff": L_bug,
                "buggy_norm_DinvA_l0": met_bug[0],
                "buggy_pcg_iters": it_bug,
                "buggy_rel_res": res_bug,
                "fixed_L_eff": L_fix,
                "fixed_rho_l0": met_fix[0],
                "fixed_pcg_iters": it_fix,
                "fixed_rel_res": res_fix,
            }
        )
        print(
            f"  alpha={alpha:6.1f}: buggy L_eff={L_bug} iters={it_bug:3d} (res={res_bug:.1e}) | "
            f"fixed L_eff={L_fix} rho_0={met_fix[0]:.2e} iters={it_fix:2d} (res={res_fix:.1e})"
        )

    # 2D vs 3D Crossover Benchmark: Direct splu vs Shifted-MG PCG (single solve + setup)
    crossover_2d: List[Dict[str, Any]] = []
    for n2d in [32, 64, 100]:
        op_n = build_2d_variable_operator(n2d)
        alpha_t = 50.0
        K = (alpha_t * op_n.M + op_n.A_II).tocsc()
        rhs = rng.standard_normal(op_n.ndof)

        t0 = time.perf_counter()
        lu = spla.splu(K)
        t_lu_fac = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = lu.solve(rhs)
        t_lu_sol = time.perf_counter() - t0

        t0 = time.perf_counter()
        mg_n = ShiftedMultigridPreconditioner(op_n.A_II, op_n.M, (n2d, n2d), max_levels=5)
        M_op, L_eff, _ = mg_n.build_operator(alpha_t, c_trunc=4.0, use_buggy_criterion=False)
        t_mg_setup = time.perf_counter() - t0
        t0 = time.perf_counter()
        _, it_mg, _ = pcg_solve(K, rhs, M_op, tol=1e-8, maxiter=100)
        t_mg_sol = time.perf_counter() - t0

        crossover_2d.append(
            {
                "grid": f"{n2d}x{n2d}",
                "ndof": op_n.ndof,
                "lu_factor_ms": 1e3 * t_lu_fac,
                "lu_solve_ms": 1e3 * t_lu_sol,
                "mg_setup_ms": 1e3 * t_mg_setup,
                "mg_pcg_solve_ms": 1e3 * t_mg_sol,
                "mg_iters": it_mg,
                "L_eff": L_eff,
            }
        )

    crossover_3d: List[Dict[str, Any]] = []
    for n3d in [12, 16, 20]:
        A3, M3 = build_3d_operator(n3d)
        alpha_t = 50.0
        K3 = (alpha_t * M3 + A3).tocsc()
        rhs3 = rng.standard_normal(n3d ** 3)

        t0 = time.perf_counter()
        lu3 = spla.splu(K3)
        t_lu_fac = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = lu3.solve(rhs3)
        t_lu_sol = time.perf_counter() - t0

        t0 = time.perf_counter()
        mg3 = ShiftedMultigridPreconditioner(A3, M3, (n3d, n3d, n3d), max_levels=4)
        M3_op, L3_eff, _ = mg3.build_operator(alpha_t, c_trunc=4.0, use_buggy_criterion=False)
        t_mg_setup = time.perf_counter() - t0
        t0 = time.perf_counter()
        _, it_mg3, _ = pcg_solve(K3, rhs3, M3_op, tol=1e-8, maxiter=100)
        t_mg_sol = time.perf_counter() - t0

        crossover_3d.append(
            {
                "grid": f"{n3d}x{n3d}x{n3d}",
                "ndof": n3d ** 3,
                "lu_factor_ms": 1e3 * t_lu_fac,
                "lu_solve_ms": 1e3 * t_lu_sol,
                "mg_setup_ms": 1e3 * t_mg_setup,
                "mg_pcg_solve_ms": 1e3 * t_mg_sol,
                "mg_iters": it_mg3,
                "L_eff": L3_eff,
            }
        )
        print(
            f"  3D {n3d}^3 (N={n3d**3}): LU fac={1e3*t_lu_fac:.1f}ms, sol={1e3*t_lu_sol:.1f}ms | "
            f"MG setup={1e3*t_mg_setup:.1f}ms, sol={1e3*t_mg_sol:.1f}ms (iters={it_mg3})"
        )

    print("  [PASS] Red-Team 2 passed all dimensionless truncation assertions.")
    return {
        "passed": True,
        "backend": mg.backend,
        "pyamg_installed": HAS_PYAMG,
        "A0_diag_stats": {"min": a0_diag_min, "mean": a0_diag_mean, "max": a0_diag_max},
        "c_trunc": c_trunc,
        "truncation_tests": rows,
        "crossover_2d": crossover_2d,
        "crossover_3d": crossover_3d,
    }


# =============================================================================
# Red-Team Test 3: Non-homogeneous Dirichlet BC + weak interior source f_I
# =============================================================================


def run_red_team_3() -> Dict[str, Any]:
    print("=== Red-Team 3: Non-Homogeneous Dirichlet + Weak Source f_I (v4_aca_rksm) ===")
    op = build_2d_variable_operator(32)
    beta = 0.7
    T = 1.0
    N = 128
    t = build_quasi_graded_mesh(N=N, T=T, beta=beta, gamma=2.0 / beta, r_max=1.75)
    tau = np.diff(t)
    sigma = 1.0 - 0.5 * beta
    t_col = t[:-1] + sigma * tau

    # Strong O(1) time-varying Dirichlet boundary => ||A_{IB} g_D||_2 ~ O(h^{-2}) ~ 1e4
    phi_b1 = 1.0 + 0.5 * op.x_bnd + 0.3 * op.y_bnd
    phi_b2 = np.cos(math.pi * op.x_bnd) + np.sin(math.pi * op.y_bnd)
    g1_t = 1.0 + (t_col ** beta)
    g2_t = np.sin(math.pi * t_col)
    G_B = np.outer(-(op.A_IB @ phi_b1), g1_t) + np.outer(-(op.A_IB @ phi_b2), g2_t)

    # Weak interior source f_I: norm ~ 1e-2 (ratio ||G_B|| / ||F_I|| > 1e5!)
    psi_f1 = 1e-3 * np.sin(math.pi * op.x_int) * np.sin(math.pi * op.y_int)
    psi_f2 = 5e-4 * np.sin(2.0 * math.pi * op.x_int) * np.sin(math.pi * op.y_int)
    f1_t = np.sin(4.0 * math.pi * t_col)
    f2_t = np.cos(4.0 * math.pi * t_col) - 1.0
    F_I = np.outer(psi_f1, f1_t) + np.outer(psi_f2, f2_t)

    norm_GB = float(np.linalg.norm(G_B))
    norm_FI = float(np.linalg.norm(F_I))
    scale_ratio = norm_GB / norm_FI

    u0 = np.zeros(op.ndof, dtype=np.float64)

    # Reference solution via full-space v4.1 L2-1_sigma (separately for total and source-only)
    def rhs_total(t_val: float) -> np.ndarray:
        g1 = 1.0 + (t_val ** beta)
        g2 = math.sin(math.pi * t_val)
        f1 = math.sin(4.0 * math.pi * t_val)
        f2 = math.cos(4.0 * math.pi * t_val) - 1.0
        return (
            -(op.A_IB @ phi_b1) * g1
            - (op.A_IB @ phi_b2) * g2
            + psi_f1 * f1
            + psi_f2 * f2
        )

    def rhs_bnd_only(t_val: float) -> np.ndarray:
        g1 = 1.0 + (t_val ** beta)
        g2 = math.sin(math.pi * t_val)
        return -(op.A_IB @ phi_b1) * g1 - (op.A_IB @ phi_b2) * g2

    U_ref_tot, _ = solve_pde_v4_1_soe_l2_1sigma(op, t, beta, u0, rhs_total, eps_soe=1e-10, pcg_tol=1e-11)
    U_ref_bnd, _ = solve_pde_v4_1_soe_l2_1sigma(op, t, beta, u0, rhs_bnd_only, eps_soe=1e-10, pcg_tol=1e-11)
    U_ref_src = U_ref_tot - U_ref_bnd  # isolated weak-source response

    # Buggy coupled ACA-RKSM (aca_tol=1e-5, s_min=1e-2*alpha_N)
    U_bug_tot, st_bug = v4_aca_rksm(
        op, t, beta, u0, F_I, G_B, scheme="l2_1sigma", n_shifts=12,
        aca_tol=1e-5, eps_soe=1e-10, decoupled=False, use_fixed_smin=False
    )
    U_bug_bnd, _ = v4_aca_rksm(
        op, t, beta, u0, np.zeros_like(F_I), G_B, scheme="l2_1sigma", n_shifts=12,
        aca_tol=1e-5, eps_soe=1e-10, decoupled=False, use_fixed_smin=False
    )
    U_bug_src = U_bug_tot - U_bug_bnd

    # Fixed decoupled v4.1 ACA-RKSM (aca_tol=1e-5, s_min=1e-2*T^{-beta})
    U_fix_tot, st_fix = v4_aca_rksm(
        op, t, beta, u0, F_I, G_B, scheme="l2_1sigma", n_shifts=12,
        aca_tol=1e-5, eps_soe=1e-10, decoupled=True, use_fixed_smin=True
    )
    U_fix_bnd, _ = v4_aca_rksm(
        op, t, beta, u0, np.zeros_like(F_I), G_B, scheme="l2_1sigma", n_shifts=12,
        aca_tol=1e-5, eps_soe=1e-10, decoupled=True, use_fixed_smin=True
    )
    U_fix_src = U_fix_tot - U_fix_bnd

    err_bug_tot = float(np.linalg.norm(U_bug_tot - U_ref_tot) / np.linalg.norm(U_ref_tot))
    err_bug_src = float(np.linalg.norm(U_bug_src - U_ref_src) / np.linalg.norm(U_ref_src))
    err_fix_tot = float(np.linalg.norm(U_fix_tot - U_ref_tot) / np.linalg.norm(U_ref_tot))
    err_fix_src = float(np.linalg.norm(U_fix_src - U_ref_src) / np.linalg.norm(U_ref_src))

    assert err_bug_src > 0.5, f"Expected buggy coupled ACA to swamp weak f_I, got {err_bug_src}"
    assert err_fix_tot < 1e-7, f"Fixed v4_aca_rksm total rel_err too high: {err_fix_tot}"
    assert err_fix_src < 1e-7, f"Fixed v4_aca_rksm weak-source rel_err too high: {err_fix_src}"

    print(
        f"  ||G_B||/||F_I|| = {scale_ratio:.2e} | "
        f"Buggy coupled: tot_err={err_bug_tot:.2e}, weak_src_err={err_bug_src:.2e}, s_min={st_bug['s_min']:.3e}"
    )
    print(
        f"  [PASS] Fixed decoupled: tot_err={err_fix_tot:.2e}, weak_src_err={err_fix_src:.2e}, "
        f"s_min={st_fix['s_min']:.3e}, dim={int(st_fix['subspace_dim'])}"
    )

    return {
        "passed": True,
        "grid": "32x32",
        "N": N,
        "beta": beta,
        "norm_G_B": norm_GB,
        "norm_F_I": norm_FI,
        "scale_ratio": scale_ratio,
        "buggy_coupled": {
            "rel_err_total": err_bug_tot,
            "rel_err_weak_source": err_bug_src,
            "s_min": st_bug["s_min"],
            "subspace_dim": int(st_bug["subspace_dim"]),
            "rank_combined": int(st_bug["rank_f"]),
        },
        "fixed_decoupled": {
            "rel_err_total": err_fix_tot,
            "rel_err_weak_source": err_fix_src,
            "s_min": st_fix["s_min"],
            "subspace_dim": int(st_fix["subspace_dim"]),
            "rank_f": int(st_fix["rank_f"]),
            "rank_g": int(st_fix["rank_g"]),
        },
    }


# =============================================================================
# v3-Aligned 2D Benchmark (32x32 & 64x64, 25:1 contrast, Robin + Dirichlet)
# =============================================================================


def run_v3_alignment_benchmarks() -> Dict[str, Any]:
    print("=== v3-Aligned 2D Variable-Coefficient (25:1) Benchmarks ===")
    beta = 0.6
    T = 1.0
    g1pb = gamma_fn(1.0 + beta)
    g3mb = gamma_fn(3.0 - beta)
    cases = [
        (32, 64),
        (32, 256),
        (64, 64),
        (64, 256),
        (64, 1024),
    ]
    rows: List[Dict[str, Any]] = []

    for n, N in cases:
        op = build_2d_variable_operator(n)
        t_grad = build_graded_mesh(N=N, T=T, gamma=(2.0 - beta) / beta)
        t_qgrad = build_quasi_graded_mesh(N=N, T=T, beta=beta, gamma=2.0 / beta, r_max=1.75)

        # Manufactured separable exact solution with t^beta singularity + time-varying Dirichlet BC:
        # u_ex(x,y,t) = (1 + t^beta + 0.5 t^2) * (0.2 + sin(pi x) sin(pi y))
        phi_int = 0.2 + np.sin(math.pi * op.x_int) * np.sin(math.pi * op.y_int)
        phi_bnd = 0.2 + np.sin(math.pi * op.x_bnd) * np.sin(math.pi * op.y_bnd)
        A_phi = op.A_II @ phi_int + op.A_IB @ phi_bnd
        bnd_vec = -(op.A_IB @ phi_bnd)

        def u_ex_time(tv: float) -> float:
            return 1.0 + (tv ** beta) + 0.5 * (tv ** 2)

        def caputo_time(tv: float) -> float:
            return g1pb + (tv ** (2.0 - beta)) / g3mb

        # Discrete-consistent RHS so temporal error is isolated cleanly from spatial FD error:
        # ^C D_t^beta u_I + A_II u_I = [caputo(t)*phi_int + u(t)*A_phi] + u(t)*(-A_IB phi_bnd)
        def rhs_fn(tv: float) -> np.ndarray:
            return caputo_time(tv) * phi_int + u_ex_time(tv) * A_phi + u_ex_time(tv) * bnd_vec

        u0 = phi_int.copy()
        u_ex_T = u_ex_time(T) * phi_int

        # 1) Direct-LU-L1 (run for N <= 256; for 64x64 N=1024 run direct for N=1024 only if fast,
        #    actually 64x64 splu takes ~4ms * 1024 ~ 4.1s, very fast! Let's run it!)
        U_dir, t_dir = solve_pde_direct_l1(op, t_grad, beta, u0, rhs_fn)
        err_dir_exact = float(np.linalg.norm(U_dir[-1] - u_ex_T) / np.linalg.norm(u_ex_T))

        # 2) v3 Grouped-LU-PCG + SOE-L1
        U_v3, st_v3 = solve_pde_v3_grouped_lu_soe_l1(op, t_grad, beta, u0, rhs_fn, eps_soe=1e-10)
        err_v3_vs_dir = float(np.linalg.norm(U_v3 - U_dir) / np.linalg.norm(U_dir))
        err_v3_exact = float(np.linalg.norm(U_v3[-1] - u_ex_T) / np.linalg.norm(u_ex_T))
        sp_v3 = t_dir / st_v3["time_s"]

        # 3) v4.1 Grouped-LU-PCG + SOE-L2-1_sigma (quasi-graded mesh)
        U_v4, st_v4 = solve_pde_v4_1_soe_l2_1sigma(op, t_qgrad, beta, u0, rhs_fn, eps_soe=1e-10)
        err_v4_exact = float(np.linalg.norm(U_v4[-1] - u_ex_T) / np.linalg.norm(u_ex_T))
        sp_v4 = t_dir / st_v4["time_s"]

        # 4) v4.1 Decoupled ACA-RKSM (SOE-L2-1_sigma on quasi-graded mesh)
        tau_q = np.diff(t_qgrad)
        sigma = 1.0 - 0.5 * beta
        t_col = t_qgrad[:-1] + sigma * tau_q
        c_vec = np.array([caputo_time(float(tv)) for tv in t_col])
        u_vec = np.array([u_ex_time(float(tv)) for tv in t_col])
        F_I_mat = np.outer(phi_int, c_vec) + np.outer(A_phi, u_vec)
        G_B_mat = np.outer(bnd_vec, u_vec)
        U_rksm, st_rksm = v4_aca_rksm(
            op, t_qgrad, beta, u0, F_I_mat, G_B_mat, scheme="l2_1sigma",
            n_shifts=12, aca_tol=1e-10, eps_soe=1e-10, decoupled=True, use_fixed_smin=True
        )
        err_rksm_vs_v4 = float(np.linalg.norm(U_rksm - U_v4) / np.linalg.norm(U_v4))
        err_rksm_exact = float(np.linalg.norm(U_rksm[-1] - u_ex_T) / np.linalg.norm(u_ex_T))
        sp_rksm = t_dir / st_rksm["time_s"]

        row = {
            "grid": f"{n}x{n}",
            "ndof": op.ndof,
            "N": N,
            "contrast_actual": op.a_max / op.a_min,
            "direct_l1": {"time_s": t_dir, "rel_err_exact_T": err_dir_exact},
            "v3_grouped_lu_soe_l1": {
                "time_s": st_v3["time_s"],
                "speedup_vs_direct": sp_v3,
                "rel_err_vs_direct": err_v3_vs_dir,
                "rel_err_exact_T": err_v3_exact,
                "num_lu": int(st_v3["num_lu"]),
                "avg_pcg_iters": st_v3["avg_pcg_iters"],
                "n_exp": int(st_v3["n_exp"]),
            },
            "v4_1_soe_l2_1sigma": {
                "time_s": st_v4["time_s"],
                "speedup_vs_direct": sp_v4,
                "rel_err_exact_T": err_v4_exact,
                "accuracy_gain_vs_l1": err_dir_exact / max(err_v4_exact, 1e-30),
                "num_lu": int(st_v4["num_lu"]),
                "avg_pcg_iters": st_v4["avg_pcg_iters"],
                "n_exp_raw": int(st_v4["n_exp_raw"]),
                "n_exp_compressed": int(st_v4["n_exp"]),
            },
            "v4_1_aca_rksm_l2_1sigma": {
                "time_s": st_rksm["time_s"],
                "speedup_vs_direct": sp_rksm,
                "rel_err_vs_v4_full": err_rksm_vs_v4,
                "rel_err_exact_T": err_rksm_exact,
                "subspace_dim": int(st_rksm["subspace_dim"]),
                "num_lu": int(st_rksm["num_lu"]),
            },
        }
        rows.append(row)
        print(
            f"  {n}x{n} N={N:4d} | Dir-L1: {t_dir:.3f}s (ex={err_dir_exact:.2e}) | "
            f"v3-SOE-L1: {st_v3['time_s']:.3f}s ({sp_v3:.2f}x, vsDir={err_v3_vs_dir:.2e}) | "
            f"v4.1-L2-1s: {st_v4['time_s']:.3f}s ({sp_v4:.2f}x, ex={err_v4_exact:.2e}, {err_dir_exact/max(err_v4_exact,1e-30):.1f}x more accurate) | "
            f"v4.1-RKSM: {st_rksm['time_s']:.3f}s ({sp_rksm:.1f}x, vsFull={err_rksm_vs_v4:.2e})"
        )

    return {"beta": beta, "T": T, "cases": rows}


def main() -> None:
    t_total = time.perf_counter()
    env_info = check_single_thread_env()
    print("BLAS Thread Env:", env_info)

    rt1 = run_red_team_1()
    rt2 = run_red_team_2()
    rt3 = run_red_team_3()
    bench = run_v3_alignment_benchmarks()

    total_time = time.perf_counter() - t_total
    results = {
        "env": env_info,
        "pyamg_installed": HAS_PYAMG,
        "total_runtime_s": total_time,
        "red_team_1": rt1,
        "red_team_2": rt2,
        "red_team_3": rt3,
        "v3_alignment_benchmarks": bench,
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL RED-TEAM TESTS PASSED. Total runtime: {total_time:.2f}s. Saved results.json.")


if __name__ == "__main__":
    main()

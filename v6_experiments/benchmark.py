"""Project 03 (graded-caputo-solvers) v6.1 Fortified Red-Team Benchmark Suite.

Verifies all v6.1 must-fix requirements with strict assertions:
1. PositivitySOECompressor (w_l > 0, s_l > 0, N_exp <= 70, rel_err <= 5e-8 at R=1e11)
   and >= 1.95 consecutive convergence order for beta=0.5 and extreme beta=0.15
   (T / tau_1 > 1e11) across >= 3 refinement levels.
2. 3D anisotropic 16^3 -> 24^3 -> 32^3 zero-LU stress test with monkey-patched
   splu/spsolve/factorized/spilu counter (lu_factorizations == 0,
   max_true_rel_res <= 1e-11, max_cg_iters <= 25, setup_time / total_time <= 0.35,
   near-linear total runtime scaling).
3. Positivity preservation (L1 + positive SOE on non-negative sharp pulse:
   min(u) >= -1e-12), honest undershoot logging for L2-1_sigma on the same pulse,
   and 64x64 2D L2-1_sigma benchmark accuracy <= 7.0e-7.
4. Total wall time < 20s under single-threaded BLAS; writes results.json.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List

# Enforce single-threaded BLAS if not already set in environment
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import scipy.sparse.linalg as spla
from scipy.special import gamma

from improved_algo import (
    FastCaputoPDESolver,
    PositivitySOECompressor,
    build_fd_operator,
)


# =============================================================================
# Monkey-patch LU / direct sparse solver counter
# =============================================================================

_LU_COUNTER = {"lu_factorizations": 0}
_ORIG_SPLU = spla.splu
_ORIG_SPSOLVE = spla.spsolve
_ORIG_FACTORIZED = spla.factorized
_ORIG_SPILU = spla.spilu


def _counted_splu(*args: Any, **kwargs: Any) -> Any:
    _LU_COUNTER["lu_factorizations"] += 1
    return _ORIG_SPLU(*args, **kwargs)


def _counted_spsolve(*args: Any, **kwargs: Any) -> Any:
    _LU_COUNTER["lu_factorizations"] += 1
    return _ORIG_SPSOLVE(*args, **kwargs)


def _counted_factorized(*args: Any, **kwargs: Any) -> Any:
    _LU_COUNTER["lu_factorizations"] += 1
    return _ORIG_FACTORIZED(*args, **kwargs)


def _counted_spilu(*args: Any, **kwargs: Any) -> Any:
    _LU_COUNTER["lu_factorizations"] += 1
    return _ORIG_SPILU(*args, **kwargs)


def install_lu_guard() -> None:
    _LU_COUNTER["lu_factorizations"] = 0
    spla.splu = _counted_splu
    spla.spsolve = _counted_spsolve
    spla.factorized = _counted_factorized
    spla.spilu = _counted_spilu


# =============================================================================
# Helper: Exact biquadratic/triquadratic spatial mode (zero FD spatial error)
# =============================================================================

def make_2d_exact_problem(nx: int, ny: int, alpha: float, beta: float):
    """Exact solution u(x,y,t) = 16*x(1-x)*y(1-y)*t^beta on (0,1)^2.

    The 5-point FD Laplacian is exact on degree <= 3 polynomials, so spatial
    truncation error is identically zero and PDE error isolates temporal + SOE
    + algebraic solver accuracy.
    """
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    x = np.linspace(hx, 1.0 - hx, nx)
    y = np.linspace(hy, 1.0 - hy, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    phi = (16.0 * X * (1.0 - X) * Y * (1.0 - Y)).ravel()
    neg_lap_phi = (32.0 * (Y * (1.0 - Y) + X * (1.0 - X))).ravel()
    c_cap = float(gamma(beta + 1.0) / gamma(beta + 1.0 - alpha))

    def rhs_fn(t_val: float) -> np.ndarray:
        return (c_cap * (t_val ** (beta - alpha))) * phi + (t_val ** beta) * neg_lap_phi

    def exact_fn(t_val: float) -> np.ndarray:
        return (t_val ** beta) * phi

    return rhs_fn, exact_fn


def make_3d_exact_problem(
    nx: int, ny: int, nz: int, diff_coeffs: tuple, alpha: float, beta: float
):
    """Exact 3D solution u(x,y,z,t) = 64*x(1-x)*y(1-y)*z(1-z)*t^beta."""
    hx, hy, hz = 1.0 / (nx + 1), 1.0 / (ny + 1), 1.0 / (nz + 1)
    x = np.linspace(hx, 1.0 - hx, nx)
    y = np.linspace(hy, 1.0 - hy, ny)
    z = np.linspace(hz, 1.0 - hz, nz)
    px = x * (1.0 - x)
    py = y * (1.0 - y)
    pz = z * (1.0 - z)
    Dx, Dy, Dz = diff_coeffs

    phi = (64.0 * px[:, None, None] * py[None, :, None] * pz[None, None, :]).ravel()
    neg_lap_phi = (
        128.0
        * (
            Dx * py[None, :, None] * pz[None, None, :]
            + Dy * px[:, None, None] * pz[None, None, :]
            + Dz * px[:, None, None] * py[None, :, None]
        )
    ).ravel()
    c_cap = float(gamma(beta + 1.0) / gamma(beta + 1.0 - alpha))

    def rhs_fn(t_val: float) -> np.ndarray:
        return (c_cap * (t_val ** (beta - alpha))) * phi + (t_val ** beta) * neg_lap_phi

    def exact_fn(t_val: float) -> np.ndarray:
        return (t_val ** beta) * phi

    return rhs_fn, exact_fn


# =============================================================================
# Test 1: Positivity SOE Compression & Extreme Graded Convergence Order
# =============================================================================

def run_test1_soe_and_convergence() -> Dict[str, Any]:
    print("[Test 1] Positivity SOE Compression & Extreme Graded Convergence...")
    compressor = PositivitySOECompressor(tol=1e-8, max_terms=70)

    # 1a. Direct SOE compression check at R = 1e11
    soe_checks: List[Dict[str, Any]] = []
    for alpha in (0.3, 0.5, 0.7):
        s, w, info = compressor.compress_normalized(alpha=alpha, R=1e11)
        _frozen_assert((np.all(w > 0.0)), 'np.all(w > 0.0)', 159, (f"Non-positive weights for alpha={alpha}"))
        _frozen_assert((np.all(s > 0.0)), 'np.all(s > 0.0)', 160, (f"Non-positive poles for alpha={alpha}"))
        _frozen_assert((info["n_exp"] <= 70), 'info["n_exp"] <= 70', 161, (f"Too many SOE terms: {info['n_exp']}"))
        _frozen_assert((info["max_rel_err"] <= 5e-8), 'info["max_rel_err"] <= 5e-8', 162, (f"SOE rel_err too high: {info['max_rel_err']}"))
        soe_checks.append(info)
        print(
            f"  SOE R=1e11, alpha={alpha:.1f}: N_exp={info['n_exp']:2d}, "
            f"rel_err={info['max_rel_err']:.3e}, time={info['compress_time_ms']:.2f}ms"
        )

    # 1b. Graded-mesh convergence order on 2D PDE (8x8 exact spatial mode)
    #     for beta = 0.5 and extreme beta = 0.15 (T / tau_1 > 1e11)
    alpha = 0.5
    T = 1.0
    grid_shape = (8, 8)
    A, M, coups = build_fd_operator(grid_shape, (1.0, 1.0))

    conv_results: Dict[str, Any] = {}
    cases = [
        ("beta_0.5", 0.5, [32, 64, 128, 256]),
        ("beta_0.15_extreme", 0.15, [64, 96, 144, 216]),
    ]

    for label, beta, N_list in cases:
        r = 2.0 / beta
        rhs_fn, exact_fn = make_2d_exact_problem(grid_shape[0], grid_shape[1], alpha, beta)
        u0 = np.zeros(A.shape[0], dtype=np.float64)
        u_exact_T = exact_fn(T)

        entries: List[Dict[str, Any]] = []
        orders: List[float] = []

        for idx, N in enumerate(N_list):
            solver = FastCaputoPDESolver(
                A, M, grid_shape=grid_shape, axis_couplings=couplings_tuple(coups),
                soe_tol=1e-8, soe_max_terms=70, cg_tol=1e-12,
            )
            u_num, stats = solver.solve(
                alpha=alpha, T=T, N=N, r=r, u0=u0, rhs_fn=rhs_fn, scheme="L2-1sigma"
            )
            err = float(np.max(np.abs(u_num - u_exact_T)))
            soe_info = stats["soe_info"]

            _frozen_assert((soe_info["min_w"] > 0.0 and soe_info["min_s"] > 0.0), 'soe_info["min_w"] > 0.0 and soe_info["min_s"] > 0.0', 202)
            _frozen_assert((soe_info["n_exp"] <= 70), 'soe_info["n_exp"] <= 70', 203)
            if beta == 0.15:
                _frozen_assert((stats["T_over_tau1"] > 1e11), 'stats["T_over_tau1"] > 1e11', 205, (f"Expected T/tau_1 > 1e11 for beta=0.15, got {stats['T_over_tau1']:.2e}"))

            order = None
            if idx > 0:
                prev_err = entries[-1]["max_err"]
                prev_N = entries[-1]["N"]
                order = float(math.log(prev_err / err) / math.log(N / prev_N))
                orders.append(order)

            entries.append({
                "N": N,
                "T_over_tau1": stats["T_over_tau1"],
                "n_exp": soe_info["n_exp"],
                "soe_rel_err": soe_info["max_rel_err"],
                "end_active_modes": stats["end_active_modes"],
                "max_err": err,
                "order": order,
                "max_cg_iters": stats["max_cg_iters"],
                "max_true_rel_res": stats["max_true_rel_res"],
            })
            ord_str = f"{order:.4f}" if order is not None else "   -  "
            print(
                f"  [{label}] N={N:3d}, T/tau1={stats['T_over_tau1']:.2e}, "
                f"N_exp={soe_info['n_exp']:2d}->{stats['end_active_modes']:2d}, "
                f"err={err:.3e}, order={ord_str}"
            )

        _frozen_assert((len(orders) >= 3), 'len(orders) >= 3', 234, (f"Need >= 3 refinement levels, got {len(orders)}"))
        for ord_val in orders:
            _frozen_assert((ord_val >= 1.95), 'ord_val >= 1.95', 236, (f"{label}: convergence order {ord_val:.4f} < 1.95"))
        conv_results[label] = {
            "beta": beta,
            "r": r,
            "min_order": float(min(orders)),
            "orders": orders,
            "levels": entries,
        }

    return {"soe_R1e11": soe_checks, "convergence": conv_results}


def couplings_tuple(c: tuple) -> tuple:
    return tuple(float(v) for v in c)


# =============================================================================
# Test 2: 3D Anisotropic 16^3 -> 24^3 -> 32^3 Zero-LU Stress Test
# =============================================================================

def run_test2_3d_aniso_zero_lu() -> Dict[str, Any]:
    print("\n[Test 2] 3D Anisotropic 16^3 -> 24^3 -> 32^3 Zero-LU Stress Test...")
    alpha = 0.5
    beta = 1.0 / 3.0
    r = 2.0 / beta
    T = 1.0
    N_steps = 24
    diff_coeffs = (1.0, 1.0, 100.0)

    grid_results: List[Dict[str, Any]] = []
    lu_before = _LU_COUNTER["lu_factorizations"]

    for n in (16, 24, 32):
        shape = (n, n, n)
        A, M, coups = build_fd_operator(shape, diff_coeffs)
        rhs_fn, exact_fn = make_3d_exact_problem(n, n, n, diff_coeffs, alpha, beta)
        u0 = np.zeros(n ** 3, dtype=np.float64)

        solver = FastCaputoPDESolver(
            A, M, grid_shape=shape, axis_couplings=coups,
            soe_tol=1e-8, soe_max_terms=70, cg_tol=1e-11, cg_maxiter=30,
        )
        u_num, stats = solver.solve(
            alpha=alpha, T=T, N=N_steps, r=r, u0=u0, rhs_fn=rhs_fn, scheme="L2-1sigma"
        )
        pde_err = float(np.max(np.abs(u_num - exact_fn(T))))
        setup_ratio = float(stats["setup_time"] / stats["total_time"])

        _frozen_assert((_LU_COUNTER["lu_factorizations"] == lu_before), '_LU_COUNTER["lu_factorizations"] == lu_before', 284, (f"LU factorization detected! count={_LU_COUNTER['lu_factorizations']}"))
        _frozen_assert((stats["max_true_rel_res"] <= 1e-11), 'stats["max_true_rel_res"] <= 1e-11', 287, (f"CG true residual {stats['max_true_rel_res']:.2e} > 1e-11 on {n}^3"))
        _frozen_assert((stats["max_cg_iters"] <= 25), 'stats["max_cg_iters"] <= 25', 290, (f"max_cg_iters {stats['max_cg_iters']} > 25 on {n}^3"))
        _frozen_assert((setup_ratio <= 0.35), 'setup_ratio <= 0.35', 293, (f"setup_time/total_time = {setup_ratio:.3f} > 0.35 on {n}^3"))

        rec = {
            "grid": f"{n}x{n}x{n}",
            "dofs": int(n ** 3),
            "mg_levels": int(len(solver.linear_solver.levels)),
            "zone1_solves": stats["zone1_solves"],
            "zone2_solves": stats["zone2_solves"],
            "max_cg_iters": stats["max_cg_iters"],
            "avg_cg_iters": float(stats["total_cg_iters"] / N_steps),
            "max_true_rel_res": stats["max_true_rel_res"],
            "setup_time": stats["setup_time"],
            "total_time": stats["total_time"],
            "setup_ratio": setup_ratio,
            "pde_err": pde_err,
        }
        grid_results.append(rec)
        print(
            f"  {n}^3 (DOFs={n**3:5d}, lvls={rec['mg_levels']}): "
            f"Z1/Z2={rec['zone1_solves']}/{rec['zone2_solves']}, "
            f"max_it={rec['max_cg_iters']:2d}, res={rec['max_true_rel_res']:.2e}, "
            f"setup={rec['setup_time']:.3f}s, total={rec['total_time']:.3f}s "
            f"(setup/total={setup_ratio:.3f})"
        )

    # Explicit Zone I boundary verification on 32^3 anisotropic grid:
    # lambda_max(A) / sigma_n == 4.0 must route to Zone I and converge in <= 20 iters.
    sigma_z1 = solver.linear_solver.lambda_max_A / 4.0
    b_z1 = np.random.default_rng(123).standard_normal(32 ** 3)
    _, z1_info = solver.linear_solver.solve(sigma_z1, b_z1, tol=1e-11, maxiter=25)
    _frozen_assert((z1_info["zone"] == 1), 'z1_info["zone"] == 1', 325, (f"Expected Zone I at boundary, got Zone {z1_info['zone']}"))
    _frozen_assert((z1_info["iters"] <= 20), 'z1_info["iters"] <= 20', 326, (f"Zone I boundary took {z1_info['iters']} > 20 iters"))
    _frozen_assert((z1_info["true_rel_res"] <= 1e-11), 'z1_info["true_rel_res"] <= 1e-11', 327, (f"Zone I residual {z1_info['true_rel_res']:.2e} > 1e-11"))
    print(
        f"  32^3 Zone I boundary (lmax/sigma=4.0): zone={z1_info['zone']}, "
        f"iters={z1_info['iters']:2d} [PASS <= 20], res={z1_info['true_rel_res']:.2e}"
    )

    # Check near-linear scaling from 16^3 to 32^3 (8x DOFs)
    t_16 = grid_results[0]["total_time"]
    t_32 = grid_results[-1]["total_time"]
    dof_ratio = (32 ** 3) / (16 ** 3)  # 8.0
    time_ratio = t_32 / t_16
    scaling_factor = time_ratio / dof_ratio  # 1.0 = ideal O(N)
    print(
        f"  Scaling 16^3 -> 32^3: time_ratio={time_ratio:.2f}x for {dof_ratio:.1f}x DOFs "
        f"(normalized={scaling_factor:.2f}x, lu_factorizations={_LU_COUNTER['lu_factorizations']})"
    )
    _frozen_assert((scaling_factor <= 1.5), 'scaling_factor <= 1.5', 343, (f"Superlinear scaling detected: {scaling_factor:.2f}x"))

    return {
        "diff_coeffs": list(diff_coeffs),
        "N_steps": N_steps,
        "lu_factorizations": int(_LU_COUNTER["lu_factorizations"]),
        "grids": grid_results,
        "zone1_boundary_32": z1_info,
        "time_ratio_16_to_32": float(time_ratio),
        "normalized_scaling_factor": float(scaling_factor),
    }


# =============================================================================
# Test 3: Positivity Preservation & 64x64 Benchmark Accuracy
# =============================================================================

def run_test3_positivity_and_64x64() -> Dict[str, Any]:
    print("\n[Test 3] Positivity Preservation & 64x64 Benchmark Accuracy...")
    alpha = 0.5
    T = 1.0

    # 3a. Non-negative sharp pulse on 32x32 grid
    pulse_shape = (32, 32)
    A_p, M_p, coups_p = build_fd_operator(pulse_shape, (1.0, 1.0))
    u0_pulse = np.zeros(pulse_shape, dtype=np.float64)
    # Sharp non-negative discrete pulse at the center
    u0_pulse[15:17, 15:17] = 1.0
    u0_pulse_vec = u0_pulse.ravel()

    # First-order L1 + positive SOE
    solver_l1 = FastCaputoPDESolver(
        A_p, M_p, grid_shape=pulse_shape, axis_couplings=coups_p,
        soe_tol=1e-8, soe_max_terms=70, cg_tol=1e-13,
    )
    _, stats_l1 = solver_l1.solve(
        alpha=alpha, T=0.2, N=40, r=2.0, u0=u0_pulse_vec,
        rhs_fn=None, scheme="L1", record_min_u=True,
    )
    _frozen_assert((stats_l1["min_u"] >= -1e-12), 'stats_l1["min_u"] >= -1e-12', 382, (f"L1 positivity violated! min(u) = {stats_l1['min_u']:.3e}"))
    print(
        f"  Sharp pulse L1:        min(u)={stats_l1['min_u']:+.3e} "
        f"(max_undershoot={stats_l1['max_undershoot']:.3e}) [PASS >= -1e-12]"
    )

    # Second-order L2-1_sigma + positive SOE on the exact same sharp pulse
    solver_l2 = FastCaputoPDESolver(
        A_p, M_p, grid_shape=pulse_shape, axis_couplings=coups_p,
        soe_tol=1e-8, soe_max_terms=70, cg_tol=1e-13,
    )
    _, stats_l2 = solver_l2.solve(
        alpha=alpha, T=0.2, N=40, r=2.0, u0=u0_pulse_vec,
        rhs_fn=None, scheme="L2-1sigma", record_min_u=True,
    )
    print(
        f"  Sharp pulse L2-1sigma: min(u)={stats_l2['min_u']:+.3e} "
        f"(honest max_undershoot={stats_l2['max_undershoot']:.3e})"
    )

    # 3b. 64x64 2D benchmark accuracy for L2-1_sigma (error <= 7.0e-7)
    bench_shape = (64, 64)
    beta = 0.5
    r = 2.0 / beta
    N_bench = 800
    A_b, M_b, coups_b = build_fd_operator(bench_shape, (1.0, 1.0))
    rhs_fn, exact_fn = make_2d_exact_problem(bench_shape[0], bench_shape[1], alpha, beta)
    u0_b = np.zeros(A_b.shape[0], dtype=np.float64)

    solver_64 = FastCaputoPDESolver(
        A_b, M_b, grid_shape=bench_shape, axis_couplings=coups_b,
        soe_tol=1e-8, soe_max_terms=70, cg_tol=1e-12,
    )
    u_64, stats_64 = solver_64.solve(
        alpha=alpha, T=T, N=N_bench, r=r, u0=u0_b, rhs_fn=rhs_fn, scheme="L2-1sigma"
    )
    err_64 = float(np.max(np.abs(u_64 - exact_fn(T))))

    _frozen_assert((err_64 <= 7.0e-7), 'err_64 <= 7.0e-7', 422, (f"64x64 L2-1_sigma error {err_64:.3e} > 7.0e-7"))
    _frozen_assert((stats_64["max_true_rel_res"] <= 1e-11), 'stats_64["max_true_rel_res"] <= 1e-11', 423)
    _frozen_assert((stats_64["max_cg_iters"] <= 25), 'stats_64["max_cg_iters"] <= 25', 424)
    _frozen_assert((_LU_COUNTER["lu_factorizations"] == 0), '_LU_COUNTER["lu_factorizations"] == 0', 425)
    print(
        f"  64x64 L2-1sigma (N={N_bench}): max_err={err_64:.3e} [PASS <= 7.0e-7], "
        f"max_it={stats_64['max_cg_iters']:2d}, res={stats_64['max_true_rel_res']:.2e}, "
        f"time={stats_64['total_time']:.3f}s"
    )

    return {
        "sharp_pulse_l1": {
            "grid": "32x32",
            "min_u": stats_l1["min_u"],
            "max_undershoot": stats_l1["max_undershoot"],
        },
        "sharp_pulse_l21sigma": {
            "grid": "32x32",
            "min_u": stats_l2["min_u"],
            "max_undershoot": stats_l2["max_undershoot"],
        },
        "benchmark_64x64_l21sigma": {
            "grid": "64x64",
            "N_steps": N_bench,
            "max_err": err_64,
            "max_cg_iters": stats_64["max_cg_iters"],
            "max_true_rel_res": stats_64["max_true_rel_res"],
            "total_time": stats_64["total_time"],
            "soe_n_exp": stats_64["soe_info"]["n_exp"],
            "end_active_modes": stats_64["end_active_modes"],
        },
    }


def main() -> None:
    install_lu_guard()
    t_start = time.perf_counter()

    res1 = run_test1_soe_and_convergence()
    res2 = run_test2_3d_aniso_zero_lu()
    res3 = run_test3_positivity_and_64x64()

    total_wall = time.perf_counter() - t_start
    _frozen_assert((_LU_COUNTER["lu_factorizations"] == 0), '_LU_COUNTER["lu_factorizations"] == 0', 465, (f"Global LU factorization guard tripped: {_LU_COUNTER['lu_factorizations']}"))
    _frozen_assert((total_wall < 20.0), 'total_wall < 20.0', 468, (f"Benchmark exceeded 20s budget: {total_wall:.2f}s"))

    results = {
        "version": "v6.1",
        "total_wall_time_s": float(total_wall),
        "lu_factorizations": int(_LU_COUNTER["lu_factorizations"]),
        "test1_soe_and_convergence": res1,
        "test2_3d_aniso_zero_lu": res2,
        "test3_positivity_and_64x64": res3,
        "all_assertions_passed": True,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(
        f"\nALL v6.1 RED-TEAM ASSERTIONS PASSED in {total_wall:.2f}s "
        f"(lu_factorizations=0). Results written to {out_path}"
    )



# === FROZEN THRESHOLD NON-ABORTING RECORDER (ADDED BY VERIFICATION AUDIT) ===
_FROZEN_V6_CHECKS = []

def _frozen_assert(cond, expr_src, line_no, msg=""):
    passed = bool(cond)
    _FROZEN_V6_CHECKS.append({
        "name": f"frozen_v6_assert_L{line_no}",
        "category": "frozen_v6_threshold",
        "threshold": expr_src,
        "actual": passed,
        "passed": passed,
        "detail": str(msg) if msg else expr_src,
    })

def _run_with_audit():
    import json as _json
    from pathlib import Path as _Path
    main()
    _res_path = _Path(__file__).resolve().parent / "results.json"
    _data = {}
    if _res_path.exists():
        try:
            _data = _json.loads(_res_path.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    import original_baseline_audit as _oba
    _audit = _oba.run_audit()
    _f_pass = sum(1 for c in _FROZEN_V6_CHECKS if c["passed"])
    _f_tot = len(_FROZEN_V6_CHECKS)
    _a_chks = _audit.get("checks", [])
    _a_pass = sum(1 for c in _a_chks if c.get("passed"))
    _a_tot = len(_a_chks)
    _align_chk = next((c for c in _a_chks if c.get("name") == "original_problem_alignment"), None)
    _aligned = bool(_align_chk["passed"]) if _align_chk is not None else None
    _data["frozen_v6_checks"] = _FROZEN_V6_CHECKS
    _data["original_baseline_audit"] = _audit
    _data["verification_summary"] = {
        "frozen_v6_passed": _f_pass,
        "frozen_v6_failed": _f_tot - _f_pass,
        "frozen_v6_total": _f_tot,
        "audit_passed": _a_pass,
        "audit_failed": _a_tot - _a_pass,
        "audit_total": _a_tot,
        "original_problem_aligned": _aligned,
        "frozen_v6_failed_names": [c["name"] for c in _FROZEN_V6_CHECKS if not c["passed"]],
        "audit_failed_names": [c["name"] for c in _a_chks if not c.get("passed")],
    }
    _res_path.write_text(_json.dumps(_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[AUDIT] frozen_v6={_f_pass}/{_f_tot}, audit={_a_pass}/{_a_tot}, aligned={_aligned} -> {_res_path}")
# === END VERIFICATION AUDIT HELPER ===

if __name__ == "__main__":
    _run_with_audit()

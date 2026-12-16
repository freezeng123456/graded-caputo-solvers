"""
03_graded-caputo-solvers (v5.1) reproducible benchmark & red-team suite.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import scipy.sparse as sp

from improved_algo import (
    build_positive_soe_log_dls,
    build_quasi_graded_mesh,
    estimate_spectral_radius_dinv_a,
    solve_pde_v51_profiled,
)


def build_2d_spd(n: int):
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)
    e = np.ones(n)
    L1 = sp.diags([-e, 2.0 * e, -e], [-1, 0, 1], shape=(n, n), format="csc") * inv_h2
    I1 = sp.eye(n, format="csc")
    A = (sp.kron(I1, L1) + sp.kron(L1, I1) + sp.eye(n * n, format="csc")).tocsc()
    M = sp.eye(n * n, format="csc")
    xs = np.linspace(h, 1.0 - h, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return A, M, X.ravel(), Y.ravel()


def main() -> None:
    t0 = time.perf_counter()
    results = {"red_team_v5": {}, "benchmarks": {}}

    # Red-Team 1: Strictly positive log-DLS SOE compression across beta=0.3, 0.5, 0.7
    soe_checks = []
    for beta in (0.3, 0.5, 0.7):
        soe = build_positive_soe_log_dls(beta=beta, delta=1e-5, T=1.0, eps=1e-8)
        assert soe.all_positive, f"Non-positive SOE terms for beta={beta}"
        assert soe.max_rel_err < 1e-6, f"SOE weighted rel err too high: {soe.max_rel_err}"
        soe_checks.append({
            "beta": beta,
            "raw_terms": soe.raw_terms,
            "compressed_terms": soe.compressed_terms,
            "max_rel_err": soe.max_rel_err,
            "all_positive": soe.all_positive,
        })
    results["red_team_v5"]["positive_soe_log_dls"] = soe_checks

    # Red-Team 2 & Benchmark: 2D 32x32 and 64x64 profiled runs + power-method rho(D^{-1}A)
    for n, N_steps in ((32, 256), (64, 512)):
        A, M, xv, yv = build_2d_spd(n)
        beta = 0.5
        t_mesh = build_quasi_graded_mesh(N_steps, T=1.0, beta=beta)
        u_spatial = np.sin(math.pi * xv) * np.sin(math.pi * yv)
        Au = A @ u_spatial
        u0 = u_spatial.copy()

        def rhs_fn(t_val: float) -> np.ndarray:
            # Manufactured u(x,t) = (1 + t^beta) * sin(pi x) sin(pi y)
            # ^C D_t^beta (1 + t^beta) = Gamma(1 + beta)
            cap = math.gamma(1.0 + beta)
            return cap * u_spatial + (1.0 + (t_val ** beta)) * Au

        U, stats = solve_pde_v51_profiled(A, M, t_mesh, beta, u0, rhs_fn, eps_soe=1e-8)
        u_exact_T = 2.0 * u_spatial
        rel_err = float(np.linalg.norm(U[-1] - u_exact_T) / np.linalg.norm(u_exact_T))
        assert rel_err < 1e-4, f"PDE error too high at {n}x{n}: {rel_err}"
        results["benchmarks"][f"2d_{n}x{n}_N{N_steps}"] = {
            "rel_err_T": rel_err,
            **stats,
        }

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

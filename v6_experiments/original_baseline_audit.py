"""Audit-only original-problem & head-to-head baseline verifier for graded-caputo-solvers."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import gamma

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
V6_PATH = THIS_DIR / "improved_algo.py"
V5_PATH = REPO_ROOT / "v5_experiments" / "improved_algo.py"
README_PATH = REPO_ROOT / "README.md"


def _clean(x: Any) -> Any:
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return str(v) if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return str(x)


def _load_mod(name: str, path: Path) -> Tuple[Optional[Any], Optional[str]]:
    if not path.is_file():
        return None, f"not found: {path}"
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            return None, f"bad spec: {path}"
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _call_sig(fn: Callable[..., Any], kw: Dict[str, Any], pos: Sequence[Any] = ()) -> Any:
    sig = inspect.signature(fn)
    bound = {k: v for k, v in kw.items() if k in sig.parameters}
    if bound:
        try:
            return fn(**bound)
        except TypeError:
            if pos:
                return fn(*pos)
            raise
    return fn(*pos)


def _final_vec(res: Any, n_dof: int) -> np.ndarray:
    if isinstance(res, dict):
        for k in ("u_final", "u", "u_T", "solution", "sol", "u_hist", "U"):
            if k in res and res[k] is not None:
                try:
                    return _final_vec(res[k], n_dof)
                except ValueError:
                    pass
    elif isinstance(res, (tuple, list)):
        for it in res:
            if isinstance(it, (np.ndarray, dict)):
                try:
                    return _final_vec(it, n_dof)
                except ValueError:
                    pass
    arr = np.asarray(res, dtype=np.float64)
    if arr.ndim == 1 and arr.size == n_dof:
        return arr.copy()
    if arr.ndim == 2:
        if arr.shape[1] == n_dof:
            return arr[-1].copy()
        if arr.shape[0] == n_dof:
            return arr[:, -1].copy()
        if arr.size == n_dof:
            return arr.ravel().copy()
    if arr.ndim == 3 and arr.shape[1] * arr.shape[2] == n_dof:
        return arr[-1].ravel().copy()
    raise ValueError(f"cannot extract shape {arr.shape} -> {n_dof}")


def _extract_soe(raw: Any, alpha: float, delta: float, T: float) -> Dict[str, Any]:
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    if isinstance(raw, dict):
        w = next((np.asarray(raw[k], float).ravel() for k in ("weights", "w", "omega", "coeffs") if k in raw), None)
        s = next((np.asarray(raw[k], float).ravel() for k in ("nodes", "s", "exponents", "lambdas") if k in raw), None)
        if w is not None and s is not None:
            pairs.append((w, s))
    elif isinstance(raw, (tuple, list)):
        arrs = [np.asarray(x, float).ravel() for x in raw if isinstance(x, (np.ndarray, list, tuple)) and np.asarray(x).ndim == 1 and np.asarray(x).size > 0]
        if len(arrs) >= 2 and arrs[0].size == arrs[1].size:
            pairs.extend([(arrs[0], arrs[1]), (arrs[1], arrs[0])])
    else:
        w = next((np.asarray(getattr(raw, k), float).ravel() for k in ("weights", "w", "omega") if hasattr(raw, k)), None)
        s = next((np.asarray(getattr(raw, k), float).ravel() for k in ("nodes", "s", "exponents", "lambdas") if hasattr(raw, k)), None)
        if w is not None and s is not None:
            pairs.append((w, s))
    if not pairs:
        raise ValueError(f"cannot parse SOE output {type(raw)}")
    t_ev = np.geomspace(delta, T, 1500)
    k_raw = t_ev ** (-alpha)
    kernels = [("t^(-alpha)", k_raw), ("t^(-alpha)/Gamma(1-alpha)", k_raw / float(gamma(1.0 - alpha)))]
    best = None
    for w, s in pairs:
        approx = np.exp(np.clip(-np.outer(t_ev, s), -700.0, 700.0)) @ w
        for kn, kv in kernels:
            rel = float(np.max(np.abs(approx - kv) / kv))
            if best is None or rel < best[0]:
                best = (rel, w, s, kn)
    rel, w, s, kn = best
    return {
        "status": "ok",
        "n_modes": int(w.size),
        "kernel_convention": kn,
        "weighted_max_rel_err": rel,
        "min_weight": float(np.min(w)),
        "min_node": float(np.min(s)),
        "all_positive": bool(np.all(w > 0.0) and np.all(s > 0.0)),
    }


def _direct_l1_weights(t: np.ndarray, alpha: float) -> Tuple[List[np.ndarray], float]:
    g2 = float(gamma(2.0 - alpha))
    tau = np.diff(t)
    rows = [((t[n] - t[:n]) ** (1.0 - alpha) - (t[n] - t[1 : n + 1]) ** (1.0 - alpha)) / (g2 * tau[:n]) for n in range(1, len(t))]
    return rows, g2


def _direct_l1_spsolve(A_spd: sp.csc_matrix, M: sp.csc_matrix, t: np.ndarray, alpha: float, u0: np.ndarray, rhs_fn: Callable[[float], np.ndarray]) -> np.ndarray:
    N, n_dof = len(t) - 1, u0.size
    rows, _ = _direct_l1_weights(t, alpha)
    u = u0.astype(np.float64).copy()
    du = np.zeros((N, n_dof), dtype=np.float64)
    for n in range(1, N + 1):
        a = rows[n - 1]
        a0 = float(a[-1])
        rhs = rhs_fn(float(t[n])) + a0 * (M @ u)
        if n > 1:
            rhs = rhs - (M @ (a[:-1] @ du[: n - 1]))
        u_new = np.asarray(spla.spsolve(a0 * M + A_spd, rhs), dtype=np.float64).ravel()
        du[n - 1] = u_new - u
        u = u_new
    return u


def _spectral_fractional_l1(t: np.ndarray, alpha: float, lam_s: float, u0_c: float, rhs_c: Callable[[float], float]) -> float:
    rows, _ = _direct_l1_weights(t, alpha)
    u = float(u0_c)
    du = np.zeros(len(t) - 1, dtype=np.float64)
    for n in range(1, len(t)):
        a = rows[n - 1]
        a0 = float(a[-1])
        hist = float(np.dot(a[:-1], du[: n - 1])) if n > 1 else 0.0
        u_new = (rhs_c(float(t[n])) + a0 * u - hist) / (a0 + lam_s)
        du[n - 1] = u_new - u
        u = u_new
    return u


def _fd_op_and_h(v6_mod: Any, shape: Tuple[int, int]) -> Tuple[sp.csc_matrix, float]:
    nx, ny = shape
    if v6_mod is not None and hasattr(v6_mod, "build_fd_operator"):
        raw = _call_sig(v6_mod.build_fd_operator, {"grid_shape": shape, "diff_coeffs": (1.0, 1.0)}, (shape, (1.0, 1.0)))
        A = sp.csc_matrix(raw[0] if isinstance(raw, tuple) else raw)
        d0 = float(A[0, 0])
        A_spd = -A if d0 < 0.0 else A
        return A_spd, math.sqrt(4.0 / abs(d0)) if abs(d0) > 0 else 1.0 / (nx + 1)
    h = 1.0 / (nx + 1)
    e = np.ones(nx)
    D = sp.diags([-e, 2 * e, -e], [-1, 0, 1], shape=(nx, nx), format="csc") / (h * h)
    I = sp.eye(nx, format="csc")
    return sp.kron(D, I, format="csc") + sp.kron(I, D, format="csc"), h


def _run_v6_pde(v6_mod: Any, shape: Tuple[int, int], alpha: float, schemes: Sequence[str], t: np.ndarray, u0: np.ndarray, rhs: Callable[[float], np.ndarray], eps: float) -> Tuple[np.ndarray, float, str]:
    cls = v6_mod.FastCaputoPDESolver
    sig = inspect.signature(cls.__init__)
    solver, chosen, err = None, schemes[0], None
    for sc in schemes:
        try:
            kw = {k: v for k, v in {"grid_shape": shape, "diff_coeffs": (1.0, 1.0), "alpha": alpha, "beta": alpha, "scheme": sc, "eps": eps, "eps_soe": eps}.items() if k in sig.parameters}
            solver, chosen = cls(**kw), sc
            break
        except Exception as exc:
            err = exc
    if solver is None:
        raise RuntimeError(f"FastCaputoPDESolver init failed: {err}")
    for u_arg, f_arg in ((u0, rhs), (u0.reshape(shape), lambda tv: rhs(tv).reshape(shape))):
        try:
            t0 = time.perf_counter()
            raw = _call_sig(solver.solve, {"t_grid": t, "t": t, "u0": u_arg, "f_fn": f_arg, "rhs_fn": f_arg, "f": f_arg}, (t, u_arg, f_arg))
            return _final_vec(raw, u0.size), time.perf_counter() - t0, chosen
        except Exception as exc:
            err = exc
    raise RuntimeError(f"FastCaputoPDESolver.solve failed: {err}")


def _errs(u: np.ndarray, u_ex: np.ndarray, h: float) -> Dict[str, float]:
    d = u - u_ex
    return {"l2_err": float(math.sqrt(h * h * float(np.sum(d * d)))), "max_err": float(np.max(np.abs(d)))}


def _graded_cross_order_audit(v6_mod: Any) -> Dict[str, Any]:
    from scipy.fft import dstn
    from scipy.linalg import eigh, solve_triangular

    n = 32
    A, M, couplings = v6_mod.build_fd_operator((n, n), (1.0, 1.0)) if (v6_mod and hasattr(v6_mod, "build_fd_operator")) else (*_fd_op_and_h(None, (n, n))[:1], sp.eye(n * n, format="csc"), (1.0, 1.0))
    A_csc = A.tocsc()
    I_sp = sp.eye(n * n, format="csc")
    h = 1.0 / (n + 1)
    xs = np.linspace(h, 1.0 - h, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    b1 = (np.sin(np.pi * X) * np.sin(np.pi * Y) + 0.4 * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)).ravel()
    b1 /= float(np.linalg.norm(b1))
    b2 = np.exp(-30.0 * ((X - 0.35) ** 2 + (Y - 0.65) ** 2)).ravel()
    b2 /= float(np.linalg.norm(b2))
    B = np.column_stack([b1, b2])

    dst2 = lambda x: dstn(x.reshape(n, n), 1, norm="ortho").ravel()
    l1_1d = (4.0 / (h * h)) * np.sin(np.arange(1, n + 1) * np.pi / (2.0 * (n + 1))) ** 2
    lam = (l1_1d[:, None] + l1_1d[None, :]).ravel()
    lam_min, lam_max = float(lam.min()), float(lam.max())
    Bh = np.column_stack([dst2(b1), dst2(b2)])

    def l1_mat(t: np.ndarray, tau: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        N_ = len(t) - 1
        g2 = float(gamma(2.0 - alpha))
        D = np.zeros((N_, N_), dtype=np.float64)
        for k in range(1, N_ + 1):
            a = np.empty(k, dtype=np.float64)
            a[-1] = (tau[k] ** (-alpha)) / g2
            if k > 1:
                a[:-1] = ((t[k] - t[: k - 1]) ** (1.0 - alpha) - (t[k] - t[1:k]) ** (1.0 - alpha)) / (g2 * tau[1:k])
            D[k - 1, k - 1] = a[-1]
            if k > 1:
                D[k - 1, : k - 1] = a[:-1] - a[1:]
        return D

    def ortho_cols(cols: Sequence[np.ndarray], rel_tol: float = 1e-13) -> np.ndarray:
        Q: List[np.ndarray] = []
        for c in cols:
            cn = float(np.linalg.norm(c))
            if cn == 0.0:
                continue
            v = c / cn
            for q in Q:
                v -= float(np.dot(q, v)) * q
            for q in Q:
                v -= float(np.dot(q, v)) * q
            vn = float(np.linalg.norm(v))
            if vn > rel_tol:
                Q.append(v / vn)
        return np.column_stack(Q)

    N, T, alpha = 64, 1.0, 0.5
    s_orders = [("1", 1.0), ("2/3", 2.0 / 3.0), ("1/8", 1.0 / 8.0)]
    ckpts = [1, 8, 16, 32, 48, 64]
    out: Dict[str, Any] = {"grid": "32x32", "dof": n * n, "N": N, "T": T, "alpha_time": alpha, "u0": "zero", "spatial_orders": [k for k, _ in s_orders], "meshes": {}}

    for g in (3.0, 10.0):
        t, tau = v6_mod.build_graded_mesh(T, N, g) if (v6_mod and hasattr(v6_mod, "build_graded_mesh")) else (T * (np.arange(N + 1) / float(N)) ** g, np.r_[0.0, np.diff(T * (np.arange(N + 1) / float(N)) ** g)])
        tau_pos = tau[1:]
        D = l1_mat(t, tau, alpha)
        tk = t[1:]
        C = np.column_stack([1.0 + np.sin(2.0 * np.pi * tk), np.exp(-25.0 * (tk - 0.3) ** 2) + 0.5 * (tk ** 0.5)])
        t0_dst_setup = time.perf_counter()
        l1_1d_t = (4.0 / (h * h)) * np.sin(np.arange(1, n + 1) * np.pi / (2.0 * (n + 1))) ** 2
        lam_t = (l1_1d_t[:, None] + l1_1d_t[None, :]).ravel()
        Bh_t = np.column_stack([dst2(b1), dst2(b2)])
        Rh_full = C @ Bh_t.T
        dst_setup_ms = (time.perf_counter() - t0_dst_setup) * 1e3

        Y_exact: Dict[str, np.ndarray] = {}
        Y_exact_phys: Dict[str, np.ndarray] = {}
        dst_orders: Dict[str, Any] = {}
        for sk, s in s_orders:
            t0_ds = time.perf_counter()
            ls_vec = lam_t ** s
            Yh = np.zeros_like(Rh_full)
            for k in range(N):
                rhs = Rh_full[k] if k == 0 else Rh_full[k] - D[k, :k] @ Yh[:k]
                Yh[k] = rhs / (D[k, k] + ls_vec)
            ds_ms = (time.perf_counter() - t0_ds) * 1e3

            t0_di = time.perf_counter()
            Y_phys = dstn(Yh.reshape(N, n, n), 1, axes=(1, 2), norm="ortho").reshape(N, n * n)
            di_ms = (time.perf_counter() - t0_di) * 1e3

            Y_exact[sk] = Yh
            Y_exact_phys[sk] = Y_phys
            dst_orders[sk] = {
                "spectral_solve_ms": round(ds_ms, 3),
                "idst_recon_ms": round(di_ms, 3),
                "total_ms": round(ds_ms + di_ms, 3),
            }
        dst_all3_ms = dst_setup_ms + sum(v["total_ms"] for v in dst_orders.values())

        t0 = time.perf_counter()
        Y_dir = np.zeros((N, n * n))
        R_phys = C @ B.T
        for k in range(N):
            rhs = R_phys[k] if k == 0 else R_phys[k] - D[k, :k] @ Y_dir[:k]
            Y_dir[k] = spla.spsolve(D[k, k] * I_sp + A_csc, rhs)
        dir_ms = (time.perf_counter() - t0) * 1e3
        dir_diff = float(np.max(np.linalg.norm(Y_dir - Y_exact_phys["1"], axis=1) / np.linalg.norm(Y_exact_phys["1"], axis=1)))

        v6_res: Dict[str, Any] = {"supported_orders": ["1"], "unsupported_orders": ["2/3", "1/8"], "returns_all_steps": False}
        if v6_mod and hasattr(v6_mod, "FastCaputoPDESolver"):
            try:
                t0 = time.perf_counter()
                solver6 = v6_mod.FastCaputoPDESolver(A, M, grid_shape=(n, n), axis_couplings=couplings, soe_tol=1e-8, cg_tol=1e-11)
                rhs_fn = lambda tv: (1.0 + math.sin(2.0 * math.pi * tv)) * b1 + (math.exp(-25.0 * (tv - 0.3) ** 2) + 0.5 * (tv ** 0.5)) * b2
                u6_T, st6 = solver6.solve(alpha=alpha, T=T, N=N, r=g, u0=np.zeros(n * n), rhs_fn=rhs_fn, scheme="L1")
                v6_ms = (time.perf_counter() - t0) * 1e3
                v6_err_T = float(np.linalg.norm(u6_T - Y_exact_phys["1"][-1]) / np.linalg.norm(Y_exact_phys["1"][-1]))
                v6_res["s_1_soe1e-8"] = {"status": "ok", "wall_ms": round(v6_ms, 3), "final_rel_err": v6_err_T, "soe_terms": int(st6["soe_info"]["n_exp"])}
            except Exception as exc:
                v6_res["s_1_soe1e-8"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        tables: Dict[str, Any] = {}
        for n_shifts in (4, 7):
            t0 = time.perf_counter()
            shifts = np.geomspace(lam_min, lam_max, n_shifts)
            cols = [b1, b2]
            for sig in shifts:
                lu = spla.splu((A_csc + float(sig) * I_sp).tocsc())
                for b in (b1, b2):
                    v = b.copy()
                    for _ in range(2):
                        v = lu.solve(v)
                        vn = float(np.linalg.norm(v))
                        v = v / vn if vn > 0 else v
                        cols.append(v)
            V = ortho_cols(cols)
            Av = V.T @ (A_csc @ V)
            Av = 0.5 * (Av + Av.T)
            ew_v, ev_v = eigh(Av)
            ew_v = np.maximum(ew_v, 1e-14)
            Q = V @ ev_v
            QtB = Q.T @ B
            setup_ms = (time.perf_counter() - t0) * 1e3

            order_rows: Dict[str, Any] = {}
            for sk, s in s_orders:
                t1 = time.perf_counter()
                ls_v = ew_v ** s
                R_proj = C @ QtB.T
                Yq = np.zeros_like(R_proj)
                for k in range(N):
                    rhs = R_proj[k] if k == 0 else R_proj[k] - D[k, :k] @ Yq[:k]
                    Yq[k] = rhs / (D[k, k] + ls_v)
                q_ms = (time.perf_counter() - t1) * 1e3

                t2 = time.perf_counter()
                Y_full = Yq @ Q.T
                recon_ms = (time.perf_counter() - t2) * 1e3

                t3 = time.perf_counter()
                if sk == "1":
                    Res_phys = (D @ Y_full) + (A_csc @ Y_full.T).T - R_phys
                    res_n = np.linalg.norm(Res_phys, axis=1)
                    res_method = "physical_sparse_A"
                else:
                    Yh_from_full = dstn(Y_full.reshape(N, n, n), 1, axes=(1, 2), norm="ortho").reshape(N, n * n)
                    Res_h = (D @ Yh_from_full) + Yh_from_full * (lam_t ** s)[None, :] - Rh_full
                    res_n = np.linalg.norm(Res_h, axis=1)
                    res_method = "spectral_dst_As"
                b_step = solve_triangular(D + (lam_min ** s) * np.eye(N), res_n, lower=True)
                yhat_n = np.linalg.norm(Y_full, axis=1)
                denom_step_rf = yhat_n - b_step
                b_step_rf = np.where(denom_step_rf > 0.0, b_step / np.maximum(denom_step_rf, 1e-30), np.inf)
                b_pref_abs = np.sqrt(np.cumsum(tau_pos * b_step ** 2))
                yhat_pref_n = np.sqrt(np.cumsum(tau_pos * yhat_n ** 2))
                denom_pref_rf = yhat_pref_n - b_pref_abs
                b_pref_rf = np.where(denom_pref_rf > 0.0, b_pref_abs / np.maximum(denom_pref_rf, 1e-30), np.inf)
                bound_ms = (time.perf_counter() - t3) * 1e3

                E_vec = Y_full - Y_exact_phys[sk]
                step_en = np.linalg.norm(E_vec, axis=1)
                step_yn = np.linalg.norm(Y_exact_phys[sk], axis=1)
                step_rel = step_en / np.maximum(step_yn, 1e-30)
                pref_rel = np.sqrt(np.cumsum(tau_pos * step_en ** 2) / np.maximum(np.cumsum(tau_pos * step_yn ** 2), 1e-30))

                b_step_rel = b_step / np.maximum(step_yn, 1e-30)
                b_pref_rel = b_pref_abs / np.maximum(np.sqrt(np.cumsum(tau_pos * step_yn ** 2)), 1e-30)

                step_ok = step_rel <= b_step_rel + 1e-12
                pref_ok = pref_rel <= b_pref_rel + 1e-12
                rf_step_ok = step_rel <= b_step_rf + 1e-12
                rf_pref_ok = pref_rel <= b_pref_rf + 1e-12
                order_rows[sk] = {
                    "query_ms": round(q_ms, 3),
                    "reconstruct_ms": round(recon_ms, 3),
                    "bound_verify_ms": round(bound_ms, 3),
                    "order_total_with_recon_and_bound_ms": round(q_ms + recon_ms + bound_ms, 3),
                    "bound_residual_method": res_method,
                    "max_prefix_err": float(np.max(pref_rel)),
                    "argmax_prefix_k": int(np.argmax(pref_rel)) + 1,
                    "n_prefix_le_1e6": int(np.sum(pref_rel <= 1e-6)),
                    "max_step_err": float(np.max(step_rel)),
                    "argmax_step_k": int(np.argmax(step_rel)) + 1,
                    "n_step_le_1e6": int(np.sum(step_rel <= 1e-6)),
                    "max_bound_prefix": float(np.max(b_pref_rel)),
                    "max_bound_step": float(np.max(b_step_rel)),
                    "n_prefix_bound_holds": int(np.sum(pref_ok)),
                    "n_step_bound_holds": int(np.sum(step_ok)),
                    "max_ratio_prefix": float(np.max(pref_rel / np.maximum(b_pref_rel, 1e-30))),
                    "max_ratio_step": float(np.max(step_rel / np.maximum(b_step_rel, 1e-30))),
                    "max_rf_bound_prefix": float(np.max(b_pref_rf)),
                    "max_rf_bound_step": float(np.max(b_step_rf)),
                    "n_rf_prefix_bound_holds": int(np.sum(rf_pref_ok)),
                    "n_rf_step_bound_holds": int(np.sum(rf_step_ok)),
                    "n_rf_prefix_certified_le_1e6": int(np.sum(b_pref_rf <= 1e-6)),
                    "n_rf_step_certified_le_1e6": int(np.sum(b_step_rf <= 1e-6)),
                    "max_rf_ratio_prefix": float(np.max(pref_rel / np.maximum(b_pref_rf, 1e-30))),
                    "max_rf_ratio_step": float(np.max(step_rel / np.maximum(b_step_rf, 1e-30))),
                    "checkpoints": [
                        {
                            "k": k,
                            "t_k": float(tk[k - 1]),
                            "prefix_err": float(pref_rel[k - 1]),
                            "prefix_bound": float(b_pref_rel[k - 1]),
                            "rf_prefix_bound": float(b_pref_rf[k - 1]),
                            "step_err": float(step_rel[k - 1]),
                            "step_bound": float(b_step_rel[k - 1]),
                            "rf_step_bound": float(b_step_rf[k - 1]),
                        }
                        for k in ckpts
                    ],
                }
            all3_q = setup_ms + sum(v["query_ms"] for v in order_rows.values())
            all3_qr = setup_ms + sum(v["query_ms"] + v["reconstruct_ms"] for v in order_rows.values())
            all3_qrb = setup_ms + sum(v["order_total_with_recon_and_bound_ms"] for v in order_rows.values())
            tables[f"n_shifts_{n_shifts}"] = {
                "n_shifts": n_shifts,
                "basis_cols": int(V.shape[1]),
                "setup_ms": round(setup_ms, 3),
                "all_3_orders_query_only_ms": round(all3_q, 3),
                "all_3_orders_with_recon_ms": round(all3_qr, 3),
                "all_3_orders_with_recon_and_bound_ms": round(all3_qrb, 3),
                "ratio_vs_dst_with_recon_and_bound": round(all3_qrb / max(dst_all3_ms, 1e-12), 3),
                "orders": order_rows,
            }

        out["meshes"][f"g_{int(g)}"] = {
            "grading_g": g,
            "T_over_tau1": float(T / tau_pos[0]),
            "dst_exact_l1": {
                "setup_ms": round(dst_setup_ms, 3),
                "orders": dst_orders,
                "all_3_orders_total_ms": round(dst_all3_ms, 3),
            },
            "direct_l1_spsolve_s1": {"wall_ms": round(dir_ms, 3), "max_step_diff_vs_dst": dir_diff},
            "v6_1_frozen": v6_res,
            "shared_table_l1": tables,
        }
    return out


def _varcoeff_cross_order_audit(v6_mod: Any) -> Dict[str, Any]:
    from scipy.linalg import eigh, solve_triangular
    from scipy.special import ellipj, ellipk

    n = 32
    h = 1.0 / (n + 1)
    kappa = lambda x, y: 1.0 + 4.5 * (1.0 + np.cos(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y))
    rows_i: List[int] = []
    cols_i: List[int] = []
    vals_f: List[float] = []
    idx = lambda i, j: i * n + j
    for i in range(n):
        x = (i + 1) * h
        for j in range(n):
            y = (j + 1) * h
            c = idx(i, j)
            kw = float(kappa(x - 0.5 * h, y))
            ke = float(kappa(x + 0.5 * h, y))
            ks = float(kappa(x, y - 0.5 * h))
            kn = float(kappa(x, y + 0.5 * h))
            rows_i.append(c); cols_i.append(c); vals_f.append((kw + ke + ks + kn) / (h * h))
            if i > 0: rows_i.append(c); cols_i.append(idx(i - 1, j)); vals_f.append(-kw / (h * h))
            if i < n - 1: rows_i.append(c); cols_i.append(idx(i + 1, j)); vals_f.append(-ke / (h * h))
            if j > 0: rows_i.append(c); cols_i.append(idx(i, j - 1)); vals_f.append(-ks / (h * h))
            if j < n - 1: rows_i.append(c); cols_i.append(idx(i, j + 1)); vals_f.append(-kn / (h * h))
    A_csc = sp.csc_matrix((vals_f, (rows_i, cols_i)), shape=(n * n, n * n))
    A_csc = (0.5 * (A_csc + A_csc.T)).tocsc()
    I_sp = sp.eye(n * n, format="csc")

    xs = np.linspace(h, 1.0 - h, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    b1 = (np.sin(np.pi * X) * np.sin(np.pi * Y) + 0.4 * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)).ravel()
    b1 /= float(np.linalg.norm(b1))
    b2 = np.exp(-30.0 * ((X - 0.35) ** 2 + (Y - 0.65) ** 2)).ravel()
    b2 /= float(np.linalg.norm(b2))
    B = np.column_stack([b1, b2])

    # Rigorous analytical spectral bounds (zero DST, zero eigensolver)
    l1_1d = (4.0 / (h * h)) * np.sin(np.arange(1, n + 1) * np.pi / (2.0 * (n + 1))) ** 2
    lam_lo = 1.0 * 2.0 * float(l1_1d.min())
    lam_hi = 10.0 * 2.0 * float(l1_1d.max())

    # Offline exact discrete reference via dense eigh (never used by solvers or bounds)
    ew_ex, ev_ex = eigh(A_csc.toarray())
    Bt_ex = ev_ex.T @ B

    # HHT-M2 (Hale-Higham-Trefethen 2008) contour quadrature parameters on [lam_lo, lam_hi]
    N_hht = 18
    L_hht = (lam_hi / lam_lo) ** 0.25
    k_hht = (L_hht - 1.0) / (L_hht + 1.0)
    k2_hht = k_hht * k_hht
    K_hht = float(ellipk(k2_hht))
    s_i = 1j / math.sqrt(k_hht)
    c_i = math.sqrt(1.0 + k_hht) / math.sqrt(k_hht)
    d_i = math.sqrt(1.0 + k_hht)
    x_hht = -K_hht + (np.arange(N_hht) + 0.5) * (2.0 * K_hht / N_hht)
    sn_x, cn_x, dn_x, _ = ellipj(x_hht, k2_hht)
    denom_hht = 1.0 - k2_hht * (sn_x ** 2) * (s_i ** 2)
    sn_t = (sn_x * c_i * d_i + s_i * cn_x * dn_x) / denom_hht
    cn_t = (cn_x * c_i - sn_x * dn_x * s_i * d_i) / denom_hht
    dn_t = (dn_x * d_i - k2_hht * sn_x * cn_x * s_i * c_i) / denom_hht
    scale_hht = (lam_lo * lam_hi) ** 0.25
    w_hht = scale_hht * (1.0 / k_hht + sn_t) / (1.0 / k_hht - sn_t)
    dw_dt = scale_hht * (2.0 / k_hht) * (cn_t * dn_t) / ((1.0 / k_hht - sn_t) ** 2)
    z_hht = w_hht * w_hht
    dz_dt = 2.0 * w_hht * dw_dt
    dt_hht = 2.0 * K_hht / N_hht
    # Rigorous continuous-interval Taylor-3 upper bound covering EVERY lambda in [lam_lo, lam_hi]
    M_sub = 8000
    t_ib0 = time.perf_counter()
    sub_edges = np.geomspace(lam_lo, lam_hi, M_sub + 1)
    sub_a, sub_b = sub_edges[:-1], sub_edges[1:]
    sub_c = 0.5 * (sub_a + sub_b)
    sub_h = 0.5 * (sub_b - sub_a)
    diff_c = z_hht[:, None] - sub_c[None, :]
    zx_p = np.real(z_hht)[:, None]
    zy_p = np.imag(z_hht)[:, None]
    xi_star = np.clip(zx_p, sub_a[None, :], sub_b[None, :])
    d_min_sub = np.sqrt((xi_star - zx_p) ** 2 + zy_p ** 2)
    eps_mach = float(np.finfo(np.float64).eps)
    hht_weights: Dict[str, np.ndarray] = {}
    hht_delta_q: Dict[str, float] = {}
    hht_delta_q_components: Dict[str, Dict[str, float]] = {}
    for sk, s in (("2/3", 2.0 / 3.0), ("1/8", 1.0 / 8.0)):
        wt_s = (w_hht ** (2.0 * s - 2.0)) * dz_dt * dt_hht
        wz_s = (wt_s * z_hht)[:, None]
        r0 = -np.imag(np.sum(wt_s[:, None] * (sub_c[None, :] / diff_c), axis=0)) / np.pi
        r1 = -np.imag(np.sum(wz_s / (diff_c ** 2), axis=0)) / np.pi
        r2 = -np.imag(np.sum((2.0 * wz_s) / (diff_c ** 3), axis=0)) / np.pi
        e0 = np.abs(sub_c ** s - r0)
        e1 = np.abs(s * (sub_c ** (s - 1.0)) - r1)
        e2 = np.abs(s * (s - 1.0) * (sub_c ** (s - 2.0)) - r2)
        m3_pow = s * (1.0 - s) * (2.0 - s) * (sub_a ** (s - 3.0))
        m3_rat = (6.0 / np.pi) * np.sum((np.abs(wt_s) * np.abs(z_hht))[:, None] / (d_min_sub ** 4), axis=0)
        M3 = m3_pow + m3_rat
        fp_guard = 100.0 * eps_mach * np.maximum(sub_b ** s, 1.0)
        ub_sub = e0 + sub_h * e1 + 0.5 * (sub_h ** 2) * e2 + (sub_h ** 3 / 6.0) * M3 + fp_guard
        hht_weights[sk] = wt_s
        hht_delta_q[sk] = float(np.max(ub_sub))
        hht_delta_q_components[sk] = {
            "max_midpoint_err": float(np.max(e0)),
            "max_t1_term": float(np.max(sub_h * e1)),
            "max_t2_term": float(np.max(0.5 * (sub_h ** 2) * e2)),
            "max_t3_lagrange_rem": float(np.max((sub_h ** 3 / 6.0) * M3)),
            "max_fp_guard": float(np.max(fp_guard)),
            "rigorous_interval_ub": float(np.max(ub_sub)),
        }
    hht_interval_bound_ms = (time.perf_counter() - t_ib0) * 1e3

    def l1_mat(t: np.ndarray, tau: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        N_ = len(t) - 1
        g2 = float(gamma(2.0 - alpha))
        D = np.zeros((N_, N_), dtype=np.float64)
        for k in range(1, N_ + 1):
            a = np.empty(k, dtype=np.float64)
            a[-1] = (tau[k] ** (-alpha)) / g2
            if k > 1:
                a[:-1] = ((t[k] - t[: k - 1]) ** (1.0 - alpha) - (t[k] - t[1:k]) ** (1.0 - alpha)) / (g2 * tau[1:k])
            D[k - 1, k - 1] = a[-1]
            if k > 1:
                D[k - 1, : k - 1] = a[:-1] - a[1:]
        return D

    def ortho_cols(cols: Sequence[np.ndarray], rel_tol: float = 1e-13) -> np.ndarray:
        Q_list: List[np.ndarray] = []
        for c in cols:
            cn = float(np.linalg.norm(c))
            if cn == 0.0:
                continue
            v = c / cn
            for q in Q_list:
                v -= float(np.dot(q, v)) * q
            for q in Q_list:
                v -= float(np.dot(q, v)) * q
            vn = float(np.linalg.norm(v))
            if vn > rel_tol:
                Q_list.append(v / vn)
        return np.column_stack(Q_list)

    N, T, alpha = 64, 1.0, 0.5
    cert_tol = 1e-6
    s_orders = [("1", 1.0), ("2/3", 2.0 / 3.0), ("1/8", 1.0 / 8.0)]
    out: Dict[str, Any] = {
        "grid": "32x32",
        "dof": n * n,
        "kappa_contrast": 10.0,
        "kappa_expr": "1 + 4.5*(1 + cos(2*pi*x)*sin(2*pi*y))",
        "analytical_spectral_bounds": [round(lam_lo, 4), round(lam_hi, 2)],
        "exact_spectral_bounds": [round(float(ew_ex[0]), 4), round(float(ew_ex[-1]), 2)],
        "N": N,
        "T": T,
        "alpha_time": alpha,
        "u0": "zero",
        "cert_tol": cert_tol,
        "residual_methods": {"1": "physical_sparse_A", "2/3": f"hht_m2_contour_N{N_hht}", "1/8": f"hht_m2_contour_N{N_hht}"},
        "hht_interval_bound_method": f"taylor3_continuous_interval_M{M_sub}_exact_pole_dist",
        "hht_interval_bound_ms": round(hht_interval_bound_ms, 3),
        "hht_quadrature_margin_delta_q": hht_delta_q,
        "hht_quadrature_margin_components": hht_delta_q_components,
        "meshes": {},
    }

    for g in (3.0, 10.0):
        t, tau = v6_mod.build_graded_mesh(T, N, g) if (v6_mod and hasattr(v6_mod, "build_graded_mesh")) else (T * (np.arange(N + 1) / float(N)) ** g, np.r_[0.0, np.diff(T * (np.arange(N + 1) / float(N)) ** g)])
        tau_pos = tau[1:]
        D = l1_mat(t, tau, alpha)
        tk = t[1:]
        C = np.column_stack([1.0 + np.sin(2.0 * np.pi * tk), np.exp(-25.0 * (tk - 0.3) ** 2) + 0.5 * (tk ** 0.5)])
        R_phys = C @ B.T

        # Offline exact discrete L1 solution for all s
        Y_exact_phys: Dict[str, np.ndarray] = {}
        Rh_ex = C @ Bt_ex.T
        for sk, s in s_orders:
            ls_ex = ew_ex ** s
            Yh = np.zeros_like(Rh_ex)
            for k in range(N):
                rhs = Rh_ex[k] if k == 0 else Rh_ex[k] - D[k, :k] @ Yh[:k]
                Yh[k] = rhs / (D[k, k] + ls_ex)
            Y_exact_phys[sk] = Yh @ ev_ex.T

        # Baseline 1: direct sparse L1 (s=1 only)
        t0 = time.perf_counter()
        Y_dir = np.zeros((N, n * n))
        for k in range(N):
            rhs = R_phys[k] if k == 0 else R_phys[k] - D[k, :k] @ Y_dir[:k]
            Y_dir[k] = spla.spsolve(D[k, k] * I_sp + A_csc, rhs)
        dir_ms = (time.perf_counter() - t0) * 1e3
        dir_diff = float(np.max(np.linalg.norm(Y_dir - Y_exact_phys["1"], axis=1) / np.linalg.norm(Y_exact_phys["1"], axis=1)))

        # Baseline 2: frozen v6.1 on variable-coefficient A (s=1 final state only -> FAIL_UNCERTIFIED)
        v6_res: Dict[str, Any] = {"status": "FAIL_UNCERTIFIED", "reason": "s=2/3 and s=1/8 unsupported; no trajectory or error certificate", "supported_orders": ["1"]}
        if v6_mod and hasattr(v6_mod, "FastCaputoPDESolver"):
            try:
                t0 = time.perf_counter()
                solver6 = v6_mod.FastCaputoPDESolver(A_csc, I_sp, grid_shape=(n, n), axis_couplings=(1.0, 1.0), soe_tol=1e-8, cg_tol=1e-11)
                rhs_fn = lambda tv: (1.0 + math.sin(2.0 * math.pi * tv)) * b1 + (math.exp(-25.0 * (tv - 0.3) ** 2) + 0.5 * (tv ** 0.5)) * b2
                u6_T, st6 = solver6.solve(alpha=alpha, T=T, N=N, r=g, u0=np.zeros(n * n), rhs_fn=rhs_fn, scheme="L1")
                v6_ms = (time.perf_counter() - t0) * 1e3
                v6_err_T = float(np.linalg.norm(u6_T - Y_exact_phys["1"][-1]) / np.linalg.norm(Y_exact_phys["1"][-1]))
                v6_res["s_1_soe1e-8"] = {"status": "ok", "wall_ms": round(v6_ms, 3), "final_rel_err": v6_err_T, "soe_terms": int(st6["soe_info"]["n_exp"])}
            except Exception as exc:
                v6_res["s_1_soe1e-8"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        # Helper to evaluate any orthonormal basis Q (with Ritz values ew_v) using DST-free certification
        def eval_basis_method(name: str, Q: np.ndarray, ew_v: np.ndarray, setup_ms: float) -> Dict[str, Any]:
            QtB = Q.T @ B
            # Shared HHT-M2 complex LU + basis resolvent solves for fractional residual verification (no DST!)
            t_h0 = time.perf_counter()
            hht_lus = [spla.splu((zj * I_sp - A_csc).tocsc()) for zj in z_hht]
            hht_lu_ms = (time.perf_counter() - t_h0) * 1e3
            t_h1 = time.perf_counter()
            AQ = A_csc @ Q
            hht_sols = [lu.solve(AQ) for lu in hht_lus]
            hht_solve_ms = (time.perf_counter() - t_h1) * 1e3

            order_rows: Dict[str, Any] = {}
            for sk, s in s_orders:
                t1 = time.perf_counter()
                ls_v = ew_v ** s
                R_proj = C @ QtB.T
                Yq = np.zeros_like(R_proj)
                for k in range(N):
                    rhs = R_proj[k] if k == 0 else R_proj[k] - D[k, :k] @ Yq[:k]
                    Yq[k] = rhs / (D[k, k] + ls_v)
                q_ms = (time.perf_counter() - t1) * 1e3

                t2 = time.perf_counter()
                Y_full = Yq @ Q.T
                recon_ms = (time.perf_counter() - t2) * 1e3

                t3 = time.perf_counter()
                yhat_n = np.linalg.norm(Y_full, axis=1)
                if sk == "1":
                    Res_phys = (D @ Y_full) + (A_csc @ Y_full.T).T - R_phys
                    res_bound = np.linalg.norm(Res_phys, axis=1)
                else:
                    wt_s = hht_weights[sk]
                    AsQ = np.zeros_like(Q)
                    for j_h in range(N_hht):
                        AsQ -= np.imag(wt_s[j_h] * hht_sols[j_h]) / np.pi
                    Res_approx = (D @ Y_full) + (Yq @ AsQ.T) - R_phys
                    res_bound = np.linalg.norm(Res_approx, axis=1) + hht_delta_q[sk] * yhat_n
                b_step = solve_triangular(D + (lam_lo ** s) * np.eye(N), res_bound, lower=True)
                denom_step_rf = yhat_n - b_step
                b_step_rf = np.where(denom_step_rf > 0.0, b_step / np.maximum(denom_step_rf, 1e-30), np.inf)
                b_pref_abs = np.sqrt(np.cumsum(tau_pos * b_step ** 2))
                yhat_pref_n = np.sqrt(np.cumsum(tau_pos * yhat_n ** 2))
                denom_pref_rf = yhat_pref_n - b_pref_abs
                b_pref_rf = np.where(denom_pref_rf > 0.0, b_pref_abs / np.maximum(denom_pref_rf, 1e-30), np.inf)
                bnd_ms = (time.perf_counter() - t3) * 1e3

                # Offline true error check against dense-eigh exact solution
                E_vec = Y_full - Y_exact_phys[sk]
                step_en = np.linalg.norm(E_vec, axis=1)
                step_yn = np.linalg.norm(Y_exact_phys[sk], axis=1)
                step_rel = step_en / np.maximum(step_yn, 1e-30)
                pref_rel = np.sqrt(np.cumsum(tau_pos * step_en ** 2) / np.maximum(np.cumsum(tau_pos * step_yn ** 2), 1e-30))

                rf_step_ok = step_rel <= b_step_rf + 1e-12
                rf_pref_ok = pref_rel <= b_pref_rf + 1e-12
                pref_cert = bool(float(np.max(b_pref_rf)) <= cert_tol)
                step_cert = bool(float(np.max(b_step_rf)) <= cert_tol)
                order_rows[sk] = {
                    "query_ms": round(q_ms, 3),
                    "reconstruct_ms": round(recon_ms, 3),
                    "bound_eval_ms": round(bnd_ms, 3),
                    "max_prefix_err": float(np.max(pref_rel)),
                    "max_step_err": float(np.max(step_rel)),
                    "max_rf_bound_prefix": float(np.max(b_pref_rf)),
                    "max_rf_bound_step": float(np.max(b_step_rf)),
                    "n_rf_prefix_bound_holds": int(np.sum(rf_pref_ok)),
                    "n_rf_step_bound_holds": int(np.sum(rf_step_ok)),
                    "n_rf_prefix_certified_le_1e6": int(np.sum(b_pref_rf <= cert_tol)),
                    "n_rf_step_certified_le_1e6": int(np.sum(b_step_rf <= cert_tol)),
                    "prefix_status": "PASS_CERTIFIED_1E6" if pref_cert else "FAIL_UNCERTIFIED",
                    "step_status": "PASS_CERTIFIED_1E6" if step_cert else "FAIL_UNCERTIFIED",
                }

            all_pref_cert = all(v["prefix_status"] == "PASS_CERTIFIED_1E6" for v in order_rows.values())
            all_step_cert = all(v["step_status"] == "PASS_CERTIFIED_1E6" for v in order_rows.values())
            solve_recon_ms = setup_ms + sum(v["query_ms"] + v["reconstruct_ms"] for v in order_rows.values())
            verify_total_ms = hht_interval_bound_ms + hht_lu_ms + hht_solve_ms + sum(v["bound_eval_ms"] for v in order_rows.values())
            total_all3_ms = solve_recon_ms + verify_total_ms
            s1_total_ms = setup_ms + order_rows["1"]["query_ms"] + order_rows["1"]["reconstruct_ms"] + order_rows["1"]["bound_eval_ms"]
            return {
                "method": name,
                "basis_cols": int(Q.shape[1]),
                "setup_ms": round(setup_ms, 3),
                "hht_interval_bound_ms": round(hht_interval_bound_ms, 3),
                "hht_verify_lu_ms": round(hht_lu_ms, 3),
                "hht_verify_solve_ms": round(hht_solve_ms, 3),
                "all_3_orders_solve_and_recon_ms": round(solve_recon_ms, 3),
                "all_3_orders_verify_ms": round(verify_total_ms, 3),
                "all_3_orders_total_certified_ms": round(total_all3_ms, 3),
                "s1_only_total_certified_ms": round(s1_total_ms, 3),
                "s1_status": order_rows["1"]["prefix_status"],
                "all_3_prefix_status": "PASS_CERTIFIED_1E6" if all_pref_cert else "FAIL_UNCERTIFIED",
                "all_3_step_status": "PASS_CERTIFIED_1E6" if all_step_cert else "FAIL_UNCERTIFIED",
                "orders": order_rows,
            }

        candidates: Dict[str, Any] = {}
        for n_shifts in (4, 7, 9):
            t0 = time.perf_counter()
            shifts = np.geomspace(lam_lo, lam_hi, n_shifts)
            cols = [b1, b2]
            for sig in shifts:
                lu = spla.splu((A_csc + float(sig) * I_sp).tocsc())
                for b in (b1, b2):
                    v = b.copy()
                    for _ in range(2):
                        v = lu.solve(v)
                        vn = float(np.linalg.norm(v))
                        v = v / vn if vn > 0 else v
                        cols.append(v)
            V = ortho_cols(cols)
            Av = V.T @ (A_csc @ V)
            Av = 0.5 * (Av + Av.T)
            ew_v, ev_v = eigh(Av)
            ew_v = np.maximum(ew_v, 1e-14)
            Q = V @ ev_v
            setup_ms = (time.perf_counter() - t0) * 1e3
            candidates[f"shared_table_shifts_{n_shifts}"] = eval_basis_method(f"shared_table_shifts_{n_shifts}", Q, ew_v, setup_ms)

        # Baseline 3: Block Polynomial Krylov (Lanczos, zero LU in solver!) with k_steps=30
        for k_steps in (20, 35):
            t0 = time.perf_counter()
            V_list: List[np.ndarray] = []
            cur = [b1.copy(), b2.copy()]
            for _ in range(k_steps + 1):
                nxt: List[np.ndarray] = []
                for v in cur:
                    for q in V_list:
                        v = v - float(np.dot(q, v)) * q
                    for q in V_list:
                        v = v - float(np.dot(q, v)) * q
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-13:
                        q_new = v / vn
                        V_list.append(q_new)
                        nxt.append(A_csc @ q_new)
                cur = nxt
                if not cur:
                    break
            V = np.column_stack(V_list)
            Av = V.T @ (A_csc @ V)
            Av = 0.5 * (Av + Av.T)
            ew_v, ev_v = eigh(Av)
            ew_v = np.maximum(ew_v, 1e-14)
            Q = V @ ev_v
            setup_ms = (time.perf_counter() - t0) * 1e3
            candidates[f"poly_krylov_k{k_steps}"] = eval_basis_method(f"poly_krylov_k{k_steps}", Q, ew_v, setup_ms)

        # Same-accuracy (certified <= 1e-6) ranking for all-3-orders and s=1-only
        certified_all3 = sorted(
            [(k, v["all_3_orders_total_certified_ms"]) for k, v in candidates.items() if v["all_3_prefix_status"] == "PASS_CERTIFIED_1E6"],
            key=lambda kv: kv[1],
        )
        failed_all3 = [k for k, v in candidates.items() if v["all_3_prefix_status"] != "PASS_CERTIFIED_1E6"] + ["direct_l1_spsolve_s1", "v6_1_frozen"]
        certified_s1 = sorted(
            [("direct_l1_spsolve_s1", round(dir_ms, 3))]
            + [(k, v["s1_only_total_certified_ms"]) for k, v in candidates.items() if v["s1_status"] == "PASS_CERTIFIED_1E6"],
            key=lambda kv: kv[1],
        )
        out["meshes"][f"g_{int(g)}"] = {
            "grading_g": g,
            "T_over_tau1": float(T / tau_pos[0]),
            "direct_l1_spsolve_s1": {"wall_ms": round(dir_ms, 3), "max_step_diff_vs_eigh": dir_diff, "s1_status": "PASS_CERTIFIED_1E6", "all_3_prefix_status": "FAIL_UNSUPPORTED"},
            "v6_1_frozen": v6_res,
            "candidates": candidates,
            "same_accuracy_1e6_all_3_ranking": [{"method": k, "total_certified_ms": ms} for k, ms in certified_all3],
            "failed_or_uncertified_all_3": failed_all3,
            "same_accuracy_1e6_s1_ranking": [{"method": k, "total_certified_ms": ms} for k, ms in certified_s1],
        }
    return out


def run_audit() -> Dict[str, Any]:
    t_all = time.perf_counter()
    checks: List[Dict[str, Any]] = []

    def add_chk(name: str, category: str, threshold: str, actual: Any, passed: bool, detail: str) -> None:
        checks.append({"name": name, "category": category, "threshold": threshold, "actual": _clean(actual), "passed": bool(passed), "detail": detail})

    v6_mod, v6_err = _load_mod("_audit_v6", V6_PATH)
    v5_mod, v5_err = _load_mod("_audit_v5", V5_PATH)

    v6_src = V6_PATH.read_text(encoding="utf-8", errors="ignore") if V6_PATH.is_file() else ""
    init_params = list(inspect.signature(v6_mod.FastCaputoPDESolver.__init__).parameters) if (v6_mod and hasattr(v6_mod, "FastCaputoPDESolver")) else []
    has_spatial_frac = any(k in p.lower() for p in init_params for k in ("spatial_alpha", "spatial_order", "frac_order", "riesz")) or bool(re.search(r"fractional[_\s]?laplacian|riesz", v6_src, re.I))
    accepts_custom_A = any(p in ("A", "operator", "stiffness") for p in init_params)
    soe_decoupled = bool(v6_mod and hasattr(v6_mod, "PositivitySOECompressor"))

    alpha, T, N, r = 0.5, 1.0, 128, 3.0
    t_grid = _call_sig(v6_mod.build_graded_mesh, {"T": T, "N": N, "r": r}, (T, N, r)) if (v6_mod and hasattr(v6_mod, "build_graded_mesh")) else T * (np.arange(N + 1) / N) ** r
    t_grid = np.asarray(t_grid, dtype=np.float64).ravel()
    c_cap = float(gamma(1.5) / gamma(1.0))
    spatial_frac_res: Dict[str, Any] = {}
    for s_ord in (0.5, 0.75, 1.0):
        lam_s = (2.0 * math.pi ** 2) ** s_ord
        u_num = _spectral_fractional_l1(t_grid, alpha, lam_s, 0.0, lambda tv, ls=lam_s: c_cap + ls * (tv ** 0.5))
        spatial_frac_res[f"s_{s_ord:.2f}"] = {"spatial_order": s_ord, "spectral_l1_err": abs(u_num - 1.0), "v6_1_supported": (s_ord == 1.0) or has_spatial_frac}

    shape = (32, 32)
    A_spd, h = _fd_op_and_h(v6_mod, shape)
    M = sp.eye(shape[0] * shape[1], format="csc")
    xs = np.linspace(h, 1.0 - h, shape[0]) if abs(h - 1.0 / (shape[0] + 1)) < 1e-6 else np.linspace(0.0, 1.0, shape[0])
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    phi = (np.sin(np.pi * X) * np.sin(np.pi * Y)).ravel()
    u0 = np.zeros_like(phi)
    u_ex = (T ** 0.5) * phi
    rhs_zero = lambda tv: (c_cap + 2.0 * (math.pi ** 2) * (float(tv) ** 0.5)) * phi

    pde_cmp: Dict[str, Any] = {}
    t0 = time.perf_counter()
    u_dir = _direct_l1_spsolve(A_spd, M, t_grid, alpha, u0, rhs_zero)
    pde_cmp["direct_l1_spsolve"] = {"status": "ok", "wall_s": time.perf_counter() - t0, **_errs(u_dir, u_ex, h)}

    for label, schemes in (("v6_1_l1", ("L1", "l1")), ("v6_1_l2_1sigma", ("L2-1sigma", "l2_1sigma", "L2_1sigma"))):
        if v6_mod and hasattr(v6_mod, "FastCaputoPDESolver"):
            try:
                u6, dt6, sc = _run_v6_pde(v6_mod, shape, alpha, schemes, t_grid, u0, rhs_zero, 1e-9)
                pde_cmp[label] = {"status": "ok", "scheme": sc, "wall_s": dt6, **_errs(u6, u_ex, h), "l2_diff_vs_direct_l1": _errs(u6, u_dir, h)["l2_err"]}
            except Exception as exc:
                pde_cmp[label] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        else:
            pde_cmp[label] = {"status": "unavailable", "error": v6_err}

    if v5_mod and hasattr(v5_mod, "solve_pde_v51_profiled"):
        try:
            t0 = time.perf_counter()
            raw5 = _call_sig(v5_mod.solve_pde_v51_profiled, {"A": A_spd, "M": M, "t": t_grid, "beta": alpha, "u0": u0, "rhs_fn": rhs_zero, "eps_soe": 1e-9}, (A_spd, M, t_grid, alpha, u0, rhs_zero, 1e-9))
            u5 = _final_vec(raw5, u0.size)
            pde_cmp["v5_1_l1"] = {"status": "ok", "wall_s": time.perf_counter() - t0, **_errs(u5, u_ex, h), "l2_diff_vs_direct_l1": _errs(u5, u_dir, h)["l2_err"]}
        except Exception as exc:
            pde_cmp["v5_1_l1"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    else:
        pde_cmp["v5_1_l1"] = {"status": "unavailable", "error": v5_err}

    s16 = (16, 16)
    A16, h16 = _fd_op_and_h(v6_mod, s16)
    xs16 = np.linspace(h16, 1.0 - h16, 16) if abs(h16 - 1.0 / 17.0) < 1e-6 else np.linspace(0.0, 1.0, 16)
    X16, Y16 = np.meshgrid(xs16, xs16, indexing="ij")
    phi16 = (np.sin(np.pi * X16) * np.sin(np.pi * Y16)).ravel()
    t64 = T * (np.arange(65) / 64.0) ** 3.0
    rhs_v5orig = lambda tv: (c_cap + 2.0 * (math.pi ** 2) * (1.0 + float(tv) ** 0.5)) * phi16
    v5_orig_cmp: Dict[str, Any] = {}
    u_dir16 = _direct_l1_spsolve(A16, sp.eye(256, format="csc"), t64, alpha, phi16, rhs_v5orig)
    v5_orig_cmp["direct_l1_spsolve"] = {"status": "ok", **_errs(u_dir16, 2.0 * phi16, h16)}
    if v6_mod and hasattr(v6_mod, "FastCaputoPDESolver"):
        try:
            u6_16, dt16, _ = _run_v6_pde(v6_mod, s16, alpha, ("L1", "l1"), t64, phi16, rhs_v5orig, 1e-9)
            v5_orig_cmp["v6_1_l1"] = {"status": "ok", "wall_s": dt16, **_errs(u6_16, 2.0 * phi16, h16)}
        except Exception as exc:
            v5_orig_cmp["v6_1_l1"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    soe_cmp: Dict[str, Any] = {}
    delta, eps_soe = 1e-5, 1e-9
    for a in (0.3, 0.5, 0.7):
        k = f"alpha_{a:.1f}"
        row: Dict[str, Any] = {}
        if v6_mod and hasattr(v6_mod, "PositivitySOECompressor"):
            try:
                cls = v6_mod.PositivitySOECompressor
                t0 = time.perf_counter()
                kw = {"alpha": a, "beta": a, "delta": delta, "T": T, "eps": eps_soe, "tol": eps_soe}
                inst = _call_sig(cls, kw, ())
                raw6 = inst if any(hasattr(inst, w) for w in ("weights", "w")) else next((_call_sig(getattr(inst, m), kw, (a, delta, T, eps_soe)) for m in ("compress", "build", "fit", "compute") if hasattr(inst, m)), None)
                row["v6_1"] = {**_extract_soe(raw6, a, delta, T), "wall_s": time.perf_counter() - t0}
            except Exception as exc:
                row["v6_1"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        if v5_mod and hasattr(v5_mod, "build_positive_soe_log_dls"):
            try:
                t0 = time.perf_counter()
                raw5 = _call_sig(v5_mod.build_positive_soe_log_dls, {"beta": a, "alpha": a, "delta": delta, "T": T, "eps": eps_soe}, (a, delta, T, eps_soe))
                row["v5_1"] = {**_extract_soe(raw5, a, delta, T), "wall_s": time.perf_counter() - t0}
            except Exception as exc:
                row["v5_1"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        soe_cmp[k] = row

    v6_l1, v6_l2, v5_l1, d_l1 = pde_cmp["v6_1_l1"], pde_cmp["v6_1_l2_1sigma"], pde_cmp["v5_1_l1"], pde_cmp["direct_l1_spsolve"]
    zero_ok = v6_l1.get("status") == "ok" and float(v6_l1.get("l2_err", 1e9)) <= 1e-2
    add_chk("orig_zero_init_half_order", "original_problem", "l2_err <= 1e-2 (32x32, N=128, u0=0)", v6_l1.get("l2_err"), zero_ok, f"v6.1 L1 vs exact, wall_s={v6_l1.get('wall_s')}")
    add_chk("orig_spatial_fractional_orders", "original_problem", "supports spatial fractional (-Delta)^s (README)", has_spatial_frac, has_spatial_frac, f"v6.1 only provides integer 2nd-order FD; init_params={init_params}")
    add_chk("orig_single_table_spatial_frac_baseline", "original_problem", "max spectral L1 err <= 1e-2 across s in {0.5,0.75,1.0}", max(v["spectral_l1_err"] for v in spatial_frac_res.values()), all(v["spectral_l1_err"] <= 1e-2 for v in spatial_frac_res.values()), "Reference graded-L1 table serves all s; v6.1 only covers s=1.0")
    v6_v5orig = v5_orig_cmp.get("v6_1_l1", {})
    add_chk("orig_v5_singular_init", "original_problem", "l2_err <= 1e-2 on u=(1+t^0.5)sin(pi x)sin(pi y)", v6_v5orig.get("l2_err"), v6_v5orig.get("status") == "ok" and float(v6_v5orig.get("l2_err", 1e9)) <= 1e-2, f"direct_l1={v5_orig_cmp['direct_l1_spsolve']['l2_err']:.3e}")

    if v6_l1.get("status") == "ok":
        add_chk("pde_v6_l1_matches_direct_l1", "pde_comparison", "l2_diff <= 1e-3", v6_l1["l2_diff_vs_direct_l1"], v6_l1["l2_diff_vs_direct_l1"] <= 1e-3, f"v6.1={v6_l1['l2_err']:.3e}, direct={d_l1['l2_err']:.3e}")
        sp_dir = d_l1["wall_s"] / max(v6_l1["wall_s"], 1e-12)
        add_chk("pde_v6_l1_speedup_vs_direct_l1", "pde_comparison", "speedup >= 1.0x (32x32, N=128)", sp_dir, sp_dir >= 1.0, f"v6.1={v6_l1['wall_s']:.4f}s vs direct={d_l1['wall_s']:.4f}s")
    if v6_l1.get("status") == "ok" and v5_l1.get("status") == "ok":
        add_chk("pde_v6_vs_v5_accuracy", "pde_comparison", "l2_err(v6.1) <= 1.05 * l2_err(v5.1)", v6_l1["l2_err"] / max(v5_l1["l2_err"], 1e-15), v6_l1["l2_err"] <= 1.05 * v5_l1["l2_err"], f"v6.1={v6_l1['l2_err']:.3e} vs v5.1={v5_l1['l2_err']:.3e}")
        sp_v5 = v5_l1["wall_s"] / max(v6_l1["wall_s"], 1e-12)
        add_chk("pde_v6_vs_v5_speedup", "pde_comparison", "speedup >= 1.0x", sp_v5, sp_v5 >= 1.0, f"v6.1={v6_l1['wall_s']:.4f}s vs v5.1={v5_l1['wall_s']:.4f}s")
    add_chk("pde_v6_l2_1sigma_accuracy", "pde_comparison", "l2_err <= 1e-2 (32x32, N=128)", v6_l2.get("l2_err", v6_l2.get("error")), v6_l2.get("status") == "ok" and float(v6_l2.get("l2_err", 1e9)) <= 1e-2, f"wall_s={v6_l2.get('wall_s')}")

    for k, row in soe_cmp.items():
        c6, c5 = row.get("v6_1", {}), row.get("v5_1", {})
        add_chk(f"soe_v6_positivity_{k}", "soe_compression", "all weights,nodes > 0", c6.get("all_positive"), bool(c6.get("status") == "ok" and c6.get("all_positive")), f"modes={c6.get('n_modes')}, rel_err={c6.get('weighted_max_rel_err')}")
        add_chk(f"soe_v6_rel_err_{k}", "soe_compression", f"rel_err <= {100*eps_soe:.1e}", c6.get("weighted_max_rel_err"), bool(c6.get("status") == "ok" and float(c6.get("weighted_max_rel_err", 1e9)) <= 100 * eps_soe), f"kernel={c6.get('kernel_convention')}")
        if c6.get("status") == "ok" and c5.get("status") == "ok":
            add_chk(f"soe_v6_modes_vs_v5_{k}", "soe_compression", "n_modes(v6.1) <= n_modes(v5.1)", {"v6_1": c6["n_modes"], "v5_1": c5["n_modes"]}, c6["n_modes"] <= c5["n_modes"], f"v6.1 rel={c6['weighted_max_rel_err']:.2e} vs v5.1 rel={c5['weighted_max_rel_err']:.2e}")

    passed = sum(1 for c in checks if c["passed"])
    return _clean({
        "repo": "graded-caputo-solvers",
        "original_problem_alignment": {
            "readme_title": "Graded-grid Caputo diffusion solvers",
            "alignment_status": "partial",
            "passed": False if not has_spatial_frac else zero_ok,
            "zero_init_half_order_graded_supported": zero_ok,
            "supports_spatial_fractional_order": has_spatial_frac,
            "accepts_custom_operator_matrix": accepts_custom_A,
            "soe_decoupled_from_space": soe_decoupled,
            "v6_init_params": init_params,
            "blas_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        },
        "comparisons": {
            "spatial_fractional_single_table_baseline": spatial_frac_res,
            "pde_zero_init_32x32_N128": pde_cmp,
            "pde_v5_singular_init_16x16_N64": v5_orig_cmp,
            "soe_compression_delta1e-5": soe_cmp,
            "graded_zero_init_cross_order_l1": _graded_cross_order_audit(v6_mod),
            "varcoeff_zero_init_cross_order_l1": _varcoeff_cross_order_audit(v6_mod),
        },
        "checks": checks,
        "summary": {"passed": passed, "total": len(checks), "failed": [c["name"] for c in checks if not c["passed"]]},
        "elapsed_s": time.perf_counter() - t_all,
    })


if __name__ == "__main__":
    print(json.dumps(run_audit(), indent=2, ensure_ascii=False))

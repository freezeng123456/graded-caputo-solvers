"""One multi-RHS sparse LU + one correction with verified column errors.

See REFINE.md for hypotheses, arithmetic model and exactly what is timed.
"""
import ctypes
import functools
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import splu


@functools.lru_cache(maxsize=1)
def prepare():
    """Build once per process in a temporary directory, then unlink on load."""
    src = Path(__file__).resolve().with_suffix(".c")
    with tempfile.TemporaryDirectory(prefix="refine59-") as tmp:
        target = str(Path(tmp) / "refine59.so")
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["cc", "-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off",
                        "-fPIC", link, str(src), "-o", target, "-lm"], check=True)
        lib = ctypes.CDLL(target)
    I, D = ctypes.c_int, ctypes.c_double
    arg = np.ctypeslib.ndpointer
    idx = arg(np.int32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    val = arg(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    rhs = arg(np.float64, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED"))
    stats = arg(np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.first_defect.argtypes = [I, I, I, idx, idx, val, D, D, rhs, rhs, rhs, stats]
    lib.second_defect.argtypes = [I, I, idx, idx, val, D, rhs, rhs, rhs, stats]
    lib.first_defect.restype = lib.second_defect.restype = I
    return lib


def _check(code):
    if code == 1:
        raise ArithmeticError("require round-to-nearest and gradual underflow")
    if code == 2:
        raise ValueError("invalid CSR or outside the five-point stencil limits")
    if code == 3:
        raise ArithmeticError("nonfinite or oversized input or solution")


def solve(A, B, s, ell=17, *, count_fill=False):
    """Return Y and err for (ell+s) (A+sI)^(-1) B under REFINE.md hypotheses.

    A is CSR, B is a binary64 array with one or two columns. The caller
    guarantees integer SPD A, ell I <= A, ||A||_inf <= 2**28. A and B are
    read-only inputs. Call prepare() before timed runs to exclude compilation.
    """
    start = clock()
    lib = prepare()
    s, ell = float(s), float(ell)
    if not (math.isfinite(s) and s >= 0 and 1 <= ell <= 2**28):
        raise ValueError("require finite s>=0 and 1<=ell<=2**28")
    n = A.shape[0]
    if (getattr(A, "format", "") != "csr" or A.dtype != np.float64
            or A.shape != (n, n) or not 0 < n < 2**31 or A.nnz >= 2**31):
        raise ValueError("require square binary64 CSR with 32-bit dimensions and nnz")
    b = np.asarray(B)
    if b.ndim == 1:
        b = b[:, None]
    if b.dtype != np.float64 or b.shape not in ((n, 1), (n, 2)):
        raise ValueError("require one or two binary64 RHS columns")
    b = np.asfortranarray(b)
    r = b.shape[1]
    ptr = np.ascontiguousarray(A.indptr, dtype=np.int32)
    idx = np.ascontiguousarray(A.indices, dtype=np.int32)
    # Exact power-of-two scaling keeps products safe even for DBL_MAX shifts.
    scale = math.ldexp(1., min(0, 100-math.frexp(s)[1]))
    sigma, lam = s*scale, ell*scale
    a = np.ascontiguousarray(A.data)
    if scale != 1.:
        a = a*scale
    t0 = clock()
    H = A.tocsc(copy=True)
    if scale != 1.:
        H.data *= scale
    if sigma:
        H.setdiag(H.diagonal()+sigma)
    lu = splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
              options={"SymmetricMode": True})
    del H
    t1 = clock()
    X = np.asfortranarray(lu.solve((lam+sigma)*b))
    t2 = clock()
    R = np.empty_like(b, order="F")
    stats = np.empty((r, 6), dtype=np.float64)
    _check(lib.first_defect(n, r, A.nnz, ptr, idx, a, sigma, lam, b, X, R, stats))
    t3 = clock()
    Z = np.asfortranarray(lu.solve(R))
    t4 = clock()
    _check(lib.second_defect(n, r, ptr, idx, a, sigma, R, Z, X, stats))
    u = 2.**-53
    T, D = lam+sigma, 2.**28*scale+sigma
    pad = 1. + 64*(n+1)*u
    err = np.empty(r)
    for j, row in enumerate(stats):
        beta, xi, rho, zeta, q, tail = map(math.sqrt, row)
        defect = q + 32*u*(rho + D*zeta) + 4096*u*u*(T*beta + D*xi)
        err[j] = pad*(tail + defect/T + 2.**-400)
        if not math.isfinite(err[j]):
            raise ArithmeticError("invalid bound")
    nnz_factor = lu.nnz
    t5 = clock()
    nnz_L, nnz_U = (lu.L.nnz, lu.U.nnz) if count_fill else (None, None)
    t6 = clock()
    del lu
    end = clock()
    factor_ns = (t1-t0) + (end-t6)
    solve_ns = (t2-t1) + (t4-t3)
    return SimpleNamespace(Y=X, err=err, nfactor=1, nsolve=2, factor_ns=factor_ns,
                           solve_ns=solve_ns, cert_ns=end-start-factor_ns-solve_ns,
                           total_ns=end-start, lookup_ns=t6-t5, nnz_factor=nnz_factor,
                           nnz_L=nnz_L, nnz_U=nnz_U, correction_ns=t4-t3)


def _self_test():
    """Tiny rational reference on a weighted path, independent of sparse LU."""
    from fractions import Fraction as Q
    from scipy.sparse import diags, eye

    def exact(w, b, s):
        s = Q(s)
        d = [17+s+l+r for l, r in zip([0]+w, w+[0])]
        y = [(17+s)*Q(v) for v in b]
        for i, g in enumerate(w):
            t = g/d[i]
            d[i+1] -= t*g
            y[i+1] += t*y[i]
        y[-1] /= d[-1]
        for i in reversed(range(len(w))):
            y[i] = (y[i]+w[i]*y[i+1])/d[i]
        return y

    rng = np.random.default_rng(113)
    count = 0
    worst = 0.
    g = 2**26-8
    for n in (1, 2, 7):
        w = ([g, g]+[1]*n)[:n-1]
        off = [-a for a in w]
        diag = [17+a+b for a, b in zip([0]+w, w+[0])]
        A = (diags([off, diag, off], [-1, 0, 1], format="csr", dtype=float)
             if n > 1 else 17*eye(1, format="csr"))
        v = rng.normal(size=n)
        for B in (v[:, None], np.column_stack((v, np.nextafter(v, np.inf))),
                  np.full((n, 1), 2.**40), v[:, None]*2.**-1070, np.zeros((n, 1))):
            for s in (0., 1., 1.03, 2.**-1074, 2**23+.12345, 1.e28, 1.e31, np.finfo(float).max):
                out = solve(A, B, s)
                assert out.factor_ns+out.solve_ns+out.cert_ns == out.total_ns
                for j, eps in enumerate(out.err):
                    truth = exact(w, B[:, j], s)
                    e2 = sum((Q(a)-q)**2 for a, q in zip(out.Y[:, j], truth))
                    assert e2 <= Q(eps)**2
                    worst = max(worst, math.sqrt(float(e2/Q(eps)**2)))
                    count += 1
        if n == 2:
            s = 2*g+17
            nearest = Q(17+s, 2*s)
            floor = abs(Q(float(nearest))-nearest)/Q(17, s)
            assert floor > Q(2, 10**10)
            out = solve(A, np.array([1., -1.]), s, count_fill=True)
            assert out.err[0]**2 >= 2*float(floor*Q(17, s))**2
            print(f"High mode rounding floor relative to inverse at zero: {float(floor):.12g}")
    print(f"{count} column bounds passed. Largest measured error / bound: {worst:.12g}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    _self_test()

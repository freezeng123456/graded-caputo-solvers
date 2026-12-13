"""Checked unnormalized shifted solves. Read DIRECT.md for hypotheses and proof."""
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
    """Compile and load the checked arithmetic once, outside per-shift timing."""
    src = Path(__file__).resolve().with_suffix(".c")
    with tempfile.TemporaryDirectory(prefix="direct74-") as tmp:
        target = str(Path(tmp) / "direct74.so")
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["cc", "-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off",
                        "-fPIC", link, str(src), "-o", target, "-lm"], check=True)
        lib = ctypes.CDLL(target)
    I, D = ctypes.c_int, ctypes.c_double
    arg = np.ctypeslib.ndpointer
    idx = arg(np.int32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    val = arg(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    rhs = arg(np.float64, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED"))
    sol = arg(np.complex128, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED"))
    stats = arg(np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.screen.argtypes = [I, I, I, idx, idx, val, rhs, val]
    lib.initial.argtypes = [I, I, idx, idx, val, D, D, rhs, sol, sol, stats]
    lib.finish.argtypes = [I, I, idx, idx, val, D, D, sol, sol, sol, stats]
    lib.screen.restype = lib.initial.restype = lib.finish.restype = I
    return lib


def _check(code):
    if code == 1:
        raise ArithmeticError("require round-to-nearest and gradual underflow")
    if code == 2:
        raise ValueError("invalid CSR, integer entries, row sum or stencil")
    if code:
        raise ArithmeticError("nonfinite or oversized right side, solution or correction")


def _index(x):
    if x.dtype != np.int32 and (x.dtype != np.int64 or
                                np.min(x) < 0 or np.max(x) >= 2**31):
        raise ValueError("require signed 32-bit addressable CSR indices")
    return np.ascontiguousarray(x, np.int32)


def _valid_shift(x, y):
    if not (0 <= x <= 2.**60 and abs(y) <= 2.**60):
        return False
    if x <= 2.**59 and abs(y) <= 2.**59:
        return True
    # On the rim compare the exact dyadic squared modulus, including a
    # subnormal transverse component too small to affect rounded hypot().
    a, b = x.as_integer_ratio()
    c, d = y.as_integer_ratio()
    return (a*d)**2 + (b*c)**2 <= ((b*d)**2 << 120)


def solve(A, B, z, ell=17, *, count_fill=False):
    """Bound each column of (A + z I)^(-1) B in absolute Euclidean norm.

    The caller supplies a symmetric integer CSR matrix with A >= ell I.
    See DIRECT.md for arithmetic assumptions and supported sizes. Call
    prepare() once before timing. A and B are read-only.
    """
    start = clock()
    lib = prepare()
    z, ell = complex(z), float(ell)
    x, y = z.real, z.imag
    if not _valid_shift(x, y) or not 1 <= ell <= 2.**28:
        raise ValueError("require Re z >= 0, |z| <= 2^60, 1 <= ell <= 2^28")
    n = A.shape[0]
    if (getattr(A, "format", "") != "csr" or A.shape != (n, n)
            or not 0 < n < 2**31 or len(A.indptr) != n+1
            or (A.dtype != np.float64 and A.dtype.kind not in "iu")
            or not 0 < A.nnz < 2**31
            or min(len(A.indices), len(A.data)) < A.nnz):
        raise ValueError("require square, 32-bit addressable integer or binary64 CSR")
    b = np.asarray(B)
    if b.ndim == 1:
        b = b[:, None]
    if b.dtype != np.float64 or b.shape not in ((n, 1), (n, 2)):
        raise ValueError("require one or two binary64 columns")
    b = np.asfortranarray(b)
    r = b.shape[1]
    ptr, idx = _index(A.indptr), _index(A.indices)
    a = np.ascontiguousarray(A.data, np.float64)
    top = np.empty(1)
    _check(lib.screen(n, r, A.nnz, ptr, idx, a, b, top))

    t0 = clock()
    # Symmetry lets us form a private CSC copy directly from CSR storage.
    H = A.T.astype(np.complex128 if y else np.float64, copy=True)
    if x or y:
        H.setdiag(H.diagonal() + (z if y else x))
    lu = splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
              options={"SymmetricMode": True})
    del H
    t1 = clock()
    X = np.asfortranarray(lu.solve(b), dtype=np.complex128)
    t2 = clock()
    R = np.empty_like(X, order="F")
    stats = np.empty((r, 6), dtype=np.float64)
    _check(lib.initial(n, r, ptr, idx, a, x, y, b, X, R, stats))
    t3 = clock()
    Z = np.asfortranarray(lu.solve(R if y else R.real), dtype=np.complex128)
    t4 = clock()
    _check(lib.finish(n, r, ptr, idx, a, x, y, R, Z, X, stats))

    u = 2.**-53
    h = ell+x
    T, D = math.sqrt(h*h+y*y), float(top[0])+x+abs(y)
    pad = 1. + 64*(n+1)*u
    err = np.empty(r)
    for j, row in enumerate(stats):
        beta, xi, rho, eta, q, tail = map(math.sqrt, row)
        defect = q + 4*u*(rho + q) + 4096*u*u*(beta + rho + D*(xi+eta))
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

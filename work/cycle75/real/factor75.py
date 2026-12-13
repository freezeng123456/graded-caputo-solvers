"""Repeated real shifted solves under FracTransfer/REFINE.md.

Call prepare() before timing. Factor(A,s,ell) snapshots the matrix. Each
sequential solve(B) recomputes both checks against that fixed snapshot.
Errors are absolute Euclidean bounds for individual columns of
(ell+s)(A+sI)^(-1) B. They need propagation for any combined response.
"""
import math
from pathlib import Path
import sys
from time import process_time_ns as clock
from typing import NamedTuple

import numpy as np
from scipy.sparse.linalg import splu

_source = Path(__file__).resolve().parents[3] / "outputs" / "FracTransfer"
if str(_source) not in sys.path:
    sys.path.append(str(_source))
from refine59 import prepare, _check


class Result(NamedTuple):
    Y: np.ndarray
    err: np.ndarray
    solve_ns: int
    cert_ns: int
    correction_ns: int


class Factor:
    """One LU. Caller provides valid binary64 integer CSR under C59.

    In particular, A is symmetric, A >= ell I, each row has <=5 entries
    and ||A||_inf <= 2**28. See REFINE.md for floating-point assumptions.
    factor_ns includes all one-time setup except a prior prepare(). Use
    close() to measure release separately after the last query.
    """

    def __init__(self, A, s, ell=17):
        start = clock()
        self._lib = prepare()
        s, ell = float(s), float(ell)
        if not (math.isfinite(s) and s >= 0 and 1 <= ell <= 2**28):
            raise ValueError("require finite s>=0 and 1<=ell<=2**28")
        n = A.shape[0]
        if (getattr(A, "format", "") != "csr" or A.dtype != np.float64
                or A.shape != (n, n) or not 0 < n < 2**31
                or len(A.indptr) != n+1 or not 0 < A.nnz < 2**31
                or min(len(A.indices), len(A.data)) < A.nnz):
            raise ValueError("require square binary64 CSR with 32-bit dimensions and nnz")
        nnz = int(A.nnz)
        ptr = np.array(A.indptr, dtype=np.int32, copy=True)
        idx = np.array(A.indices[:nnz], dtype=np.int32, copy=True)
        a = np.array(A.data[:nnz], copy=True)
        # Same power-of-two scaling and SuperLU path as refine59.solve.
        scale = math.ldexp(1., min(0, 100-math.frexp(s)[1]))
        sigma, lam = s*scale, ell*scale
        H = A.tocsc(copy=True)
        if scale != 1.:
            a *= scale
            H.data *= scale
        if sigma:
            H.setdiag(H.diagonal()+sigma)
        lu = splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                  options={"SymmetricMode": True})
        del H
        for v in (ptr, idx, a):
            v.flags.writeable = False
        self._csr = ptr, idx, a
        self.csr_bytes = ptr.nbytes+idx.nbytes+a.nbytes
        self._n, self._nnz = n, nnz
        self._sigma, self._lam, self._scale = sigma, lam, scale
        self._lu = lu
        self.nnz_factor = lu.nnz
        self.factor_ns = clock()-start

    def solve(self, B):
        """Check a new binary64 vector or one/two columns with |B_ij| <= 2**40."""
        start = clock()
        lu = self._lu
        if lu is None:
            raise RuntimeError("factor is closed")
        n, lib = self._n, self._lib
        ptr, idx, a = self._csr
        sigma, lam = self._sigma, self._lam
        b = np.asarray(B)
        if b.ndim == 1:
            b = b[:, None]
        if b.dtype != np.float64 or b.shape not in ((n, 1), (n, 2)):
            raise ValueError("require one or two binary64 RHS columns")
        b = np.asfortranarray(b)
        r = b.shape[1]
        t1 = clock()
        X = np.asfortranarray(lu.solve((lam+sigma)*b))
        t2 = clock()
        R = np.empty_like(b, order="F")
        stats = np.empty((r, 6), dtype=np.float64)
        _check(lib.first_defect(n, r, self._nnz, ptr, idx, a, sigma, lam, b, X, R, stats))
        t3 = clock()
        Z = np.asfortranarray(lu.solve(R))
        t4 = clock()
        _check(lib.second_defect(n, r, ptr, idx, a, sigma, R, Z, X, stats))
        u = 2.**-53
        T, D = lam+sigma, 2.**28*self._scale+sigma
        pad = 1. + 64*(n+1)*u
        err = np.empty(r)
        for j, row in enumerate(stats):
            beta, xi, rho, zeta, q, tail = map(math.sqrt, row)
            defect = q + 32*u*(rho + D*zeta) + 4096*u*u*(T*beta + D*xi)
            err[j] = pad*(tail + defect/T + 2.**-400)
            if not math.isfinite(err[j]):
                raise ArithmeticError("invalid bound")
        solve_ns = (t2-t1) + (t4-t3)
        return Result(X, err, solve_ns, clock()-start-solve_ns, t4-t3)

    def close(self):
        """Release snapshot and factors. Return additional CPU nanoseconds."""
        if self._lu is None:
            return 0
        start = clock()
        self._lu = self._csr = None
        return clock()-start

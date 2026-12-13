"""Checked backward Euler for real two-channel int64 loads.

Call prepare() once before timing. fit(A,B,l,h,tau) retains a SuperLU
factor per distinct step. plan.evaluate(c) -> namespace(Y,bound,stats).
Y has shape (n,N). Unsupported numerical checks return bound=inf and
a NaN suffix. See MARCH.md for exact assumptions and accounting.
"""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time as cpu
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import splu


@lru_cache(None)
def prepare():
    src = Path(__file__).resolve().with_suffix('.c')
    shared = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='march76-') as tmp:
        out = Path(tmp) / 'march76.so'
        subprocess.run(['cc','-O3','-std=c11','-fPIC','-fno-fast-math',
                        '-ffp-contract=off',shared,str(src),'-o',str(out),'-lm'],
                       check=True)
        lib = ct.CDLL(str(out))
    p, i, d = ct.c_void_p, ct.c_int, ct.c_double
    lib.march76_mode.argtypes = []
    lib.march76_mode.restype = i
    lib.march76_rhs.argtypes = [i,p,d,d,d,p,p,p]
    lib.march76_rhs.restype = d
    lib.march76_defect.argtypes = [i,p,p,p,d,p,p,p,i,p,p]
    lib.march76_defect.restype = i
    if not lib.march76_mode():
        raise ArithmeticError('requires nearest-even rounding and gradual underflow')
    return lib


def fit(A,B,l,h,tau):
    """C59 SPD operator with known floor l, two int64 loads, dyadic schedule."""
    return _Plan(A,B,l,h,tau)


def _snapshot(A):
    n = A.shape[0]
    if (getattr(A,'format','') != 'csr' or A.dtype != np.float64 or
            A.shape != (n,n) or not 0<n<2**31 or
            len(A.indptr)!=n+1 or A.indptr[0]!=0 or not 0<A.nnz<2**31
            or min(len(A.data),len(A.indices))<A.nnz):
        raise ValueError('requires binary64 square CSR with int32 dimensions')
    A = A.copy()
    A.check_format(full_check=True)
    if ((np.diff(A.indptr)>5).any() or
            not np.all(np.abs(A.data)<=2.**28) or
            not np.array_equal(np.trunc(A.data),A.data)):
        raise ValueError('requires at most five integer entries of magnitude <=2^28 per row')
    A.sum_duplicates()
    if (A-A.T).nnz:
        raise ValueError('requires symmetric operator')
    D = float(abs(A).sum(axis=1).max())
    if not 1.<=D<=2.**28:
        raise ValueError('requires absolute row sums <=2^28')
    return A, D


_u = 2.**-53
_pad = 1.+2.**-18


def _check(prev,fsq,xsq,rsq,t,ell,D,compensated):
    """Return local-data tuple and prefix bound. All norms use C reductions."""
    xp,ep,S,T = prev
    x,f,r = math.sqrt(xsq),math.sqrt(fsq),math.sqrt(rsq)
    P = xp+f+(1.+t*D)*x
    defect = r+6.*_u*f+(8192.*_u*_u if compensated else 8.*_u)*P
    e = _pad*(ep+defect+2.**-420)/(1.+t*ell)
    S1 = S+t*(e*e)
    T1 = T+t*xsq
    bound = math.inf
    if T1>=2.**-700 and math.isfinite(S1) and math.isfinite(T1):
        delta = _pad*(math.sqrt(S1)+2.**-430)/math.sqrt(T1)
        if 0.<=delta<.5:
            bound = _pad*delta/(1.-delta)
    return (x,e,S1,T1),bound


class _Plan:
    def __init__(self,A,B,l,h,tau):
        start = cpu()
        if not prepare().march76_mode():
            raise ArithmeticError('requires nearest-even rounding and gradual underflow')
        self._ell = float(l)
        if not (1.<=self._ell<=2.**28 and self._ell<=float(h)<math.inf):
            raise ValueError('requires 1 <= l <= 2^28 and l <= h < infinity')
        A, self._D = _snapshot(A)
        self._n = n = A.shape[0]
        B = np.asarray(B)
        if B.shape!=(n,2) or B.dtype!=np.int64:
            raise ValueError('requires two int64 load columns')
        self._B = B = B.copy(order='C')
        tau = np.asarray(tau)
        if tau.dtype.kind not in 'fiu' or tau.ndim!=1 or not 1<=len(tau)<=8192:
            raise ValueError('requires 1 to 8192 positive power-of-two steps')
        if (not np.all((tau>=2.**-40)&(tau<=2.**10)) or
                not np.all(np.frexp(tau)[0]==.5)):
            raise ValueError('step sizes must be powers of two in [2^-40, 2^10]')
        self._tau = tau = np.array(tau,dtype=np.float64,copy=True)
        ptr = np.array(A.indptr,dtype=np.int32,copy=True)
        idx = np.array(A.indices,dtype=np.int32,copy=True)
        vals = np.array(A.data,copy=True)
        for v in (B,tau,ptr,idx,vals):
            v.flags.writeable=False
        self._csr = ptr,idx,vals
        t0 = cpu()
        self._lu = factors = {}
        base = A.tocsc()
        for step in np.unique(tau):
            H = base*step
            H.setdiag(H.diagonal()+1.)
            factors[float(step)] = splu(H,permc_spec='MMD_AT_PLUS_A',
                    diag_pivot_thresh=0.,options={'SymmetricMode':True})
            del H
        del A,base
        lu_time = cpu()-t0
        nnz = sum(int(lu.nnz) for lu in factors.values())
        raw = sum(v.nbytes for v in (B,tau,ptr,idx,vals))
        retained = raw+12*nnz+(16*n+8)*len(factors)
        self.stats = dict(lu=lu_time,factors=len(factors),factor_nnz=nnz,
                          raw_bytes=raw,retained_bytes=retained,stored=retained,
                          setup=cpu()-start)

    def evaluate(self,c):
        """All states or +inf with an unsupported NaN suffix. Timings in CPU s."""
        start = cpu()
        lib = prepare()
        if not lib.march76_mode():
            raise ArithmeticError('requires nearest-even rounding and gradual underflow')
        n, tau = self._n, self._tau
        N = len(tau)
        c = np.asarray(c)
        if c.dtype!=np.float64 or c.shape!=(N,2):
            raise ValueError('requires real binary64 c of shape (len(tau),2)')
        c = c.copy(order='C')
        ac = np.abs(c)
        if not np.all((ac==0.)|((ac>=2.**-100)&(ac<=2.**100))):
            raise ValueError('nonzero entries must have magnitude in [2^-100,2^100]')
        del ac
        Y = np.empty((n,N),dtype=np.float64,order='F')
        zero = np.zeros(n)
        f,b,r = (np.empty(n) for _ in range(3))
        norms = (ct.c_double*2)()
        Bp,yp = self._B.ctypes.data,Y.ctypes.data
        fp,bp,rp = f.ctypes.data,b.ctypes.data,r.ctypes.data
        pp = zero.ctypes.data
        args = (n,)+(tuple(v.ctypes.data for v in self._csr))
        rhs,defect = lib.march76_rhs,lib.march76_defect
        ell,D = self._ell,self._D
        prev = (0.,0.,0.,0.)
        peak = solves = corrections = loads = 0.
        completed = substitutions = checks = refined = zero_prefixes = 0
        reason = None
        for j in range(N):
            t = float(tau[j])
            begin = cpu()
            fsq = rhs(n,Bp,t,c[j,0],c[j,1],pp,fp,bp)
            loads += cpu()-begin
            if not 0.<=fsq<math.inf:
                reason = 'invalid arithmetic mode or load magnitude'
                break
            if fsq==0. and j==zero_prefixes:
                Y[:,j] = 0.
                zero_prefixes += 1
                completed += 1
                continue
            solve = self._lu[t].solve
            begin = cpu()
            Y[:,j] = solve(b)
            solves += cpu()-begin
            substitutions += 1
            xp = yp+8*j*n
            checks += 1
            if not defect(*args,t,pp,fp,xp,0,rp,norms):
                reason = 'invalid arithmetic mode or proposed state'
                break
            state,rel = _check(prev,fsq,*norms,t,ell,D,False)
            if rel>1.e-6:
                # Retry with a compensated residual. If still necessary,
                # use that residual to correct and recheck the returned state.
                checks += 1
                if not defect(*args,t,pp,fp,xp,1,rp,norms):
                    reason = 'compensated residual failed'
                    break
                state,rel = _check(prev,fsq,*norms,t,ell,D,True)
                if rel>1.e-6:
                    begin = cpu()
                    Y[:,j] += solve(r)
                    elapsed = cpu()-begin
                    solves += elapsed
                    corrections += elapsed
                    substitutions += 1
                    refined += 1
                    checks += 1
                    if not defect(*args,t,pp,fp,xp,1,rp,norms):
                        reason = 'invalid corrected state'
                        break
                    state,rel = _check(prev,fsq,*norms,t,ell,D,True)
                if not 0.<=rel<=1.e-6:
                    reason = 'prefix relative tolerance unsupported'
                    break
            peak = max(peak,rel)
            pp,prev = xp,state
            completed += 1
        if completed<N:
            Y[:,completed:] = np.nan
            peak = math.inf
        total = cpu()-start
        stats = dict(cpu=total,solves=solves,loads=loads,checks=total-solves-loads,
                     correction=corrections,substitutions=substitutions,
                     refinements=refined,residual_passes=checks,zero_prefixes=zero_prefixes,
                     unsupported=N-completed,reason=reason,work_bytes=40*n+64*N,
                     output_bytes=Y.nbytes)
        return SimpleNamespace(Y=Y,bound=peak,stats=stats)

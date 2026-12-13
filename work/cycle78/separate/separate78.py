"""Checked real backward substitution for (D_half+A)Y=Bc on power grids.

See SEPARATE.md. prepare() caches all C kernels. fit(...).evaluate(c)
certifies each supplied history separately in the physical prefix norms.
"""
import ctypes as ct
from functools import lru_cache
import math
import operator
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time as cpu
from types import SimpleNamespace

import numpy as np

_here = Path(__file__).resolve().parent
for _p in (_here.parent/'half', _here.parents[1]/'cycle75'/'real'):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
import half78
import factor75


@lru_cache(None)
def prepare():
    """Build and load once, prior to timed runs."""
    factor75.prepare()
    half78.prepare()
    src = Path(__file__).resolve().with_suffix('.c')
    with tempfile.TemporaryDirectory(prefix='separate78-') as tmp:
        out = Path(tmp)/'separate78.so'
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off',
                        '-fPIC',link,str(src),'-o',str(out),'-lm'], check=True)
        lib = ct.CDLL(str(out))
    p,i,d = ct.c_void_p,ct.c_int,ct.c_double
    lib.mode78.argtypes = []
    lib.load78.argtypes = [i,i,i,p,p,p,p,p,p,p,p]
    lib.check78.argtypes = [i,p,p,p,d,p,p,i,p]
    lib.mode78.restype = lib.load78.restype = lib.check78.restype = i
    if not lib.mode78():
        raise ArithmeticError('requires nearest-even with gradual underflow')
    return lib


def _snapshot(A):
    n = A.shape[0]
    if (getattr(A,'format','')!='csr' or A.dtype!=np.float64 or
            A.shape!=(n,n) or not 1<=n<=8192 or len(A.indptr)!=n+1 or
            A.indptr[0]!=0 or not 0<A.nnz<=5*n or
            min(len(A.data),len(A.indices))<A.nnz):
        raise ValueError('require square binary64 CSR with n in 1..8192')
    A = A.copy()
    A.check_format(full_check=True)
    if ((np.diff(A.indptr)>5).any() or
            not np.all(np.abs(A.data)<=2.**28) or
            not np.array_equal(np.trunc(A.data),A.data)):
        raise ValueError('require at most five integer entries per row')
    A.sum_duplicates()
    A.indptr = np.require(A.indptr,dtype=np.int32,requirements=['C','A'])
    A.indices = np.require(A.indices,dtype=np.int32,requirements=['C','A'])
    A.data = np.require(A.data,requirements=['C','A'])
    if (A-A.T).nnz:
        raise ValueError('require symmetric matrix')
    D = float(abs(A).sum(axis=1).max())
    if not 1.<=D<=2.**28:
        raise ValueError('require absolute row sums <=2^28')
    return A,D


def fit(A,B,l,h,N,g,cache=False):
    """Caller guarantees A >= l I. Cache keeps all graded LU factors."""
    return _Plan(A,B,l,h,N,g,cache)


def _factor_bytes(f,n):
    return f.csr_bytes+12*int(f.nnz_factor)+16*n+8


_u = 2.**-53
_pad = 1.+2.**-24
_scale = 2.**104


def _bound(v,j,s,T,ell,D,S,R,tight=None):
    ff,bb,X,E,xx,rr = v
    x = math.sqrt(xx)
    P = E+(j+24)*_u*X+8*_u*s*x+3*_u*math.sqrt(ff)+2*_u*math.sqrt(bb)
    if tight is None:
        P += math.sqrt(rr)+8*_u*((D+s)*x+math.sqrt(bb))
    else:
        P += (ell+s)*(_scale*tight+4*_u*x)
    e = _pad*(P+2.**-360)/(ell+s)
    S1,R1 = S+T*(e*e), R+T*xx
    rel = math.inf
    if R1>=2.**-600 and math.isfinite(S1) and math.isfinite(R1):
        delta = _pad*(math.sqrt(S1)+2.**-360)/math.sqrt(R1)
        if 0.<=delta<.5:
            rel = _pad*delta/(1.-delta)
    return x,e,S1,R1,rel


class _Plan:
    def __init__(self,A,B,l,h,N,g,cache):
        start = cpu()
        if not prepare().mode78():
            raise ArithmeticError('requires nearest-even with gradual underflow')
        N,g = operator.index(N),operator.index(g)
        if not 1<=N<=128 or not 1<=g<=14:
            raise ValueError('require N in 1..128 and integer g in 1..14')
        self._ell = float(l)
        if not (1<=self._ell<=2.**28 and self._ell<=float(h)<math.inf):
            raise ValueError('require 1 <= l <= 2^28 and finite h >= l')
        self._A,self._D = A,D = _snapshot(A)
        self._n = n = A.shape[0]
        B = np.asarray(B)
        if B.dtype!=np.int64 or B.shape!=(n,2):
            raise ValueError('require signed int64 B of shape (n,2)')
        self._B = B = B.copy(order='C')
        self._narrow = -2**52 < int(B.min()) and int(B.max()) < 2**52
        self._grid = grid = half78.grid(N,g)
        self._factors = factors = {}
        start_lu = cpu()
        if cache or g==1:
            for s in sorted(set(map(float,grid._d))):
                factors[s] = factor75.Factor(A,s,self._ell)
        lu = cpu()-start_lu
        raw = A.data.nbytes+A.indices.nbytes+A.indptr.nbytes+B.nbytes+grid.nbytes
        nnz = sum(int(f.nnz_factor) for f in factors.values())
        retained = raw+sum(_factor_bytes(f,n) for f in factors.values())
        for a in (A.data,A.indices,A.indptr,B):
            a.flags.writeable = False
        self.stats = dict(lu=lu,factors=len(factors),factor_nnz=nnz,raw_bytes=raw,
                          retained_bytes=retained,stored=retained,setup=cpu()-start)

    def evaluate(self,c):
        """Return unscaled n x N Y with bound, or inf and an unsupported NaN suffix."""
        start = cpu()
        lib = prepare()
        if not lib.mode78():
            raise ArithmeticError('requires nearest-even with gradual underflow')
        N,n,A,grid = self._grid.N,self._n,self._A,self._grid
        c = np.asarray(c)
        if c.dtype!=np.float64 or c.shape!=(N,2):
            raise ValueError('require binary64 c of shape (N,2)')
        c = c.copy(order='C')
        if not (np.all(np.abs(c)<=1024) and np.array_equal(np.trunc(c),c)):
            raise ValueError('require integral c with magnitude <=1024')
        Y = np.empty((n,N),dtype=np.float64,order='F')
        xn,en = np.zeros(N),np.zeros(N)
        b = np.empty(n)
        v = (ct.c_double*6)()
        yp,bp = Y.ctypes.data,b.ctypes.data
        load = (self._narrow,self._B.ctypes.data,c.ctypes.data,grid._q.ctypes.data,
                yp,xn.ctypes.data,en.ctypes.data,bp,v)
        check = (n,A.indptr.ctypes.data,A.indices.ctypes.data,A.data.ctypes.data)
        ell,D = self._ell,self._D
        S = R = peak = 0.
        lu = loads = solves = correction = 0.
        nf = nnz = stream = substitutions = refinements = passes = 0
        completed = zeros = 0
        reason = None
        for j in range(N):
            s,T = float(grid._d[j]),float(grid._T[j])
            t0 = cpu()
            ok = lib.load78(n,j,*load)
            loads += cpu()-t0
            if not ok:
                reason = 'invalid arithmetic mode or history'
                break
            if v[0]==0 and j==zeros:
                Y[:,j] = 0.
                zeros += 1
                completed += 1
                continue
            f = self._factors.get(s)
            temporary = f is None
            if temporary:
                t0 = cpu()
                f = factor75.Factor(A,s,ell)
                lu += cpu()-t0
                nf += 1
                nnz += int(f.nnz_factor)
                stream = max(stream,_factor_bytes(f,n))
            try:
                xp = yp+8*n*j
                t0 = cpu()
                Y[:,j] = f._lu.solve(b)
                solves += cpu()-t0
                substitutions += 1
                passes += 1
                ok = lib.check78(*check,s,bp,xp,0,v)
                rel = math.inf
                if ok:
                    x,e,S1,R1,rel = _bound(v,j,s,T,ell,D,S,R)
                if not rel<=1.e-6:
                    refinements += 1
                    try:
                        col = f.solve(b/_scale)
                    except ArithmeticError:
                        reason = 'checked correction unsupported'
                        break
                    solves += col.solve_ns*1.e-9
                    correction += col.correction_ns*1.e-9
                    substitutions += 2
                    passes += 2
                    Y[:,j] = (col.Y[:,0]*_scale)/(ell+s)
                    if not lib.check78(*check,s,bp,xp,1,v):
                        reason = 'corrected state out of range'
                        break
                    x,e,S1,R1,rel = _bound(v,j,s,T,ell,D,S,R,float(col.err[0]))
                    del col
                    if not rel<=1.e-6:
                        reason = 'prefix tolerance unsupported'
                        break
                S,R,xn[j],en[j] = S1,R1,x,e
                completed += 1
                peak = max(peak,rel)
            finally:
                if temporary:
                    lu += f.close()*1.e-9
        if completed<N:
            Y[:,completed:] = np.nan
            peak = math.inf
        total = cpu()-start
        stats = dict(cpu=total,lu=lu,factors=nf,factor_nnz=nnz,loads=loads,
                     solves=solves,checks=total-lu-solves-loads,correction=correction,
                     substitutions=substitutions,refinements=refinements,
                     residual_passes=passes,zero_prefixes=zeros,
                     unsupported=N-completed,reason=reason,output_bytes=Y.nbytes,
                     stream_bytes=stream,work_bytes=(48 if refinements else 16)*n+64*N+128+stream)
        return SimpleNamespace(Y=Y,bound=peak,stats=stats)

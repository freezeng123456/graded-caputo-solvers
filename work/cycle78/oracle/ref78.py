"""Independent Arb audit of half-order Caputo L1 on power-law grids.

Spatial path verification and exact source shearing reuse the read-only C76
reference. See README.md for the weighted inverse estimate.
"""
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from math import inf, isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from flint import arb, arb_mat


_spec = spec_from_file_location('_c76ref', Path(__file__).resolve().parents[2]
                                / 'cycle76/oracle/ref76.py')
_old = module_from_spec(_spec)
_spec.loader.exec_module(_old)
_frac, _rational = _old._frac, _old._rational
_float64, _relative = _old._float64, _old._relative
_squared_norm, _precision = _old._squared_norm, _old._ref._precision


def _gamma(g):
    if isinstance(g, (float, np.float64)):
        if not isfinite(g):
            raise ValueError('Nonfinite grid exponent')
        g = Fraction.from_float(float(g))
    else:
        g = _frac(g)
    if g <= 0:
        raise ValueError('Expected a positive grid exponent')
    return g


def _mesh(N, gamma):
    """Enclose tau, diag(D), minus strict lower triangle, weighted gain."""
    if gamma.denominator == 1 and gamma <= 1024:
        grid = [_rational(Fraction(j,N)**int(gamma)) for j in range(N+1)]
    else:
        g = _rational(gamma)
        grid = [arb(0)] + [(arb(j)/N)**g for j in range(1,N)] + [arb(1)]
    tau = [v-u for u,v in zip(grid, grid[1:])]
    if not all(t.is_finite() and t > 0 for t in tau):
        raise ArithmeticError('Unresolved grid spacing, increase precision')
    factor = 2/arb.pi().sqrt()
    diag = [factor/t.sqrt() for t in tau]
    lower = []
    for i in range(N):
        # r[j]=sqrt(t_(i+1)-t_j). Rationalize the divided difference,
        # then its first difference to preserve tiny history coefficients.
        r = [(grid[i+1]-grid[j]).sqrt() for j in range(i+1)] + [arb(0)]
        s = [u+v for u,v in zip(r,r[1:])]
        lower.append([factor*(tau[j]+tau[j+1]) /
                      (s[j]*s[j+1]*(r[j]+r[j+2])) for j in range(i)])
    # Weighted Schur estimate common to every prefix and every rate >= 1.
    x = [None]*N
    for j in reversed(range(N)):
        x[j] = (tau[j]+sum(lower[i][j]*x[i] for i in range(j+1,N)))/(1+diag[j])
    gain2 = [(v/t).upper() for v,t in zip(x,tau)]
    if not all(v.is_finite() and v > 0 for v in gain2):
        raise ArithmeticError('Could not bound inverse of the temporal matrix')
    cap2 = (arb.pi()/4*sum(i*t for i,t in enumerate(tau,1))).upper()
    gain = min(max(gain2),cap2).sqrt().upper()
    return tau, diag, lower, gain


def _solve(diag, lower, rates, rows):
    """In-place block triangular solve. rows omits the known zero prefix."""
    def solve(l, r):
        if r-l <= 5:
            for i in range(l,r):
                b = rows[i]
                for j in range(l,i):
                    w = lower[i][j]
                    b = [x+w*y for x,y in zip(b,rows[j])]
                d = diag[i]
                rows[i] = [x/(d+s) for x,s in zip(b,rates)]
            return
        mid = (l+r)//2
        solve(l,mid)
        W = arb_mat([row[l:mid] for row in lower[mid:r]])
        correction = (W*arb_mat(rows[l:mid])).tolist()
        for i,delta in enumerate(correction,mid):
            rows[i] = [b+v for b,v in zip(rows[i],delta)]
        solve(mid,r)
    l = next((j for j,row in enumerate(rows) if row is not None),len(rows))
    solve(l,len(rows))


class Oracle(_old.Oracle):
    """check(alpha,gamma,c,Y,scale=1) returns outward upper bounds per prefix.

    last_interval stores both endpoints. last_gain bounds the weighted temporal
    inverse norm for all rates >= 1. last_eps is the resulting candidate defect.
    The most recent trajectory is cached. Run serially (global FLINT precision).
    """
    def clear_cache(self):
        super().clear_cache()
        self.last_gain = self.last_eps = None

    def _trajectory(self, alpha, gamma, c):
        N = len(c)
        tau, diag, lower, gain = _mesh(N, gamma)
        eps = ((self.delta + self.rho*(1+self.delta).sqrt()*gain).upper()
               if alpha else arb(0))
        if not (eps.is_finite() and eps < 1):
            raise ArithmeticError('Spatial defect amplified too far, increase precision')
        if alpha:
            a = _rational(alpha)
            p = [s**a for s in self._s] if alpha != 1 else self._s
            u,v = self._modal
        else:
            p = [arb(1)]*self.n
            u,v = self._original
        q = self._q
        samples = []
        rows = []
        total = arb(0)
        for i,(c0,c1) in enumerate(c.tolist()):
            f0,f1 = Fraction.from_float(c0),Fraction.from_float(c1)
            left = f0 + q*f1 if self._nonzero[0] else Fraction(0)
            right = f1/q.denominator if self._nonzero[1] else Fraction(0)
            if not (left or right) and (not rows or rows[-1] is None):
                rows.append(None)
                continue
            b0,b1 = _rational(left),_rational(right)
            rows.append([b0*g+b1*h for g,h in zip(u,v)])
        _solve(diag,lower,p,rows)
        for i,state in enumerate(rows):
            if state is None:
                samples.append(None)
                continue
            if alpha:
                W = arb_mat(self.n0,self.n1,state)
                field = (self._x*W*self._yt).entries()
            else:
                field = state
            total = total + tau[i]*_squared_norm(field)
            if not (total.is_finite() and total > 0):
                raise ArithmeticError('Unresolved nonzero prefix, increase precision')
            samples.append((field,total))
        self.last_gain, self.last_eps = gain, eps
        return tau, samples

    def check(self, alpha, gamma, c, Y, scale=1):
        """Audit exact scale times binary64 Y against the discrete solution.

        alpha and scale are integer or Fraction. Positive gamma also accepts
        exact binary64. The shapes of c and Y are (N,2) and (n,N).
        """
        start = perf_counter()
        self.last_interval = self.last_seconds = self.last_target_seconds = None
        alpha, scale, gamma = _frac(alpha), _frac(scale), _gamma(gamma)
        if not 0 <= alpha <= 1:
            raise ValueError('Expected 0 <= alpha <= 1')
        c = np.asarray(c)
        if c.ndim != 2 or not len(c):
            raise ValueError('Expected at least one step of two source weights')
        N = len(c)
        c = _float64(c, (N,2))
        Y = _float64(Y, (self.n,N))
        key = alpha, gamma, c.tobytes()
        with _precision(self.bits):
            if key != self._key:
                self.clear_cache()
                build = perf_counter()
                self._cache = self._trajectory(alpha,gamma,c)
                self.last_target_seconds = perf_counter()-build
                self._key = key
            else:
                self.last_target_seconds = 0.
            tau,samples = self._cache
            factor = _rational(scale)
            total = arb(0)
            bounds = []
            mismatch = False
            for t,y,item in zip(tau,Y.T,samples):
                if item is None:
                    if scale and any(y.tolist()):
                        mismatch = True
                        total = total + t*_squared_norm(arb(v)*factor for v in y.tolist())
                    bounds.append((inf,inf) if mismatch else (0.,0.))
                    continue
                field,den = item
                total = total + t*_squared_norm(arb(v)*factor-w
                                                 for v,w in zip(y.tolist(),field))
                d = (total/den).nonnegative_part().sqrt()
                bounds.append(_relative(d, self.last_eps))
        self.last_interval = np.array(bounds,dtype=np.float64)
        self.last_seconds = perf_counter()-start
        return self.last_interval[:,1].copy()

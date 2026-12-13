"""Independent Arb audit of real variable-step fractional backward Euler.

The spatial operator is 17 I + X tensor I + I tensor Y with integer weighted
path Laplacians. See README.md for the error bound and input definitions.
"""
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from math import isfinite, inf
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np
from flint import arb, arb_mat


_spec = spec_from_file_location('_c74ref', Path(__file__).resolve().parents[2]
                                / 'cycle74/reference/ref74.py')
_ref = module_from_spec(_spec)
_spec.loader.exec_module(_ref)
_frac, _rational = _ref._frac, _ref._rational


def _time_step(t):
    if isinstance(t, (float, np.float64)):
        if not isfinite(t):
            raise ValueError('Nonfinite time step')
        t = Fraction.from_float(float(t))
    else:
        t = _frac(t)
    p, q = t.numerator, t.denominator
    if (not Fraction(1, 1 << 40) <= t <= 1024 or p & (p - 1) or q & (q - 1)):
        raise ValueError('Expected powers of two in [2^-40,2^10]')
    return t


def _float64(a, shape):
    a = np.asarray(a)
    if a.shape != shape or a.dtype != np.float64 or not np.all(np.isfinite(a)):
        raise ValueError(f'Expected finite binary64 array of shape {shape}')
    return a


def _squared_norm(v):
    return sum(a*a for a in v).nonnegative_part()


def _relative(d, eps):
    # d = ||returned - candidate|| / ||candidate||,
    # eps >= ||candidate - true|| / ||true|| in weighted prefix norm.
    lo = (d * (1 - eps) - eps).nonnegative_part()
    hi = d * (1 + eps) + eps
    if not (lo.is_finite() and hi.is_finite()):
        raise ArithmeticError('Unresolved relative error')
    if hi.upper() > arb(float.fromhex('0x1.fffffffffffffp+1023')):
        return 0., inf
    return _ref._interval(lo)[0], _ref._interval(hi)[1]


class Oracle:
    """check(alpha,tau,c,Y,scale=1) returns an outward upper bound per prefix.

    last_interval holds the corresponding pairs of lower and upper endpoints.
    The last target is cached by exact (alpha, tau, c), with O(n N) storage.
    setup_seconds and last_seconds are elapsed times including all work.
    last_target_seconds is the portion spent building a new target, 0 on hits.
    """
    def __init__(self, w0, w1, B, bits=192):
        start = perf_counter()
        if not isinstance(bits, Integral) or bits < 192:
            raise ValueError('Use at least 192 bits')
        self.bits = int(bits)
        self.last_interval = self.last_seconds = self.last_target_seconds = None
        self.clear_cache()
        with _ref._precision(self.bits):
            x, Qx, rx, dx = _ref._path(w0, self.bits-32)
            y, Qy, ry, dy = _ref._path(w1, self.bits-32)
            self.n0, self.n1 = m, r = len(x), len(y)
            self.n = n = m*r
            self.delta = (dx+dy+dx*dy).upper()
            self.rho = (rx*(r*(1+dy)).sqrt()+ry*(m*(1+dx)).sqrt()).upper()
            self.eps = (self.delta+self.rho*(1+self.delta).sqrt()).upper()
            self._s = [17+a+b for a in x for b in y]
            if not self.eps < 1 or not all(s >= 1 for s in self._s):
                raise ArithmeticError('Unresolved spatial decomposition')
            self._x, self._yt = Qx, Qy.transpose()
            B = np.asarray(B)
            if B.shape != (n, 2) or B.dtype.kind not in 'iu':
                raise ValueError('Expected integer loads of shape (n,2)')
            a, b = B.T.tolist()
            # Shear to expose exact cancellations and any dependent columns.
            j = max(range(n), key=lambda i: abs(a[i]))
            self._q = q = Fraction(b[j], a[j]) if a[j] else Fraction(0)
            h = [q.denominator*v-q.numerator*u for u, v in zip(a,b)]
            self._nonzero = (any(a), any(h))
            cols = [arb_mat(m, r, col) for col in (a,h)]
            self._original = [M.entries() for M in cols]
            self._modal = [(Qx.transpose()*M*Qy).entries() for M in cols]
        self.setup_seconds = perf_counter()-start

    def clear_cache(self):
        self._cache = self._key = None

    def _build(self, alpha, tau, c):
        start = perf_counter()
        a = _rational(alpha)
        if alpha:
            p = ([s**a for s in self._s] if alpha != 1 else self._s)
            u, v = self._modal
        else:
            p = [arb(1)]*self.n
            u, v = self._original
        state = [arb(0)]*self.n
        total = arb(0)
        samples = []
        q = self._q
        skip = True
        for dt, (c0, c1) in zip(tau, c.tolist()):
            f0, f1 = Fraction.from_float(c0), Fraction.from_float(c1)
            l = f0 + q*f1 if self._nonzero[0] else Fraction(0)
            h = f1/q.denominator if self._nonzero[1] else Fraction(0)
            if skip and not (l or h):
                samples.append(None)
                continue
            skip = False
            t, b0, b1 = _rational(dt), _rational(dt*l), _rational(dt*h)
            state = [(z+b0*g+b1*k)/(1+t*s)
                     for z,g,k,s in zip(state,u,v,p)]
            if alpha:
                W = arb_mat(self.n0, self.n1, state)
                field = (self._x*W*self._yt).entries()
            else:
                field = state
            total = total + t*_squared_norm(field)
            if not total > 0:
                raise ArithmeticError('Unresolved nonzero target, increase precision')
            samples.append((field,total))
        self.last_target_seconds = perf_counter()-start
        return samples

    def check(self, alpha, tau, c, Y, scale=1):
        """Audit scale*Y[:,j] against y[j], starting at y[-1]=0.

        alpha and scale are integers or Fractions. tau is a nonempty vector
        of power-of-two numbers. c and Y are binary64 with shapes (N,2)
        and (n,N). Prefixes with exactly zero target require exact equality.
        Mismatches on such prefixes return +inf.
        """
        start = perf_counter()
        self.last_interval = self.last_seconds = self.last_target_seconds = None
        alpha, scale = _frac(alpha), _frac(scale)
        if not 0 <= alpha <= 1:
            raise ValueError('Expected 0 <= alpha <= 1')
        tau = tuple(_time_step(dt) for dt in tau)
        if not tau:
            raise ValueError('Expected at least one step')
        N = len(tau)
        c = _float64(c, (N,2))
        Y = _float64(Y, (self.n,N))
        key = alpha, tau, c.tobytes()
        with _ref._precision(self.bits):
            if key != self._key:
                self.clear_cache()
                self._cache = self._build(alpha, tau, c)
                self._key = key
            else:
                self.last_target_seconds = 0.
            eps = self.eps if alpha else arb(0)
            factor = _rational(scale)
            total = arb(0)
            bounds = []
            mismatch = False
            for dt, y, item in zip(tau, Y.T, self._cache):
                t = _rational(dt)
                if item is None:
                    if scale and any(y.tolist()):
                        mismatch = True
                        total = total + t*_squared_norm(arb(v)*factor for v in y.tolist())
                    bounds.append((inf,inf) if mismatch else (0.,0.))
                    continue
                field, den = item
                total = total + t*_squared_norm(arb(v)*factor - w
                                                 for v,w in zip(y.tolist(),field))
                d = (total/den).nonnegative_part().sqrt()
                bounds.append(_relative(d, eps))
        self.last_interval = np.array(bounds, dtype=np.float64)
        self.last_seconds = perf_counter()-start
        return self.last_interval[:,1].copy()

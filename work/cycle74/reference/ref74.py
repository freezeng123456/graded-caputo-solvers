"""Independent ball-arithmetic audit of a separable fractional PDE response.

See README.md for the proof and usage. Requires python-flint.
"""
from contextlib import contextmanager
from fractions import Fraction
from math import isfinite, isqrt, nextafter, inf
from numbers import Integral
from time import perf_counter

import numpy as np
from flint import acb, acb_mat, arb, arb_mat, ctx


@contextmanager
def _precision(bits):
    save = ctx.prec
    try:
        ctx.prec = bits
        yield
    finally:
        ctx.prec = save


def _candidate(w, bits):
    """Fixed-point implicit QL on a weighted path, for proposals only.

    One packed unsigned integer per column. A common offset in each lane
    handles signs. No trust in rounding, convergence, or lane separation
    enters the audit. Both residuals are checked from scratch.
    """
    n = len(w)+1
    one = 1 << bits
    scale = 2*bits
    d = [(u+v)*(1 << scale) for u,v in zip([0]+w, w+[0])]
    e = [-v*(1 << scale) for v in w]+[0]
    lane = 2*bits+12
    unit = ((1 << (lane*n))-1)//((1 << lane)-1)
    offset = 4*one
    base = offset*unit
    mask = unit*((1 << (bits+4))-1)
    q = [base+(one << (lane*j)) for j in range(n)]
    for lo in range(n-1):
        for _ in range(96):
            hi = lo
            while hi<n-1 and abs(e[hi])> (1 << (bits+44)):
                hi += 1
            if hi == lo:
                break
            # Wilkinson shift at the lower index, followed by Givens rotations.
            t = d[lo+1]-d[lo]
            r = isqrt(t*t+4*e[lo]*e[lo])
            g = d[hi]-d[lo]+2*e[lo]*e[lo]//(t+r if t>=0 else t-r)
            c = s = 1 << scale
            p = 0
            for i in range(hi-1,lo-1,-1):
                f = (s*e[i]) >> scale
                b = (c*e[i]) >> scale
                h = isqrt((f*f+g*g) << (2*scale))
                e[i+1] = h >> scale
                if not h:
                    d[i+1] -= p
                    break
                s,c = (f<<(2*scale))//h, (g<<(2*scale))//h
                g = d[i+1]-p
                r = ((d[i]-g)*s + 2*c*b) >> scale
                p = (s*r)>>scale
                d[i+1] = g+p
                g = ((c*r)>>scale)-b
                u,v = q[i]-base,q[i+1]-base
                qr,qs = c >> bits, s >> bits
                q[i] = (((base<<bits)+qr*u-qs*v)>>bits) & mask
                q[i+1] = (((base<<bits)+qs*u+qr*v)>>bits) & mask
            else:
                d[lo] -= p
                e[lo] = g
            e[hi] = 0
        else:
            raise ArithmeticError(f"Path QL iteration failed to converge {lo},{hi},{e[lo]}")
    eig = [arb((x, -scale)) for x in d]
    rowmask = (1 << (bits+4))-1
    mat = arb_mat(n,n,[arb((((col >> (lane*i)) & rowmask)-offset, -bits))
                     for i in range(n) for col in q])
    return eig, mat


def _frob(A):
    return sum(t*t for t in A.entries()).nonnegative_part().sqrt().upper()


def _path(w, bits):
    """Bound both path residuals directly with real balls."""
    w = np.asarray(w)
    if w.ndim!=1 or w.dtype.kind not in "iu" or np.any(w<=0):
        raise ValueError("Expected a 1-D vector of positive integer weights")
    w = list(map(int,w))
    eig, Q = _candidate(w,bits)
    n = len(eig)
    D = arb_mat(n,n)
    I = arb_mat(n,n)
    X = arb_mat(n,n)
    for i,(wi,v) in enumerate(zip(w+[0],eig)):
        D[i,i],I[i,i] = v,1
        X[i,i] = wi+(w[i-1] if i else 0)
        if wi:
            X[i,i+1]=X[i+1,i]=-wi
    r = _frob(X*Q-Q*D)
    delta = _frob(I-Q*Q.transpose())
    if not (delta < arb((1,-100)) and r < arb((1,-100))):
        raise ArithmeticError(f"Path spectral residual too large ({delta}, {r})")
    return eig, Q, r, delta


def _frac(x):
    if isinstance(x,Integral):
        return Fraction(int(x))
    if isinstance(x,Fraction):
        return Fraction(int(x.numerator),int(x.denominator))
    raise TypeError("Expected integer or Fraction")


def _rational(x):
    return arb(x.numerator)/x.denominator


def _complex(x):
    if isinstance(x,(Integral,Fraction)):
        return acb(_rational(_frac(x)))
    if not isinstance(x,(float,complex,np.float64,np.complex128)):
        raise TypeError("Expected complex128, binary64, integer, or Fraction")
    x = complex(x)
    if not (isfinite(x.real) and isfinite(x.imag)):
        raise ValueError("Nonfinite coefficient")
    return acb(x.real,x.imag)


def _response(Y, shape):
    Y = np.asarray(Y)
    if Y.shape != shape or Y.dtype not in (np.float64, np.complex128):
        raise ValueError(f"Expected float64 or complex128 response of shape {shape}")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Nonfinite response")
    return acb_mat(shape[0],Y.size//shape[0],Y.ravel().tolist())


def _gram(A):
    return A.conjugate().transpose()*A


def _mag2(a):
    return (a.real*a.real+a.imag*a.imag).nonnegative_part()


def _worst(H,G):
    """sqrt of largest generalized eigenvalue H c = lambda G c."""
    p,q,r = G[0,0].real,G[0,1],G[1,1].real
    if not p > 0:
        raise ArithmeticError("First target column unresolved")
    b = -q/p
    schur = r-_mag2(q)/p
    if not schur > 0:
        raise ArithmeticError("Could not certify positive definite target Gram")
    u,v,w = H[0,0].real,H[0,1],H[1,1].real
    a = u/p
    d = (w+2*(b.conjugate()*v).real+u*_mag2(b))/schur
    off2 = _mag2(v+b*u)/(p*schur)
    disc = ((a-d)*(a-d)+4*off2).nonnegative_part()
    return ((a+d+disc.sqrt())/2).nonnegative_part().sqrt()


def _interval(x):
    """Convert each endpoint, then verify both inequalities in Arb."""
    if not x.is_finite():
        raise ArithmeticError("Nonfinite enclosure")
    l,r = x.lower(),x.upper()
    low,high = max(0.,float(l)),float(r)
    if low>0 and arb(low)>l:
        low = nextafter(low,-inf)
    if arb(high)<r:
        high = nextafter(high,inf)
    if not (isfinite(high) and (low==0 or arb(low)<=l) and arb(high)>=r):
        raise ArithmeticError("Outward conversion failed")
    return low,high


class Oracle:
    """Audit A=17I+X tensor I+I tensor Y, C-order, at specified query points.

    check(alpha,z,Y,back) returns an upper bound for the worst relative
    error of Y back c against f(A) B c over all nonzero complex c.
    direction(alpha,z,v,scale,c) audits scale*v for that particular c.
    last_interval records the last outward-rounded lower and upper endpoints.
    """
    def __init__(self,w0,w1,B,bits=256):
        start = perf_counter()
        self.bits = int(bits)
        if self.bits < 224:
            raise ValueError("Use at least 224 bits")
        self._targets = {}
        self.target_seconds = {}
        self.last_interval = None
        with _precision(self.bits):
            x,Qx,rx,dx = _path(w0,self.bits-32)
            y,Qy,ry,dy = _path(w1,self.bits-32)
            self.n,self.m = n,m = len(x),len(y)
            self.N = n*m
            self.delta = (dx+dy+dx*dy).upper()
            self.rho = (rx*(m*(1+dy)).sqrt()+ry*(n*(1+dx)).sqrt()).upper()
            self._s = [a+b+17 for a in x for b in y]
            if not all(d>=1 for d in self._s):
                raise ArithmeticError("Unexpected candidate spectrum")
            self._x = acb_mat(Qx)
            self._yt = acb_mat(Qy.transpose())
            B = np.asarray(B)
            if B.shape != (self.N,2) or B.dtype.kind not in "iu":
                raise ValueError("Expected integer N by 2 loads")
            a,b = B.T.tolist()
            norm = sum(u*u for u in a)
            if not norm:
                raise ValueError("Zero source column")
            self.t = t = Fraction(sum(u*v for u,v in zip(a,b)),norm)
            h = [t.denominator*v-t.numerator*u for u,v in zip(a,b)]
            hnorm = sum(v*v for v in h)
            if not hnorm:
                raise ValueError("Source columns are linearly dependent")
            self._norms = (arb(norm).sqrt(),arb(hnorm).sqrt()/t.denominator)
            self._base = (a,b)
            self._loads = []
            for col,den in ((a,1),(h,t.denominator)):
                M = arb_mat(n,m,col)
                U = Qx.transpose()*M*Qy
                self._loads.append([v/den for v in U.entries()])
        self.setup_seconds = perf_counter()-start

    def _target(self,alpha,z):
        alpha = _frac(alpha)
        if not 0<=alpha<=1:
            raise ValueError("Expected 0<=alpha<=1")
        if not isinstance(z,(float,complex,np.float64,np.complex128,Integral)):
            raise TypeError("Expected binary64 shift")
        if isinstance(z,Integral) and int(complex(z).real)!=int(z):
            raise ValueError("Integer shift not exactly representable by binary64")
        z = complex(z)
        key = (alpha,z)
        if key in self._targets:
            return self._targets[key]
        start = perf_counter()
        a,shift = _rational(alpha),_complex(z)
        if not alpha:
            if not (1+shift).abs_lower()>0:
                raise ArithmeticError("Constant query is singular")
            # Evaluate the exact constant multiplier, bypassing paths entirely.
            t = self.t
            U = acb_mat(self.N,2,[v/(1+shift) for l,r in zip(*self._base)
                       for v in (arb(l),arb(t.denominator*r-t.numerator*l)/t.denominator)])
            ans = U,_gram(U)
            self._targets[key] = ans
            self.target_seconds[key] = perf_counter()-start
            return ans
        den = [s**a+shift for s in self._s]
        sep = min(v.abs_lower() for v in den)
        true_sep = sep-self.rho/(1-self.delta).sqrt()
        if not true_sep>0:
            raise ArithmeticError("Query shift too close to a pole")
        eta = ((self.delta+self.rho*(1+self.delta).sqrt()/sep)/true_sep).upper()
        values = [1/v for v in den]
        columns = []
        for load,norm in zip(self._loads,self._norms):
            W = acb_mat(self.n,self.m,[u*v for u,v in zip(values,load)])
            columns.append((self._x*W*self._yt).entries())
        pad = [acb(arb(0,(eta*norm).upper()),arb(0,(eta*norm).upper()))
               for norm in self._norms]
        U = acb_mat(self.N,2,[v+e for row in zip(*columns) for v,e in zip(row,pad)])
        ans = U,_gram(U)
        self._targets[key] = ans
        self.target_seconds[key] = perf_counter()-start
        return ans

    def _return(self,result):
        self.last_interval = _interval(result)
        return self.last_interval[1]

    def check(self,alpha,z,Y,back):
        self.last_interval = None
        with _precision(self.bits):
            U,G = self._target(alpha,z)
            H = _response(Y,(self.N,2))
            back = np.asarray(back,dtype=object)
            if back.shape != (2,2):
                raise ValueError("Expected a 2 by 2 back transformation")
            rows = []
            for l,r in back.tolist():
                l,r = _frac(l),_frac(r)
                rows.append([_rational(l),_rational(r-l*self.t)])
            E = H*acb_mat(rows)-U
            return self._return(_worst(_gram(E),G))

    def direction(self,alpha,z,v,scale,c):
        self.last_interval = None
        with _precision(self.bits):
            U,_ = self._target(alpha,z)
            v = np.asarray(v)
            if v.shape == (self.N,1):
                v = v[:,0]
            H = _response(v,(self.N,))
            p,q = map(_complex,c)
            T = U*acb_mat(2,1,[p+q*_rational(self.t),q])
            E = H*acb(_rational(_frac(scale)))-T
            den = _gram(T)[0,0].real
            if not den>0:
                raise ArithmeticError("Zero or unresolved mixture")
            return self._return((_gram(E)[0,0].real/den).nonnegative_part().sqrt())

    def clear_cache(self):
        self._targets.clear()

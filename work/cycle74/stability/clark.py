"""Certified boundary poles for positive binary64 interpolation sites.

poles(s,l) returns one binary64 shift per upper-half-plane pole, certified
absolute radii dy, and uniform relative transfer bounds amp.  See CLARK.md.
Only the proposals depend on numpy transcendental functions.
"""
import math
from types import SimpleNamespace
import numpy as np


def _phase_trial(x):
    # The exact phase sum is strictly increasing from 0 to k*pi/2.
    # Brackets here propose data only. The polynomial signs prove the result.
    k=x.size
    targets=np.pi*(np.arange(k//2)+0.5)
    span=k.bit_length()+2
    low=np.full(len(targets),math.log2(float(min(x)))-span)
    high=np.full(len(targets),math.log2(float(max(x)))+span)
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        for _ in range(56):
            mid=(low+high)*.5
            a=np.arctan2(np.exp2(mid)[:,None],x[None,:]).sum(axis=1)
            more=a<targets
            low=np.where(more,mid,low)
            high=np.where(more,high,mid)
        y=np.exp2((low+high)*.5)
    if not np.all(np.isfinite(y) & (y>0)):
        raise ArithmeticError('boundary pole outside proposal range')
    return y


def _scaled(s,l):
    parts=[v.as_integer_ratio() for v in s+[l]]
    d=max(b for a,b in parts)
    vals=[a*(d//b) for a,b in parts]
    return vals[:-1],vals[-1],d


def _poly(X,d,t):
    # Real and imaginary parts of prod_j(x_j+i t), with positive common scale.
    p,b=t.as_integer_ratio()
    a=max(b,d)
    h=a//d
    y=p*(a//b)
    re,im=1,0
    for v in X:
        x=v*h
        re,im=x*re-y*im,y*re+x*im
    return re,im


def _isolate(x,X,d,t,j):
    # A Newton step on the phase typically puts the proposal within one ulp.
    # Exact signs then certify an adjacent dyadic bracket.
    re,im=_poly(X,d,t)
    if re==0:
        return t,t,t
    if im:
        h=math.fsum(a/(1+a*a) for a in
                    (min(v,t)/max(v,t) for v in x))
        if h>0:
            v=t+t*((re/im)/h)
            if 0<v<math.inf and v!=t:
                t=v
                re,_=_poly(X,d,t)
                if re==0:
                    return t,t,t
    sign=1 if j%2==0 else -1
    toward=math.inf if sign*re>0 else 0.
    for _ in range(16):
        v=math.nextafter(t,toward)
        if not 0<v<math.inf:
            break
        a,_=_poly(X,d,v)
        if a==0:
            return v,v,v
        if (a>0)!=(re>0):
            return min(t,v),max(t,v),t
        t=v
    raise ArithmeticError('could not isolate a boundary pole')


def _upper(num,den):
    # Outward division, verified by integer comparison.
    a=num/den
    if not math.isfinite(a):
        raise ArithmeticError('nonfinite transfer bound')
    p,q=a.as_integer_ratio()
    if p*den<num*q:
        a=math.nextafter(a,math.inf)
        if not math.isfinite(a):
            raise ArithmeticError('bound overflows')
        p,q=a.as_integer_ratio()
        if p*den<num*q:
            raise ArithmeticError('failed outward division')
    return a


def _bound(X,L,d,lo,hi):
    a,b=lo.as_integer_ratio()
    c,e=hi.as_integer_ratio()
    scale=max(d,b,e)
    h=scale//d
    low,up=a*(scale//b),c*(scale//e)
    if not 0<low<=up:
        raise ArithmeticError('invalid root bracket')
    # Bound T_i*r_i below on the whole bracket. All floors are exact.
    # The shifts are X_j*h/scale, and r_i >= root/(scale*2**g).
    for g in (96,256,1024,2200):
        root=math.isqrt(((L*h)**2+low*low) << (2*g))
        r=sum((2*v*root)//(v*v+up*up) for v in (u*h for u in X))
        if r:
            return _upper(up-low,scale),_upper(r+(4<<g),r)
    raise ArithmeticError('pole transfer lower denominator vanished')


def poles(s,l=17):
    """Return y, dy, amp for the k/2 positive roots, in increasing order.

    The exact poles are +/- i*y_exact with |y_exact-y|<=dy. For any Re t>=0,
    lambda>=l and either sign, amp bounds
        |c_i(t)| * |lambda+t| / |lambda-i*y_exact|,
    where c_i is the exact unnormalized resolvent coefficient for that pole.
    Each conjugate member uses the same amp separately. A fractional
    extension and the rounding charges for proposing a solve are in CLARK.md.
    """
    x=np.asarray(s,dtype=np.float64)
    l=float(l)
    if (x.ndim!=1 or x.size==0 or x.size%2 or not np.all(np.isfinite(x))
            or np.min(x)<=0 or not 0<l<math.inf or np.unique(x).size!=x.size):
        raise ValueError('need even k distinct positive binary64 sites and positive l')
    arr=x.tolist()
    # Telescoping uses a common lower bound for lambda and every site.
    X,L,d=_scaled(arr,min(l,min(arr)))
    y=_phase_trial(x)
    dy=np.empty_like(y)
    amp=np.empty_like(y)
    last=0.
    for j,t in enumerate(y):
        lo,hi,y[j]=_isolate(arr,X,d,float(t),j)
        if not (last<lo<=y[j]<=hi):
            raise ArithmeticError('pole brackets overlap or are out of order')
        last=hi
        dy[j],amp[j]=_bound(X,L,d,lo,hi)
    # k/2 disjoint positive brackets plus their negatives exhaust degree k.
    return SimpleNamespace(y=y,dy=dy,amp=amp)

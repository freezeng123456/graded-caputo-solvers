"""Independent implementation checks, no held-out data, no parameter tuning."""
from decimal import Decimal as D, getcontext
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[2]/'outputs'/'FracTime'
sys.path[:0] = [str(MODULE),str(HERE.parent/'scalar')]
import scan76
from step76 import fast_bound

getcontext().prec=120
u=2.**-53
def as_decimal(x): return D.from_float(float(x))
def compare(name,t,x,l,p):
    sites=np.asarray([p],dtype=np.float64)
    h=scan76.evaluate(sites,t,x,l)[0]
    w=scan76.evaluate(sites,t,x,l,wide=True)[0]
    d=(len(t)-1).bit_length()
    M=fast_bound(t,p)/(8*u)
    # Keep every prefix, including leading zeros and incomplete trees.
    y=den=eh=ew=mh=mw=D(0)
    P=as_decimal(p)
    for ti,xi,li,hi,wi in zip(t,x,l,h,w):
        T=as_decimal(ti)
        y=(y+T*(as_decimal(xi)+as_decimal(li)))/(1+T*P)
        den+=T*y*y
        eh+=T*(as_decimal(hi)-y)**2
        ew+=T*(as_decimal(wi)-y)**2
        if den:
            mh=max(mh,eh/den)
            mw=max(mw,ew/den)
        else:
            assert eh==ew==0
    a,b=float(mh.sqrt())/u,float(mw.sqrt())/u
    print(json.dumps(dict(case=name,n=len(t),p=p, M=M,ordinary_u=a,ordinary_bound_u=(6*d+40)*M,dd_u=b,dd_bound_u=2)))
    assert a<=(6*d+40)*M and b<=2
    # Endpoints of shorter, unpadded inputs give identical prefixes.
    for k in [1,3,6,7,31,128,513,4095,4096,4097,8191,len(t)-1]:
        if 1<=k<len(t):
            assert np.array_equal(scan76.evaluate(sites,t[:k],x[:k],l[:k])[0],h[:k])
            assert np.array_equal(scan76.evaluate(sites,t[:k],x[:k],l[:k],True)[0],w[:k])

def audit(n):
    # The actual scan may update a prefix only from two adjoining intervals.
    # Store zero-based starting index, total depth, left and right depths,
    # and largest unmatched factor count per adjacent pair in its prefix.
    start=list(range(n))
    depth=[0]*n; left=[0]*n; right=[0]*n; gap=[0]*n
    def stage(i,z):
        j=i-z
        assert start[i]==j+1
        gap[i]=max(gap[j],gap[i],right[j]+2*left[i]+2)
        start[i]=start[j]; depth[i]=1+max(depth[j],depth[i])
        left[i]=1+left[j]; right[i]+=1
    d=(n-1).bit_length()
    for k in range(d):
        z=1<<k
        for i in range(2*z-1,n,2*z): stage(i,z)
    for k in reversed(range(d-1)):
        z=1<<k
        for i in range(3*z-1,n,2*z): stage(i,z)
    assert max(start)==0 and max(depth)<=2*d and max(gap)<=6*d
    return n,max(depth),max(gap)

if __name__=='__main__':
    for name in ['scan76.c','scan76.py']:
        print(name,sha256((MODULE/name).read_bytes()).hexdigest())
    sizes=sorted(set(2**k+r for k in range(14) for r in [-1,0,1] if 1<=2**k+r<=8192))
    print('structure n,depth,max unmatched (incl. both split factors)',[audit(n) for n in sizes])
    n=4096; tiny=2.**-40
    t=np.repeat([tiny,2.**-20],n)
    x=np.zeros(2*n)
    l=np.zeros_like(x)
    x[0]=(1+tiny)/2; x[1:n-1]=tiny/2; x[n-1]=-.5
    compare('denominator tie',t,x,l,1.+2.**-13)
    # Tree-adjacent cancellation at many levels, then a heavy time step.
    x[0]=(1+tiny)*.375; x[1:n-1:2]=-(2+tiny)*.375; x[2:n-1:2]=(2+tiny)*.375
    x[n-1]=-.375; l[1:n-1]=u/2
    compare('source tie',t,x,l,1.)
    t[n:]=1.
    compare('one heavy step',t[:n+1],x[:n+1],l[:n+1],1.)
    # Repeated slope underflow and near-cancellation in a non-power-of-two tree.
    t=np.resize([tiny,1024.,tiny,1.,tiny,tiny,1024.,1024.],8191)
    x=np.zeros_like(t); l=x.copy()
    x[4]=2.**-320; l[4]=2.**-1074
    x[55::257]=.75; x[56::257]=-.75
    l[55::257]=l[56::257]=1.5*u
    compare('slope and low word underflow',t,x,l,float(2**28))
    x.fill(0.); l.fill(0.)
    compare('zero',t,x,l,1.)
    # Nonoverlap at the loose admissibility limit, with maximal word values.
    x=np.array([1.]); l=np.array([2*u])
    compare('single step',np.array([tiny]),x,l,1.+2.**-13)

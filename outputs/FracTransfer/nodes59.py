"""Binary64 node proposals. Bound both scalar products at the *stored* nodes."""
import numpy as np
from scipy.special import ellipj,ellipkm1
from types import SimpleNamespace as NS

def sup(z,p,left,right=None):
    # Each interior maximum lies between consecutive roots. The derivative
    # in log coordinate of log|r| decreases strictly in each positive gap.
    z,p=tuple(map(float,z)),tuple(map(float,p))
    assert all(x>0 for x in z+p)
    def eval_ratio(x,y):
        from fractions import Fraction as F
        # integer common scale conversion (all inputs are dyadic)
        P=Q=1
        for a,b in zip(z,p):
            v=max(abs(F(x)-F(a)),abs(F(y)-F(a)))/(F(x)+F(b))
            P*=v.numerator;Q*=v.denominator
        return np.nextafter(P/Q,np.inf)
    best=max(eval_ratio(left,left),1 if right is None else eval_ratio(right,right))
    # Bisection proposes a small bracket. Independent sign checks follow.
    x=np.array(z);y=np.array(p)
    l=x[:-1].copy();h=x[1:].copy()
    def counts(t):
        return np.sum(1/(t[:,None]-x),axis=1)-np.sum(1/(t[:,None]+y),axis=1)
    for _ in range(34):
        mid=(l+h)*.5
        sign=counts(mid)>0
        l=np.where(sign,mid,l)
        h=np.where(sign,h,mid)
    # Inflation for all derivative operations, including reduction.
    for delta in [2.e-10,2.e-8,2.e-6,1.e-4]:
        a=np.maximum(l-delta*l,(l+x[:-1])*.5)
        b=np.minimum(h+delta*h,(h+x[1:])*.5)
        def passes(t,sign):
            v=t[:,None]
            sv=1/(v-x);sp=1/(v+y)
            den=np.sum(abs(sv)+sp,axis=1)
            return np.all(sign*counts(t)>1.e-12*den)
        if passes(a,1) and passes(b,-1):
            for u,v in zip(a,b):best=max(best,eval_ratio(float(u),float(v)))
            return best
    raise ArithmeticError('could not isolate product extrema')

def design(ell,upper,tol=1.5e-7):
    from operator import index
    ell,upper=index(ell),index(upper)
    assert 1<=ell<upper<=2**28
    c=upper+np.sqrt(upper*(upper-ell))
    gam=ell/(2*c-ell)
    K=ellipkm1(gam*gam)
    for k in range(3,71):
        # Evaluate by symmetry near the far endpoint.
        u=(np.arange(k)+.5)/k
        z=ellipj(K*np.minimum(u,1-u),1-gam*gam)[2]
        z=np.sort(np.where(u>.5,gam/z,z))
        if np.prod((1-z)/(1+z))**2>tol*1.05:continue
        s=c*(z-gam)/(1-z)
        x=c*(z+gam)/(1+z)
        if not (np.all((ell<=x)&(x<=upper)) and s.min()>1.e-8 and s.max()<1.e14):continue
        error=np.nextafter(sup(x,s,ell,upper)*sup(s,x,0),np.inf)
        if error<=tol:return NS(x=x,s=s,k=k,rho=error)
    raise ArithmeticError('node cap hit')

if __name__=='__main__':
    from controls59 import controls
    for u in [32769,1000000,2**27]:
        d=design(17,u)
        c=controls(d.s,d.x,[u],17)
        print(u,d.k,d.rho,d.s[[0,-1]],d.x[[0,-1]],max(np.sum(abs(c.L),axis=0)))


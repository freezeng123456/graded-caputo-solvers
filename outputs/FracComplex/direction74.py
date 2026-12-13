"""Apply a checked pair to complex directions without rounding the inverse chart."""
from complex74 import *
import direct74

def mapped(D,c):
    require(len(c)==2,'source length')
    a,b=([fast_action._q(getattr(x,part)) for x in c] for part in ['real','imag'])
    v=np.array([a,b],dtype=object)@D.T
    m=max(map(abs,v.flat))
    if not m:return np.zeros((2,2)),F(1)
    # Common exact normalization. Include the subnormal floor in the error.
    w=np.array(v/m,dtype=np.float64)
    return w,m


def apply(Y,D,c):
    w,m=mapped(D,c)
    a,b=w
    r=Y.real
    v=Y.imag
    p=(a[0]*r[:,0]-b[0]*v[:,0])+(a[1]*r[:,1]-b[1]*v[:,1])
    q=(b[0]*r[:,0]+a[0]*v[:,0])+(b[1]*r[:,1]+a[1]*v[:,1])
    require(np.isfinite(p).all() and np.isfinite(q).all(),'bad answer')
    return p+1j*q,m


def action(plan,alpha,z,c):
    return apply(query(plan,alpha,z),plan.back,c)


def separate(A,raw,l,h,rotate=False):
    if rotate:
        d=combine(A,raw,l,h)
        d.logs.clear()
    else:
        prev.contract(A,raw,l,h)
        l,h=int(l),int(h)
        g,back=prev.lattice(raw)
        si=lower(g,np.zeros(2))/PAD
        require(np.min(si)>1.e-26 and norm(g)<2.**14,'source scale')
        d=NS(g=g,si=si,eta=np.zeros(2),s0=si*(l/h)/PAD,back=back,l=l,h=h)
    d.A=A
    return d


def individual(d,z):
    p=direct74.solve(d.A,d.g,z,d.l)
    # Lower distance bounds for the exact target, holding for all complex mixtures.
    r=abs(float(z.imag))
    w=float(z.real)
    lo=np.sqrt((d.l+w)*(d.l+w)+r*r)
    hi=np.sqrt((d.h+w)*(d.h+w)+r*r)
    sig=np.maximum(d.s0/lo,d.si/hi)/PAD
    e=p.err+d.eta/lo+32*U*(norm(p.Y.real,axis=0)+norm(p.Y.imag,axis=0))+TINY
    b=charge(e,sig)
    require(b<=TOL,'unsupported separate response')
    return p.Y,b,p


"""Small consistency checks for WAVE.md. Run with work/venv/bin/python."""
from fractions import Fraction as F
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.optimize import brentq


def phase_grid(h):
    n = len(h)
    def phase(w):
        return 2*np.sum(np.arctan(h*w))
    w = np.array([brentq(lambda z: phase(z)-(i+0.5)*np.pi,
                          0, 2*n/np.min(h), xtol=1.e-17)
                  for i in range(n)])
    d = np.sum(2*h[None,:]/(1+(w[:,None]*h[None,:])**2), axis=1)
    return w,d


def orthotable(h):
    w,d = phase_grid(h)
    phi = np.cumsum(2*np.arctan(w[:,None]*h[None,:]), axis=1)
    V = np.cos(phi)
    U = np.sin(phi)
    q = .5*(V+np.column_stack([np.ones(len(w)),V[:,:-1]]))
    r = .5*(U+np.column_stack([np.zeros(len(w)),U[:,:-1]]))
    weights = np.sqrt(4*h[None,:]/d[:,None])
    err = lambda Z: np.linalg.norm((weights*Z)@(weights*Z).T-np.eye(len(w)), ord=2)
    return w,d,q,err(q),err(r)


def obstruction(h):
    w,d,q,eq,er = orthotable(h)
    n = len(h)
    c = (-1.)**np.arange(n)/h
    V = np.zeros_like(w)
    U = V.copy()
    B = 1/np.sqrt(d)
    qm,rm=[],[]
    norm = 0.
    for a,b in zip(h,c):
        m = (U+a*V+a*a*b*B)/(1+(w*a)**2)
        v = (m-U)/a
        qm.append(2*np.sqrt(a)*v)
        rm.append(2*np.sqrt(a)*w*m)
        U,V = 2*m-U,2*v-V
        norm += 2*a*np.sum((w*U)**2+V**2)
    e = lambda Z: np.linalg.norm(np.array(Z).T@np.array(Z)-np.eye(n),ord=2)
    C = .5*(1+np.max(h[1:]/h[:-1]))
    slack = 1.e-12*4*C*2*np.sum(h)*np.sum(1/d)
    print('n %d, ω band [%.9g, %.9g], trigonometric orthogonality %.3g %.3g'
          %(n,w.min(),w.max(),eq,er))
    print('direct CN orthogonality %.3g %.3g, dimension slack %.3g (actual norm %.3g)'
          %(e(qm),e(rm),slack,1.e-12*C*norm))
    assert max(e(qm),e(rm),eq,er)<1.e-11 and slack<1
    assert np.linalg.norm(np.array(qm).T-q*np.sqrt(4*h[None,:]/d[:,None]))<1.e-11


def multiply(c,eta):
    """Exact Chebyshev coefficients of (1+eta*x) c(x)."""
    out=list(c)+[F(0)]
    for k,x in enumerate(c):
        out[abs(k-1)] += eta*x/2
        out[k+1] += eta*x/2
    return out


def propose_group(h,eps):
    halfstep=(F(float(h[0]))+F(float(h[-1])))/2
    eta=[(F(float(t))**2-halfstep**2)/(F(float(t))**2+halfstep**2) for t in h]
    ef = np.array(list(map(float,eta)))
    for degree in range(64):
        H = cheb.chebinterpolate(lambda y: 1/np.prod(1+y[:,None]*ef,axis=1),degree)
        prod = list(map(lambda x:F(float(x)),H))
        for e in eta:
            prod = multiply(prod,e)
        prod[0] -= 1
        err = sum(abs(x) for x in prod)
        if err<=eps:
            return float(halfstep),len(h)+degree,H,ef,err
    raise RuntimeError("unsupported correction")


def correction(h,ng):
    groups=[propose_group(g,F(1,2**22*ng)) for g in np.array_split(np.sort(h),ng)]
    bound=F(1)
    hh=[]
    for t,n,H,ef,err in groups:
        bound *= 1+err
        hh += [t]*n
    def factor(x):
        R = np.ones_like(x)
        for t,n,H,ef,err in groups:
            y = (x*t*t-1)/(x*t*t+1)
            R *= cheb.chebval(y,H) * np.prod(1+y[:,None]*ef,axis=1)
        return R
    bound -= 1
    assert bound < F(1,4000000)
    print('%d groups, degrees'%ng,[len(H)-1 for t,n,H,ef,err in groups],
          'total %d, exact coefficient bound %.10g'%(len(hh),float(bound)))
    return np.array(hh),factor,float(bound)


def pde(rng,n):
    # Dirichlet graph, edge weights with six orders of magnitude of variation.
    D=sparse.diags([np.ones(n),-np.ones(n)],[0,-1],shape=(n+1,n))
    X=sparse.vstack([sparse.kron(sparse.eye(n),D),sparse.kron(D,sparse.eye(n))])
    return (X.T@sparse.diags(10.**rng.uniform(-3,3,size=X.shape[0]))@X+
            .001*sparse.eye(n*n)).tocsc()


def response_table(A,B,h,factor):
    w,d,q,eq,er=orthotable(h)
    print('fictitious orthogonality %.3g %.3g'%(eq,er))
    v=B.copy()
    u=0*B
    rows=[]
    prev=None
    for a in h:
        if a!=prev:
            lu=splu(sparse.eye(len(B),format='csc')+a*a*A)
            prev=a
        m=lu.solve(u+a*v)
        b=(m-u)/a
        rows.append(b)
        u,v=2*m-u,2*b-v
    coeff = (4*h[None,:]/d[:,None])*q*factor(w*w)[:,None]
    W=np.einsum('ik,ksb->sib',coeff,np.array(rows))
    return w*w,W


def scalar_filters(x,c,h):
    v=np.zeros((len(x),c.shape[1]))
    u=v.copy()
    U,V=[],[]
    for a,b in zip(h,c):
        m=(u+a*v+a*a*b[None,:])/(1+a*a*x[:,None])
        r=(m-u)/a
        u,v=2*m-u,2*r-v
        U.append(u)
        V.append(v)
    return np.array(U),np.array(V)


def direct(A,B,c,h):
    v=np.zeros(len(B))
    u=v.copy()
    U,V=[],[]
    for a,b in zip(h,c):
        lu=splu(sparse.eye(len(B),format='csc')+a*a*A)
        m=lu.solve(u+a*v+a*a*(B@b))
        r=(m-u)/a
        u,v=2*m-u,2*r-v
        U.append(u)
        V.append(v)
    return np.array(U),np.array(V)


def test(A,B,h,c,ng):
    hh,factor,bound=correction(h,ng)
    x,W=response_table(A,B,hh,factor)
    U,V=scalar_filters(x,c,h)
    uhat,vhat=[np.einsum('sib,nib->ns',W,t) for t in [U,V]]
    u,v=direct(A,B,c,h)
    def energy(a,b):
        return np.cumsum(h*np.sum(a*(A@a.T).T+b*b,axis=1))
    def rel(a,b):
        return np.sqrt(np.max(energy(a,b)/energy(u,v)))
    err=rel(uhat-u,vhat-v)
    eig,Q=np.linalg.eigh(A.toarray())
    FQ=Q*factor(eig)[None,:]
    defect=rel(uhat-(u@Q)@FQ.T,vhat-(v@Q)@FQ.T)
    print('max prefix rel %.4g, spectral multiplier discrepancy %.4g, spectral gain %.4g'
          %(err,defect,np.max(np.abs(factor(eig)-1))))
    assert err<=bound+1.e-10 and defect<=1.e-10


if __name__=='__main__':
    rng=np.random.default_rng(761320)
    h=rng.permutation(np.arange(64.,128.)/128)
    obstruction(h)
    A=pde(rng,13)
    B=rng.standard_normal((A.shape[0],2))
    c=rng.standard_normal((len(h),2))
    print('PDE shape',A.shape,'load rank',B.shape[1],'distinct physical steps',len(h))
    test(A,B,h,c,1)
    test(A,B,h,c,3)

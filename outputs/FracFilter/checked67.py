"""Propose a factorization freely, then check its stored binary64 factors."""
from verify67 import *
import online67


def mr(A,L,d):
    D=[L]
    theta=[]
    for _ in range(d):
        X=D[-1]
        Y=A@X
        t=np.sum(Y*Y)/np.sum(X*Y)
        D.append(X-Y/t)
        theta.append(t)
    return np.array(D),np.array(theta)


def propose(A,B,V,depth,svd=False):
    T=V.T@(A@V)
    T=.5*(T+T.T)
    L0=A@V-V@T
    if svd:
        L,s,h=la.svd(L0,full_matrices=False)
        L,H=L[:,:2],s[:2,None]*h[:2]
    else:
        idx=la.qr(L0,mode='r',pivoting=True,check_finite=False)[1]
        L=la.qr(L0[:,idx[:2]],mode='economic',check_finite=False)[0]
        H=L.T@L0
    lam,O=la.eigh(T)
    S=np.asfortranarray(V@O)
    C=S.T@B
    H=H@O
    D,theta=mr(A,L,depth)
    return NS(S=S,C=C,H=H,D=D,lam=lam,theta=theta)


def certify(A,B,lo,hi,z,loss=1.03):
    g=verify_space(A,B,lo,hi,z,loss=loss)
    plan=online67.prepare(z.lam,z.theta)
    g.online=total(z,g,plan.err,plan.base_err)
    g.total=max((g.spatial+g.online)*PAD,2.**-31)
    require(np.isfinite(g.total),'nonfinite certificate')
    return g,plan


def pack(z,B,g,plan):
    require(g.total<=TOL,'certificate above tolerance')
    space=np.asfortranarray(np.column_stack([z.S,*z.D[:-1]])) if len(z.theta) else z.S
    obj=NS(space=space,H=z.H,C=z.C,theta=z.theta,plan=plan,B=B,proof=g)
    obj.stored=plan.nbytes+sum(x.nbytes for x in [space,z.H,z.C,z.theta,B])
    return obj


def query(d,alpha,q):
    if not (0<=alpha<=1 and q>=0):raise ValueError("invalid query")
    if q>2**60:
        return d.B.copy(),F(1)/(1+F(q))
    w=online67.weights(d.plan,alpha,q)
    reduced=w[:,0,None]*d.C
    if len(d.theta):
        coeff=d.H@(w[:,1:].T[:,:,None]*d.C)
        reduced=np.vstack((reduced,-(coeff/d.theta[:,None,None]).reshape(-1,2)))
    return d.space@reduced,F(1)


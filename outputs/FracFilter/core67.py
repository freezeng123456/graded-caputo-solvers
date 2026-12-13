"""Terminal polynomial residual correction for a family of fractional actions.

Theorems concern exact arithmetic. All floating estimates here are diagnostic.
"""
import sys
from pathlib import Path
from time import process_time
from types import SimpleNamespace as NS
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spl

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'FracNet'))
from net65 import phase_grid


def global_mr(A,L,d):
    """Frobenius harmonic Ritz nodes and residue blocks of a common correction.
    The shifted equations are tested against A times the trial space.
    """
    n,p=L.shape
    if d==0:
        empty=np.zeros((0,n,p))
        return np.zeros(0),empty,empty
    Q=np.empty((d,n,p))
    AQ=np.empty_like(Q)
    X=L
    for j in range(d):
        norm=la.norm(X)
        if not norm>0: raise ArithmeticError("empty residual direction")
        Q[j]=X/norm
        AQ[j]=A@Q[j]
        if j+1<d:
            X=AQ[j].copy().reshape(-1)
            basis=Q[:j+1].reshape(j+1,-1)
            for _ in range(2):X-=(basis@X)@basis
            if la.norm(X)<1.e-12*la.norm(AQ[j]): raise ArithmeticError("short Krylov recurrence")
            X=X.reshape(n,p)
    W=AQ.reshape(d,-1)
    M=W@Q.reshape(d,-1).T
    eig,O=la.eigh(W@W.T,(M+M.T)/2,check_finite=False)
    if eig[0]<=0: raise ArithmeticError("bad harmonic Ritz values")
    Z=O*(O.T@(W@L.ravel()))
    D=(Z.T@Q.reshape(d,-1)).reshape(d,n,p)
    AD=(Z.T@W).reshape(d,n,p)
    return eig,D,AD


def small_filter(A,L,d,recompute=False):
    theta,D,AD=global_mr(A,L,d)
    if recompute and d:
        for j in range(d):AD[j]=A@D[j]
    K=np.concatenate([L-D.sum(axis=0),*[v*X-Y for v,X,Y in zip(theta,D,AD)]],axis=1)
    p=L.shape[1]
    qr=la.qr(K,mode='economic',check_finite=False)[1]
    # At each q the remaining defect has p columns, up to an isometry.
    h=qr.reshape(len(qr),len(theta)+1,p).transpose(1,0,2).copy()
    return NS(theta=theta,D=D,h=h)


def ratio(lam,C,H,lo,hfilter,t):
    """Residual relative to (lo+t) times the Galerkin solution."""
    p=C.shape[1]
    Z=C[None,:,:]/(lam[None,:,None]+t[:,None,None])
    Q=np.linalg.qr(Z,mode='reduced')[0]
    rhs=H@Q
    base=np.linalg.svd(rhs,compute_uv=False)[:,0]/(lo+t)
    if len(hfilter.theta):
        h=hfilter.h
        S=h[0]+((1/(t[:,None]+hfilter.theta))@h[1:].reshape(len(h)-1,-1)).reshape(len(t),len(h[0]),p)
        corrected=np.linalg.svd(S@rhs,compute_uv=False)[:,0]/(lo+t)
    else:corrected=base
    return corrected,base


def assess(X,H,C,lo,hi,filt,leak=0.,loss=1.06,grid=None):
    lam,O=la.eigh(X,check_finite=False)
    if lam[0]<=0: raise ArithmeticError("nonpositive compression")
    c=O.T@C
    h=H@O
    if grid is None:
        # Include the extra pole at lo and each correction node.
        q,infl=phase_grid(np.r_[lam,lo,filt.theta],lo,hi,loss)
        q=np.r_[0.,q]
    else:
        q=grid
        infl=1.
    new,base=ratio(lam,c,h,lo,filt,q)
    amp=np.sqrt(1+np.log(lam[-1]/lam[0])/np.pi**2)
    a=(infl*new.max()+leak)*amp
    b=(infl*base.max()+leak)*amp
    total=a/(1-b) if b<1. else float('inf')
    return NS(lam=lam,O=O,C=c,H=h,info=dict(total=total,den_loss=b,
              numerator=a,nodes=len(q),inflate=infl,worst=q[new.argmax()],leak=leak,amp=amp))


def project(A,V,B,lo,hi,depth=4,loss=1.06):
    p=B.shape[1]
    AV=A@V
    T=V.T@AV
    T=(T+T.T)*.5
    R=AV-V@T
    piv=la.qr(R,pivoting=True,mode='r',check_finite=False)[1]
    L=la.qr(R[:,piv[:p]],mode='economic',check_finite=False)[0]
    H=L.T@R
    leak=la.norm(R-L@H)/lo
    F=small_filter(A,L,depth,recompute=True)
    d=assess(T,H,V.T@B,lo,hi,F,leak,loss)
    d.V=V
    d.D=F.D
    d.theta=F.theta
    return d


def assemble(d):
    # Keep the correction in the input basis. For a fixed source block
    # count the output requires one multiplication with the full space.
    p=d.C.shape[1]
    d.space=np.asfortranarray(np.column_stack([d.V,*d.D]))
    d.payload=sum(x.nbytes for x in (d.space,d.lam,d.O,d.H,d.theta,d.C))
    del d.V,d.D
    if len(d.theta):
        d.lograt=np.log1p((d.lam[None,:]-d.theta[:,None])/d.theta[:,None])
        # Avoid log1p near -1 for very disparate arguments.
        far=d.lam[None,:]<.25*d.theta[:,None]
        d.lograt[far]=np.log((d.lam[None,:]/d.theta[:,None])[far])
        d.delta=d.lam[None,:]-d.theta[:,None]
        d.payload+=d.delta.nbytes+d.lograt.nbytes
    return d


def query(d,alpha,p):
    """Two-point divided differences, including coincident nodes."""
    if not (0<=alpha<=1 and p>=0):raise ValueError("nonnegative shift and 0<=alpha<=1")
    fl=1/(d.lam**alpha+p)
    y=d.O@(fl[:,None]*d.C)
    if len(d.theta):
        power=d.theta**alpha
        with np.errstate(invalid='ignore'):
            quotient=np.expm1(alpha*d.lograt)/d.delta
        quotient=np.where(d.delta==0,alpha/d.theta[:,None],quotient)
        # (f(lam)-f(theta))/(lam-theta)
        dd=-(power/(power+p))[:,None]*quotient*fl
        terms=(dd[:,None,:]*d.H)@d.C
        y=np.vstack((y,terms.reshape(-1,d.C.shape[1])))
    return d.space@y


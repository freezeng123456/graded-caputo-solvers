"""Sharp pole-only amplification. Clarabel proposals, ball-checked inequalities."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]/'work'
for p in (LAB/'cycle77'/'deps',LAB/'cycle63'/'deps',ROOT.parent/'FracGrouped'):
    sys.path.insert(0,str(p))
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
import clarabel as cl
from flint import ctx,arb,arb_mat,fmpq
from fractions import Fraction as F
from types import SimpleNamespace as NS
from time import process_time as cpu
from functools import lru_cache
ctx.prec=180


def scalar(x):
    e=F(x)
    return arb(fmpq(int(e.numerator),int(e.denominator)))


def eye(n):
    return arb_mat(np.eye(n,dtype=int).tolist())


def zero(n):
    return arb_mat(n,n)


def floats(M):
    return np.array(M.tolist(),dtype=float)


def mid(M):
    return arb_mat([[a.mid() for a in row] for row in M.tolist()])


def checked_pd(M):
    """Check a symmetric real ball matrix using LDL^T on lower triangle."""
    A=M.tolist()
    for k in range(len(A)):
        if not A[k][k]>0:return False
        for i in range(k+1,len(A)):
            v=A[i][k]/A[k][k]
            for j in range(k+1,i+1):
                A[i][j]=A[i][j]-v*A[j][k]
    return True


def repair(M):
    # Signed smallest isotropic slack, nonnegative only. Candidate is independently checked.
    n=M.nrows()
    A=floats(M)
    if not np.isfinite(A).all():raise ArithmeticError('nonfinite')
    s=max(1.,np.max(abs(A)))
    d=max(0.,-la.eigvalsh(A)[0]+2.e-14*s)
    for it in range(35):
        if checked_pd(M+eye(n)*arb(float(d))):return arb(float(d))
        d=max(1.e-14*s,d*2.)
    raise ArithmeticError('unresolved positive definiteness')


def largest(M):
    n=M.nrows()
    A=floats(M)
    u=float(la.eigvalsh(A)[-1])
    pad=5.e-15*max(1.,abs(u))
    for it in range(36):
        z=arb(u+pad)
        if checked_pd(eye(n)*z-M):return z
        pad*=2
    raise ArithmeticError('unresolved largest value')


def lower(M):
    A=floats(M)
    v=arb_mat(la.eigh(A)[1][:,[-1]].tolist())
    return (v.transpose()*M*v)[0,0]/(v.transpose()*v)[0,0]


def cayley(D,p):
    P=eye(D.nrows())*p
    return (D+P).solve(D-P)


def product(C):
    B=eye(C[0].nrows())
    for y in C:B=y*B
    return B


def trace(M):return sum(M[i,i] for i in range(M.nrows()))


@lru_cache(None)
def mapping(n):
    col,row=np.tril_indices(n)
    scale=np.where(row==col,1.,np.sqrt(2.))
    E=np.zeros((len(row),n,n))
    j=np.arange(len(row))
    E[j,row,col]=1./scale
    E[j,col,row]=1./scale
    return NS(row=row,col=col,s=scale,E=E,r=len(row))


def propose(C):
    t=cpu()
    n=C[0].nrows()
    k=len(C)
    S=mapping(n)
    r=S.r
    variables=1+r*(k-1)
    I=np.eye(n)
    cones=[]
    mats=[]
    rhs=[]
    def vec(X):return X[...,S.row,S.col]*S.s
    for j,block in enumerate(C):
        for T in (I,floats(block)):
            L=sp.lil_matrix((r,variables))
            if not j:L[:,0]=-vec(I)[:,None]
            else:L[:,1+(j-1)*r:1+j*r]=-np.eye(r)
            if j+1==k:b=-vec(T.T@T)
            else:
                L[:,1+j*r:1+(j+1)*r]=vec(T.T@S.E@T).T
                b=np.zeros(r)
            cones.append(cl.PSDTriangleConeT(n))
            mats.append(L.tocsc())
            rhs.append(b)
    P=sp.csc_matrix((variables,variables))
    c=np.zeros(variables)
    c[0]=1.
    settings=cl.DefaultSettings()
    settings.verbose=False
    settings.max_iter=120
    settings.max_threads=1
    settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1.e-10
    model=cl.DefaultSolver(P,c,sp.vstack(mats,format='csc'),np.concatenate(rhs),cones,settings)
    result=model.solve()
    def matrices(flat):
        out=[]
        for a in np.asarray(flat).reshape(-1,r):
            V=np.zeros((n,n))
            V[S.row,S.col]=a/S.s
            V[S.col,S.row]=a/S.s
            out.append(arb_mat(V.tolist()))
        return out
    status=str(result.status)
    if not np.isfinite(result.x).all():raise ArithmeticError(status)
    dual=matrices(result.z)
    return NS(H=matrices(result.x[1:])+[eye(n)],Z=dual[1::2],X=dual[0]+dual[1],
              status=status,proposal=result.x[0],optimization=cpu()-t)


def upper_max(a,b):
    return (a+b+abs(a-b))/2


def enclose(C,out):
    # No feasibility or convergence hypothesis about the proposal.
    t=cpu()
    n=C[0].nrows()
    I=eye(n)
    # Backwards repair each upper metric. There is no need to repair the last.
    H=I
    for j in range(len(C)-1,0,-1):
        A=out.H[j-1]
        correction=upper_max(repair(A-H),repair(A-C[j].transpose()*H*C[j]))
        H=A+I*correction
    upper=upper_max(largest(H),largest(C[0].transpose()*H*C[0]))
    # Restore the primal equalities exactly. Inflating X_0 by identity propagates unchanged.
    X=out.X
    shift=arb(0)
    for T,Z in zip(C,out.Z):
        Z=Z+I*repair(Z)
        shift=upper_max(shift,repair(X-Z))
        X=X+T*Z*T.transpose()-Z
    ratio=(trace(X)+n*shift)/(trace(out.X)+n*shift)
    if not ratio>0 or not upper>0:raise ArithmeticError('objective')
    return NS(low=ratio.sqrt(),high=upper.sqrt(),check=cpu()-t,**vars(out))


def solve(D,ps):
    C=[cayley(D,p) for p in ps]
    return enclose(C,propose(C))


if __name__=='__main__':
    D=arb_mat([[4,16],[0,8]])
    for p in [[1],[2],[1,2],[2,1]]:
        r=solve(D,list(map(arb,p)))
        print(p,r.status,r.proposal,r.low,r.high)


"""A posteriori tests via shared shifted data and a positive rational denominator."""
import sys,time,math
from pathlib import Path
from types import SimpleNamespace as NS
from fractions import Fraction as F
import numpy as np
from scipy import linalg
from nodes59 import design
from controls59 import controls
import refine59,weights59
ROOT=Path(__file__).resolve().parent
U=2.**-53
PAD=1.00000001
EPS=1.e-6
clock=time.process_time_ns

def lattice(B):
    """Exact change of the two generator columns. Avoid Gram cancellation."""
    assert B.dtype==np.int64 and B.ndim==2 and B.shape[1]==2
    a,b=B.T.tolist()
    W=np.eye(2,dtype=object)
    for _ in range(180):
        aa=sum(j*j for j in a);bb=sum(j*j for j in b)
        if not aa or not bb:raise ValueError('dependent source pair')
        if aa>bb:
            a,b=b,a
            W=W[:,::-1].copy()
            continue
        ratio=round(F(sum(x*y for x,y in zip(a,b)),aa))
        if not ratio:break
        b=[y-ratio*x for x,y in zip(a,b)]
        W[:,1]-=ratio*W[:,0]
    else:raise ArithmeticError('integer reduction')
    Z=[]
    for i,z in enumerate([a,b]):
        d=max(map(abs,z)).bit_length()
        assert d<=53
        Z.append(np.array(z,float)*2.**-d)
        W[:,i]=[F(v,1<<d) for v in W[:,i]]
    a,b,c,d=W.flat
    back=np.array([[d,-b],[-c,a]],dtype=object)/(a*d-b*c)
    return np.asfortranarray(np.array(Z).T),back

def norm(X):
    return np.sqrt(np.sum(X*X,axis=0))

def lower(X,delta):
    # Column distances to the other column for exact X+perturbation.
    n=norm(X)
    ip=abs(np.sum(X[:,0]*X[:,1]))
    cor=(ip/np.prod(n)+5.e-10)*PAD
    if cor>=1:raise ArithmeticError('nearly singular response')
    sep=n*np.sqrt(1-cor*cor)/PAD
    factor=1-PAD*np.sum(delta/sep)
    if factor<=0:raise ArithmeticError('weak response lower bound')
    return sep*factor/PAD

def bank(A,B,ell,upper,tol=1.6e-7):
    n=len(B)
    assert B.shape==(n,2) and n<=2**18 and 1<=ell<=upper<=2**28
    d=design(ell,upper,tol)
    r=[refine59.solve(A,B,s,ell) for s in d.s]
    Y=np.stack([z.Y for z in r],axis=2)
    Y=[np.asfortranarray(x) for x in Y.transpose(1,0,2)]
    err=np.stack([z.err for z in r],axis=1)
    H=np.column_stack([x[:,0] for x in Y])
    d0=lower(H,err[:,0])*ell/(ell+d.s[0])/PAD
    db=lower(B,np.zeros(2))
    stats={key:sum(getattr(v,key) for v in r) for key in
           ('nfactor','nsolve','factor_ns','solve_ns','correction_ns','cert_ns')}
    stats['max_fill']=max(v.nnz_factor for v in r)
    return NS(A=A,B=B,ell=ell,upper=upper,x=d.x,s=d.s,rho=d.rho,k=d.k,Y=Y,
              err=err,d0=d0,db=db,yn=np.array([norm(y) for y in Y]),stats=stats)

def test(b,V=None,theta=None,C=None,cols=(0,1),careful=True):
    # Promote one extra denominator factor (upper + t), to transport the
    # high-shift norm lower bound using the identical convex weights.
    trial=V is not None
    r=len(theta) if trial else 0
    h=controls(b.s,b.x,([*theta,b.upper] if trial else [b.upper]),b.ell)
    w=np.maximum(0,h.K[-1]-h.Ke[-1])
    L=abs(h.L)+h.Le
    both=[]; stats=[]
    if trial:
        vn=norm(V);K=abs(h.K[:-1])+h.Ke[:-1]
    for col,i in enumerate(cols):
        # Bound in the actual physical space, one column at a time.
        solve=b.err[i]@L
        if trial:
            R=C[:,col,None]*h.K[:-1]
            diff=b.Y[i]@h.L-V@R
            observed=norm(diff)
            wr=vn*abs(C[:,col])
            calc=b.yn[i]@(h.Le+(b.k+3)*U*L)+wr@(h.Ke[:-1]+(r+4)*U*K)
            # 52 ulps for scalar powers, divisions and evaluation, plus lift.
            online=(r+500)*U*(wr@K)
        else:
            observed=np.zeros_like(w)
            calc=0.
            online=b.yn[i]@((b.k+6)*U*L+2.**-79)
        charges=np.stack([solve,observed,np.broadcast_to(calc,w.shape),online])
        e=charges.sum(axis=0)*PAD+1.e-90
        # For each column choose a convex combination of two lower bounds.
        weights=np.linspace(0,1,65)
        D=(1-weights[:,None])*b.d0[i]+weights[:,None]*b.db[i]*w
        ratios=e[None,:]/D
        j=np.argmin(np.max(ratios,axis=1))
        idx=np.argmax(ratios[j])
        stats.append((float(weights[j]),int(idx),*(charges[:,idx]/D[j,idx])))
        both.append(np.max(ratios[j])*PAD)
    return NS(error=np.array(both),upper=(b.rho+sum(both))*PAD,stats=stats)

def train(n=31,contrast=1):
    sys.path.insert(0,str(ROOT.parent/'FracBank'))
    from problem53 import problem,csr
    b=problem(n,'smooth')
    A=csr(b)
    if contrast!=1:
        # Public training case, distinct from sealed operators.
        coo=A.tocoo()
        from scipy.sparse import coo_matrix,diags
        i,j=coo.row,coo.col
        keep=(i<j)&((i//n)<n//2)
        i,j=i[keep],j[keep]
        w=np.full_like(i,(n+1)**2*(contrast-1),dtype=np.float64)
        S=coo_matrix((w,(i,j)),shape=A.shape).tocsr()
        S=S+S.T
        A=(A+diags(S@np.ones(A.shape[0]))-S).tocsr()
    B=np.column_stack([b.b,problem(n,'rough').b])
    return A,B,17,int(max(abs(A)@np.ones(A.shape[0])))

def ritz(A,B,W,ell,u):
    G=W.T@(A@W)
    theta,Q=linalg.eigh((G+G.T)*.5,driver='evd')
    V=W@Q
    return V,np.clip(theta,ell,u),V.T@B

def show(n,k):
    A,src,ell,u=train(n,k)
    B,_=lattice(src)
    b=bank(A,B,ell,u)
    print('bank',u,b.k,b.rho,b.d0,b.db,test(b).upper,test(b).stats,flush=True)
    for sel in [(0,1),(0,),(1,)]:
        Y=np.column_stack([b.Y[i] for i in sel])
        W,S,_=linalg.svd(Y/norm(Y),full_matrices=False)
        for f in [.65,.85,1]:
            m=round(W.shape[1]*f)
            V,t,C=ritz(A,B[:,sel],W[:,:m],ell,u)
            z=test(b,V,t,C,sel)
            print(sel,m,z.upper,'/'.join(f'{x:.2g}' for x in z.stats[0]),flush=True)
if __name__=='__main__':
    refine59.prepare()
    for n,k in [(15,1),(31,256)]:show(n,k)


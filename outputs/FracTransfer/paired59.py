"""Compare interpolants at the solve sites, including errors of both interpolations."""
import numpy as np
from sketch59 import U,PAD,controls,NS,norm

def establish(b):
    # Sampled first pole in b.s provides an A-inverse norm lower bound.
    # Avoid division by zero if u is enormous by retaining convex anchors.
    b.proof=controls(b.s,b.x,[b.upper],b.ell)
    h=b.proof
    w=np.maximum(0,h.K[-1]-h.Ke[-1])
    weights=np.linspace(0.,1.,65)
    b.D=(1-weights[:,None])*b.d0[:,None,None]+weights[:,None]*b.db[:,None,None]*w
    return b

def check(b,V,theta,C,cols=(0,1)):
    r=len(theta);n=len(V)
    assert len(b.B)==n and V.shape==(n,r) and C.shape==(r,len(cols))
    assert np.all((b.ell<=theta)&(theta<=b.upper))
    h=b.proof
    # Direct check on the product matrix V. No Ritz orthogonality assumption.
    vn=norm(V)
    g=V.T@V
    epsg=(abs(g-np.eye(r))+(n+5)*U*np.outer(vn,vn)).sum(axis=1).max()*PAD
    if epsg>.01:raise ArithmeticError('no verified near-isometry')
    cond=np.sqrt((1+epsg)/(1-epsg))*PAD
    L=abs(h.L)+h.Le
    K=(b.s+b.ell)/(theta[:,None]+b.s)
    both=[];stats=[]
    # Pointwise uniform kernel relative errors for A and theta are b.rho.
    for cc,i in enumerate(cols):
        R=C[:,cc,None]*K
        delta=b.Y[i]-V@R
        # Nominal signed errors at the training shifts. All accuracy is
        # verified from the spectral data rather than relying on AV here.
        tiny=2.**-340
        cert=b.err[i]+(r+8)*U*(vn@abs(R))+3*U*norm(delta)+tiny
        # Error in the missing snapshot coefficients of the interpolant.
        observed=norm(delta@h.L)
        rounding=norm(delta)@(h.Le+(b.k+3)*U*L)+tiny
        # Sums are exact rational in theory. Account for rounding in actual
        # spectral action by charging eta ||Zc|| uniformly, outside anchors.
        per=cert@L+observed+rounding
        D=b.D[i]
        ratios=per[None,:]/D
        j=np.argmin(np.max(ratios,axis=1));idx=np.argmax(ratios[j])
        both.append(np.max(ratios[j])*PAD)
        stats.append((j,idx,*[(v[idx]/D[j,idx]) for v in (cert@L,observed,rounding)]))
    # simultaneous over combinations for this sub-block. For single columns
    # use a physical lower bound on each combination in the outer sum.
    raw=(b.rho*(1+cond)+sum(both))/(1-cond*b.rho)
    return NS(e=both,raw=raw,cond=cond,stats=stats)

if __name__=='__main__':
    from sketch59 import train,lattice,bank,ritz,linalg
    for n,k in [(15,1),(31,256)]:
        A,src,ell,u=train(n,k)
        B,_=lattice(src)
        b=establish(bank(A,B,ell,u))
        for sel in [(0,1),(0,),(1,)]:
            Y=np.column_stack([b.Y[i] for i in sel])
            W,S,_=linalg.svd(Y/norm(Y),full_matrices=False)
            for f in [.78,.9,1]:
                m=round(W.shape[1]*f)
                V,t,C=ritz(A,B[:,sel],W[:,:m],ell,u)
                z=check(b,V,t,C,sel)
                print(n,sel,m,'%.3g'%z.raw,'/'.join(f'{x:.2g}' for x in z.stats[0]),flush=True)


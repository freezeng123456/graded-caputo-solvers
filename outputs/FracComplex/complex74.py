"""Verified proposals for a right-half-plane fractional block response."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from fractions import Fraction as F
from time import process_time as cpu
import numpy as np
import scipy.linalg as la
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]/'work'/'cycle74'
for p in [HERE.parent/'FracAngles',LAB/'direct',LAB/'stability']:sys.path.insert(0,str(p))
import stage70 as prev
from nodes59 import sup,ellipj,ellipkm1
from verify67 import require,norm,U,TOL
import refine59,fast_action
from solver59 import roots,lower

PAD=1.0000005
TINY=1.e-88
SCHUR=1.

def sites(l,h,budget=7.5e-7,clark=False):
    r=l/h
    K=ellipkm1(r*r)
    for k in range(4,82,2):
        a=(np.arange(k//2)+.5)/k
        d=ellipj(K*a,1-r*r)[2]
        x=np.r_[h*d,l/d[::-1]]
        if (2 if clark else 1)*np.prod((h-x)/(h+x))>budget*1.1:continue
        require(np.all(np.diff(x)<0) and x[0]<=h and x[-1]>=l,'shift scale')
        rho=peak(x,l,h)
        b=SCHUR*rho*(2/(1-rho) if clark else 1)*PAD
        if b<=budget:return x,b
    raise ArithmeticError('site budget')


def combine(A,raw,l,h,rotate=True):
    prev.contract(A,raw,l,h)
    l,h=int(l),int(h)
    B,back=prev.lattice(raw)
    init=refine59.solve(A,B,0.,l)
    if rotate:
        P=prev.pair(NS(Y=[B,init.Y]),0,1)
        require(np.max(abs(P))<=1. and np.min(np.max(abs(P),axis=0))>=.25,'scaling')
        back=prev.tr_exact(P)@back
        g=np.asfortranarray(B@P)
        eta=5*U*(norm(B,axis=0)@abs(P))*PAD+TINY
        Y=init.Y@P
        rad=(init.err+5*U*norm(init.Y,axis=0))@abs(P)*PAD+TINY
    else:
        g=B
        eta=np.zeros(2)
        Y=init.Y
        rad=init.err
    s0=lower(Y,rad)/PAD
    si=lower(g,eta)/PAD
    require(np.min(np.r_[s0,si])>1.e-26 and norm(g)<2.**14,'source scale')
    return NS(g=g,back=back,s0=s0,si=si,eta=eta,logs=[init],l=l,h=h)


def sigmas(d,s):
    return np.maximum(d.s0[None,:],(s/d.h)[:,None]*d.si[None,:])/PAD


def charge(X,sigma):
    return np.sum(X/sigma)*PAD+TINY


def norms(W):
    return norm(W.reshape(2,-1,W.shape[1]),axis=1).T


def fit_check(Umat,W,R,err):
    # Compute absolute column residuals against the mathematical small matrix.
    k=len(R)
    require(max(np.max(abs(W)),np.max(abs(Umat)))<2.**76,'scale')
    w=norms(W)
    f=norms((W@R)-Umat)
    mixed=(((k+4)*U*abs(R)+err).T@w)
    return ((f+mixed)*PAD+TINY),w


def finish(d,x,W,b,stats,setup,strict):
    w=norms(W)
    sig=sigmas(d,x)
    assembly=(len(x)+600)*U*charge(w,sig)+TINY
    total=(assembly+b)*PAD+TINY
    r=roots(x)
    L=d.logs
    fields=dict(k=len(x),bound=total,assembly=assembly,margin=TOL-total,factors=len(L),
                solve=sum(z.solve_ns-z.correction_ns for z in L)*1.e-9,
                lu=sum(z.factor_ns for z in L)*1.e-9,
                residual=sum(z.cert_ns+z.correction_ns for z in L)*1.e-9,
                retained=x.nbytes+W.nbytes+r.nbytes,
                storage='real doubles, excludes constant-size exact map',**stats)
    fields['setup']=cpu()-setup
    require(np.isfinite(total) and total>0,'bound')
    if strict:require(total<=TOL,repr(fields))
    for a in (W,x,r,d.back):a.flags.writeable=False
    return NS(stats=fields,k=len(x),sites=x,roots=r,back=d.back,W=W,total=total)


def fit(A,raw,l,h,method='adi',rotate=True,strict=True,budget=7.5e-7):
    start=cpu()
    d=combine(A,raw,l,h,rotate)
    l,h=d.l,d.h
    t=cpu()
    x,scalar=sites(l,h,budget,method=='clark')
    k=len(x)
    design=cpu()-t
    if method=='clark':return imaginary(A,d,x,scalar,start,strict,design)
    require(method in ('adi','independent'),'method')
    data=np.empty((2*len(raw),k),order='F')
    g=d.g
    e=np.zeros(2)
    rem=np.zeros(2)
    for i,s in enumerate(x):
        p=refine59.solve(A,g,s,l)
        d.logs.append(p)
        data[:,i]=p.Y.ravel(order='F')
        if method=='adi':
            a=2*s/(l+s)
            ui=data[:,i].reshape(-1,2,order='F')
            ui*=a
            e+=a*p.err+4.*U*norm(ui,axis=0)+TINY
            g=g-ui
            rem+=2.*U*norm(g,axis=0)+TINY
    check=cpu()
    sig=sigmas(d,x)
    ratios=(x[:,None]-x)/(x[:,None]+x)
    if method=='adi':
        P=np.column_stack([np.ones(k),np.cumprod(ratios[:,:-1],axis=1)])
        R=(2*x/(x[:,None]+x))*P
        require(np.all(np.triu(R,1)==0.) and np.min(abs(np.diag(R)))>1.e-28,'triangular')
        W=la.solve_triangular(R.T,data.T,lower=False,check_finite=False).T
        res,w=fit_check(data,W,R,(4*k+8)*U*abs(R))
        solve=SCHUR*charge(3*e+2*rem,d.s0)
        change=(1+scalar)*charge(d.eta,d.s0)
        transfer=SCHUR*charge(res,sig)
        aux=dict(peak=max(np.abs(W).ravel()))
    else:
        R=(l+x)/(x[:,None]+x)
        W=la.solve(R.T,data.T,check_finite=False).T
        import costly74
        w=norms(W)
        fiterr=costly74.residual(W,data,R,l,x)
        res=(norms(fiterr)+2.**22*U*U*(norms(data)+abs(R).T@w))*PAD+TINY
        np.fill_diagonal(ratios,1.)
        ampl=2*x/(l+x)/np.prod(abs(ratios),axis=1)
        require(min(ampl)>0 and max(ampl)<2**60,'independent amplification')
        solve=SCHUR*charge(np.stack([p.err for p in d.logs[1:]])*ampl[:,None],sig)
        change=(1+scalar)*charge(d.eta,d.s0)
        transfer=SCHUR*charge(res*ampl[:,None],sig)
        aux=dict(amplification=np.sum(ampl))
    stats=dict(method=method,scalar=scalar,local=solve,change=change,fit=transfer,
               convert_and_check=cpu()-check,design=design,**aux)
    return finish(d,x,W,scalar+solve+change+transfer,stats,start,strict)


def query(plan,alpha,z):
    require(plan.total<=TOL,'unsupported fit')
    a=fast_action._q(alpha)
    require(0<=a<=1 and type(z) in (float,complex,np.float64,np.complex128),'use binary64')
    r,v=float(z.real),float(z.imag)
    require(0.<=r<=2.**60 and abs(v)<=2.**60,'shift domain')
    q=fast_action._powers(plan,a)+r
    den=q*q+v*v
    t=np.column_stack((q/den,-v/den))
    y=plan.W@t
    return (y[:,0]+1j*y[:,1]).reshape(2,-1).T


def peak(x,l,h):
    # Concavity of log |P(t)| in log t within a positive gap.
    x=x[::-1]
    L=x[:-1].copy()
    H=x[1:].copy()
    def deriv(v):
        t=v[:,None]
        a=(2*x*t)/((t-x)*(t+x))
        return np.sum(a,axis=1),np.sum(abs(a),axis=1)
    with np.errstate(divide='raise',invalid='raise',over='raise'):
        for _ in range(31):
            mid=.5*(L+H)
            inc=deriv(mid)[0]>0.
            L=np.where(inc,mid,L)
            H=np.where(inc,H,mid)
        q=(L+H)*.5
        require(np.all((x[:-1]<q)&(q<x[1:])),'gap')
        a,b=deriv(q)
        # Bound log(gap ratio) from above without transcendental functions.
        e=(abs(a)+1.e-12*b)*(x[1:]/x[:-1])*PAD
        require(np.max(e)<.25,'gap derivative')
        t=np.r_[l,q,h][:,None]
        v=np.cumprod(abs(t-x)/(t+x),axis=1)
        require(np.min(v)>1.e-175,'product range')
        # exp(e) ≤ 1/(1-e)
        return max(v[:,-1]/(1.-np.r_[0.,e,0.]))*PAD


def imaginary(A,d,x,scalar,start,strict,design):
    import clark,direct74
    t=cpu()
    p=clark.poles(x,d.l)
    y,dy=p.y,p.dy
    require(min(y)>2.**-20 and max(y)<2.**50 and max(dy/y)<1.e-10,'boundary radii')
    design+=cpu()-t
    k=len(x)
    H=np.empty((2*len(d.g),k),order='F')
    E=np.empty((k//2,2))
    for j,w in enumerate(y):
        a=direct74.solve(A,d.g,1j*w,d.l)
        d.logs.append(a)
        H[:,j]=a.Y.real.ravel(order='F')
        H[:,j+k//2]=a.Y.imag.ravel(order='F')
        E[j]=a.err+dy[j]/max(d.l,w-dy[j])*(norm(a.Y.real,axis=0)+norm(a.Y.imag,axis=0)+a.err)
    check=cpu()
    D=x[:,None]**2+y[None,:]**2
    R=np.column_stack((x[:,None]/D,-y[None,:]/D))
    m=np.maximum(d.l,y)
    sch=np.r_[m,m]
    W=la.solve((R*sch).T,(H*sch).T,check_finite=False).T
    res,w=fit_check(H,W,R,(10.*U+5.*np.r_[dy/y,dy/y])*abs(R))
    sig=np.maximum(d.s0/np.sqrt(d.l**2+(y[:,None]+dy[:,None])**2),
                   d.si/np.sqrt(d.h**2+(y[:,None]+dy[:,None])**2))/PAD
    solve=2*SCHUR*charge(E*p.amp[:,None],sig)
    transfer=2*SCHUR*charge((res[:k//2]+res[k//2:])*p.amp[:,None],sig)
    change=(1+scalar)*charge(d.eta,d.s0)
    stats=dict(method='clark',scalar=scalar,local=solve,fit=transfer,change=change,
               convert_and_check=cpu()-check,design=design,peak=max(p.amp))
    return finish(d,x,W,scalar+solve+change+transfer,stats,start,strict)


"""One sparse factor per group, strict conditional all-order application."""
from design75 import *
import factor75,checked74
from direction74 import action,apply,query


def fit(A,raw,l,h,method='group',strict=True):
    start=cpu()
    d=combine(A,raw,l,h)
    l,h=d.l,d.h
    begin=cpu()
    require(method in ('group','eight','paired'),'group rule')
    if method=='paired':
        x,scalar=sites(l,h,7.5e-7)
        b=NS(x=x,s=x,blocks=[(p,np.array([p])) for p in x],k=len(x),rho=scalar,amp=1.)
    else:
        b=design(l,h,6 if method=='group' else 8)
    build=cpu()-begin
    k=b.k
    T=np.empty((2*len(raw),k),order='F')
    g=np.asfortranarray(d.g)
    steps=np.zeros(2)
    updates=np.zeros(2)
    j=0
    for s,nodes in b.blocks:
        lu=factor75.Factor(A,s,l)
        log=NS(factor_ns=lu.factor_ns,solve_ns=0,correction_ns=0,cert_ns=0)
        d.logs.append(log)
        for x in nodes:
            sol=lu.solve(g)
            log.solve_ns+=sol.solve_ns
            log.correction_ns+=sol.correction_ns
            log.cert_ns+=sol.cert_ns
            weight=(x+s)/(l+s)
            ui=T[:,j].reshape(-1,2,order='F')
            np.multiply(sol.Y,weight,out=ui)
            j+=1
            e=weight*sol.err+5.*U*norm(ui,axis=0)+TINY
            g=g-ui
            r=2.*U*norm(g,axis=0)+TINY
            steps+=(max(1.,(l+s)/max(x,s))+1.00000001)*e
            updates+=2.00000001*r
        log.factor_ns+=lu.close()
    require(j==k and 0.<b.rho<=7.5e-7,'scalar')
    tick=cpu()
    x,s=b.x,b.s
    Q=(x[:,None]-x)/(x[:,None]+s)
    P=np.column_stack([np.ones(k),np.cumprod(Q[:,:-1],axis=1)])
    R=((x+s)/(x[:,None]+s))*P
    require(np.all(np.triu(R,1)==0.) and np.min(abs(np.diag(R)))>1.e-28
            and np.max(abs(R))<=70. and np.min(abs(R[np.tril_indices(k)]))>1.e-150,'basis range')
    W=la.solve_triangular(R.T,T.T,lower=False,check_finite=False).T
    res,_=fit_check(T,W,R,(4*k+12)*U*abs(R))
    transfer=charge(res,sigmas(d,np.maximum(x,s)))
    local=charge(steps+updates,d.s0)
    change=(1+b.rho)*charge(d.eta,d.s0)
    stats=dict(method=method,scalar=b.rho,local=local,change=change,fit=transfer,
               convert_and_check=cpu()-tick,design=build,amplitude=b.amp,
               shifts=[float(a) for a,_ in b.blocks],counts=[len(y) for _,y in b.blocks])
    pr=finish(d,x,W,b.rho+local+change+transfer,stats,start,strict)
    return checked74.admit(pr) if strict else pr


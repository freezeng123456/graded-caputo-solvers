"""Two genuinely independent training and stopping decisions with joint validation."""
from solver59 import *

def single(A,B,ell,upper,eps):
    # Choose the interpolation allowance and the rank independently. More
    # stringent low-frequency response, looser for high-frequency excitation.
    initial=clock()
    rayleigh=float((B.T@(A@B))[0,0]/(B.T@B)[0,0])
    high=rayleigh>upper/16.
    tol=(.052 if high else .034)*eps
    d=design(ell,upper,tol)
    r=[refine59.solve(A,B,s,ell) for s in d.s]
    stats={key:sum(getattr(v,key) for v in r) for key in
           ('nfactor','nsolve','factor_ns','solve_ns','correction_ns','cert_ns')}
    stats['max_fill']=max(v.nnz_factor for v in r)
    begin=clock()
    Y=np.asfortranarray(np.column_stack([z.Y[:,0] for z in r]))
    err=np.stack([z.err for z in r],axis=1)
    d0=(norm(Y[:,:1])/PAD-err[:,0])*ell/(ell+d.s[0])/PAD
    db=norm(B)/PAD
    b=establish(NS(A=A,B=B,ell=ell,upper=upper,x=d.x,s=d.s,rho=d.rho,
                k=d.k,Y=[Y],err=err,d0=d0,db=db,yn=np.array([norm(Y)])))
    verification=clock()-begin
    pred=clock()
    pr=small(b,(0,))
    target=(.18 if high else .15)*eps
    m=choose(pr,b,.8*(target-2*d.rho))
    predcost=clock()-pred
    checks=0
    while m<=d.k:
        U0,theta,C=projected(pr,m,b)
        V=np.asfortranarray(pr.W[:,:m]@U0)
        checkstart=clock()
        checks+=1
        z=check(b,V,theta,C,(0,))
        z.V=V;z.sites=theta;z.C=C;z.k=m
        assert np.all(np.isfinite(V)) and np.max(abs(V))<=2. and np.max(abs(C))<=2**20
        z.roots=roots(theta)
        z.online=(m+500)*U*math.sqrt(m)*z.cond*(1+z.raw)
        z.total=(z.raw+z.online)*PAD
        verification+=clock()-checkstart
        if z.total<=target or m==d.k:break
        m+=1
    if z.total>=1.e-3:raise ArithmeticError(('individual bound',z.total))
    z.stats=stats
    z.verification=verification;z.checks=checks;z.predcost=predcost;z.rho=d.rho
    return z

def angle(parts,ell,u):
    # Only the small cross Gram is needed. The endpoint at infinity gives I.
    left,right=parts
    W=left.V.T@right.V
    assert max(W.shape)<=70 and len(left.V)<=2**18
    sites=np.geomspace(ell/u,1.,int(np.ceil(math.log(u/ell)/.08))+1)
    t=np.maximum(0.,(u*sites[:-1]-ell)/(1.-sites[:-1]))
    t[0]=0.
    w=np.r_[(ell+t)/(u+t),1.]
    R=PAD*max(w[1:]/w[:-1])
    coeff=[]
    for p in parts:
        z=(ell+t)/(p.sites[:,None]+t)
        z=np.column_stack([z,np.ones(p.k)])*p.C
        coeff.append(z/norm(z))
    # Well-conditioned near-isometries were verified in check(). Include
    # actual Gram deviations and matrix multiplication rounding.
    d,e=coeff
    num=np.max(abs(np.sum(d*(W@e),axis=0)))
    # Cauchy/Weyl: each cross Gram entry has error <4e-11 and each
    # self Gram norm test below has explicit allowance. n<=2^18.
    small_error=0.
    for p in parts:
        gram=p.V.T@p.V
        small_error=max(small_error,np.linalg.norm(gram-np.eye(p.k),ord=np.inf)+5.e-9)
    if not small_error<.01:raise ArithmeticError('Gram guard')
    cosine=(num+1.e-8)/(1-small_error)+2*sum(p.raw for p in parts)
    h=1.-cosine
    if h<=1.e-8:raise ArithmeticError('angle not certified')
    return 2*h/(R*(2-h)+h)/PAD

def independent(A,B,ell,upper,eps):
    start=clock();startw=wall()
    assert ell==17 and upper<=2**28 and len(B)<=2**18
    basis,back=lattice(B)
    a,b=parts=[single(A,basis[:,j:j+1],ell,upper,eps) for j in (0,1)]
    t0=clock()
    h=angle(parts,ell,upper)
    total=math.hypot(a.total,b.total)/math.sqrt(h)*PAD
    if total>eps:raise ArithmeticError(('joint angle',h,total))
    out=NS(mode='independent',B=basis,back=back,parts=parts,total=max(total,2.**-32))
    out.bytes=sum(p.V.nbytes+p.sites.nbytes+p.C.nbytes+p.roots.nbytes for p in parts)
    stats={key:sum(p.stats[key] for p in parts) for key in a.stats}
    stats['max_fill']=max(a.stats['max_fill'],b.stats['max_fill'])
    v=clock()-t0+stats['cert_ns']+stats['correction_ns']+a.verification+b.verification
    elapsed=clock()-start
    stats.update(initial_solve_ns=stats['solve_ns']-stats['correction_ns'],k=stats['nfactor'],
         rank=a.k+b.k,ranks=f'{a.k}/{b.k}',rho=max(a.rho,b.rho),angle=h,
         attempts=a.checks+b.checks,certificate=out.total,transfer=sum(a.e)+sum(b.e),
         interpolation=max(a.rho*a.cond,b.rho*b.cond),
         online=math.hypot(a.online,b.online)/math.sqrt(h),
         predict_ns=a.predcost+b.predcost,verify_ns=v,build_ns=elapsed-v,setup_ns=elapsed,
         wall_ns=wall()-startw,payload_bytes=out.bytes+basis.nbytes)
    out.stats=stats
    return out


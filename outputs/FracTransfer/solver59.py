"""Build and certify one snapshot or compressed solver for every input direction."""
from sketch59 import *
from paired59 import establish,check
sys.path.insert(0,str(ROOT.parent/'FracFast'))
import fast_action
from time import perf_counter_ns as wall

def gram_floor(b):
    # M_s=Y_s^T Y_s. At its own shift each pair gives M_s >= h diag M_s.
    a,p=b.Y;x,y=b.yn;e,f=b.err
    num=abs(np.sum(a*p,axis=0))+5.e-10*x*y+e*y+f*x+e*f
    assert np.all(x>e) and np.all(y>f)
    h=1.-np.max(num*PAD/((x-e)*(y-f)))
    if h<=1.e-10:raise ArithmeticError('uncertified source angle')
    w=(b.ell+b.s)/(b.upper+b.s)
    # Nearest sample in log w. Except for the two exterior half-panels,
    # squared distortion never exceeds a full panel ratio.
    R=max(np.max(w[1:]/w[:-1]),(w[0]*b.upper/b.ell)**2,1./w[-1]**2)*PAD
    return 2*h/(R*(2-h)+h)/PAD

def roots(theta):
    r=np.empty((65,len(theta)))
    r[0]=theta
    for i in range(64):np.sqrt(r[i],out=r[i+1])
    a=r[1:];p=r[:-1];x=a*a
    assert np.all((1<=a)&(a<=2.**28)) and np.all((.5*p<=x)&(x<=2.*p))
    assert np.all(abs(x-p)<=2.**-51*p)
    return a.copy()

def query(data,alpha,q):
    a=fast_action._q(alpha);v=fast_action._q(q)
    if not (0<=a<=1 and v>=0):raise ValueError('query range')
    if v>2**60:
        return data.B.copy(),1/(1+v)
    if data.mode=='bank':
        w=weights59.weights(data.plan,a,v)
        return np.column_stack([Y@w.w for Y in data.Y])*w.scale,F(1)
    scale=1/(1+v)
    def eval_part(t):
        z=fast_action._weights(t,a,v)
        return t.V@(z[:,None]*t.C)
    if len(data.parts)==1:out=eval_part(data.parts[0])
    else:out=np.column_stack([eval_part(t) for t in data.parts])
    if v:out*=float(scale)
    return out,F(1)

def small(b,cols):
    # Whiten snapshot column magnitudes, then compress the two action families.
    X=np.column_stack([b.Y[i] for i in cols])
    Z=X/norm(X)
    W,s,Ut=linalg.svd(Z,full_matrices=False,check_finite=False)
    G=W.T@(b.A@W)
    return NS(W=W,T=(G+G.T)*.5,F=W.T@b.B[:,cols],Q=W.T@X,cols=cols)

def projected(item,m,b):
    val,U=linalg.eigh(item.T[:m,:m],driver='evd',check_finite=False)
    theta=np.clip(val,b.ell,b.upper)
    C=U.T@item.F[:m]
    return U,theta,C

def predict(item,m,b):
    U,theta,C=projected(item,m,b)
    weight=(b.ell+b.s)/(theta[:,None]+b.s)
    estimate=0.
    for j,i in enumerate(item.cols):
        R=item.Q[:,b.k*j:b.k*(j+1)].copy()
        R[:m]-=U@(C[:,j,None]*weight)
        r=norm(R@b.proof.L)
        estimate+=np.min(np.max(r/b.D[i],axis=1))
    return estimate

def choose(item,b,target):
    # Screen only. Neither optimality nor monotone convergence is required.
    a,z=1,len(item.T)
    while a+1<z:
        m=(a+z)//2
        if predict(item,m,b)<=target:z=m
        else:a=m
    return z

def lift(b,parts):
    # The snapshot interpolation and lift apply to the whole positive cone.
    delta=sum(sum(z.e) for z in parts)
    base=b.rho+delta
    cond=max(z.cond for z in parts)
    a=b.rho*cond
    eta=math.sqrt(2./b.h)
    assert a<1
    cf=(1+base)/(1-a)
    # Independent spaces require an angle bound when adding interpolation
    # errors. Shared near-isometry permits the direct comparison.
    interp=a*cf*(1 if len(parts)==1 else eta)
    r=max(len(z.sites) for z in parts)
    scalar=(r+500)*U*math.sqrt(r)*cond*eta*cf+1.e-80
    return NS(total=(base+interp+scalar)*PAD,dist=delta,interpolation=interp,scalar=scalar)

def solve(A,B,ell,upper,mode,eps=EPS):
    if not __debug__:raise RuntimeError('enable assertions')
    from operator import index
    ell,upper=index(ell),index(upper)
    if mode=='independent':
        from separate59 import independent
        return independent(A,B,ell,upper,eps)
    if mode not in ('bank','shared','separate'):raise ValueError(mode)
    assert ell==17 and upper<=2**28 and B.dtype==np.int64 and len(B)<=2**18
    start=clock();startw=wall()
    basis,back=lattice(B)
    # The raw rational interpolant avoids a second interpolation allowance.
    tol=eps*(.78 if mode=='bank' else .09)
    b=bank(A,basis,ell,upper,tol)
    build=clock()
    k=b.k
    stats=b.stats.copy()
    attempts=0;predcost=0;prooftime=0
    common=dict(mode=mode,B=basis,back=back)
    if mode=='bank':
        plan=weights59.prepare(b.s,b.x,ell)
        assert plan.internal<=2.**-80 and plan.scale_error<2*U
        verify=clock()
        info=test(b)
        out=NS(plan=plan,Y=b.Y,**common)
        out.total=info.upper
        out.parts=[]
        out.bytes=plan.nbytes+sum(y.nbytes for y in b.Y)
        prooftime=clock()-verify
        attempts=1;h=0.;lens=(k,k)
        charges=(info.upper-b.rho,0.,0.)
    else:
        cv=clock()
        establish(b)
        b.h=h=gram_floor(b)
        prooftime=clock()-cv
        factor=1 if mode=='shared' else math.sqrt(2./h)
        target=eps-(1+factor)*b.rho
        if target<=0:raise ArithmeticError(('insufficient angle',h,b.rho))
        groups=[(0,1)] if mode=='shared' else [(0,),(1,)]
        v0=clock()
        projections=[small(b,cols) for cols in groups]
        ranks=[choose(p,b,.78*target/len(groups)) for p in projections]
        predcost=clock()-v0
        while True:
            parts=[]
            attempts+=1
            for p,m in zip(projections,ranks):
                U0,theta,C=projected(p,m,b)
                V=np.asfortranarray(p.W[:,:m]@U0)
                # Bound storage and arithmetic ranges used in this implementation.
                assert (np.isfinite(V).all() and np.max(abs(V))<=2 and np.max(abs(C))<=2**20)
                t0=clock()
                z=check(b,V,theta,C,p.cols)
                z.V=V;z.sites=theta;z.C=C;z.k=m
                z.roots=roots(theta)
                prooftime+=clock()-t0
                parts.append(z)
            proof=lift(b,parts)
            if proof.total<=eps:break
            # Charge failed checks. Retry by adding the column with largest
            # measured error among spaces that can still be enlarged.
            candidates=[(sum(p.e),j) for j,p in enumerate(parts) if ranks[j]<len(projections[j].T)]
            if not candidates:raise ArithmeticError(('full space failed',proof.total))
            ranks[max(candidates)[1]]+=1
        lens=tuple(ranks)
        out=NS(parts=parts,total=proof.total,**common)
        out.bytes=sum(p.V.nbytes+p.sites.nbytes+p.C.nbytes+p.roots.nbytes for p in parts)
        charges=(proof.dist,proof.interpolation,proof.scalar)
    out.total=max(out.total,2.**-32)
    assert out.total<=eps
    end=clock()
    # Certification includes refinement backsolves and the exact residual checks.
    verify_ns=prooftime+stats['cert_ns']+stats['correction_ns']
    stats.update(initial_solve_ns=stats['solve_ns']-stats['correction_ns'],k=k,rank=sum(lens),ranks='/'.join(map(str,lens)),rho=b.rho,
        angle=h,attempts=attempts,certificate=out.total,transfer=charges[0],
        interpolation=charges[1],online=charges[2],predict_ns=predcost,
        verify_ns=verify_ns,build_ns=end-start-verify_ns,setup_ns=end-start,wall_ns=wall()-startw,
        payload_bytes=out.bytes+basis.nbytes)
    out.stats=stats
    return out


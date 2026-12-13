"""Calibrate compressed checked residues using measured column correlations."""
import single69
from adapt68 import *
import interface68
HERE69=Path(__file__).resolve().parent


def envelope(b,W,Y):
    """Full shape from C60. The integer source change stays exact."""
    n=len(b.B)
    k=b.k
    # Snapshot distance bounds measured before quantization.
    sigma=np.column_stack([residue60.lower(np.column_stack([v[:,j] for v in b.Y]),
                                         b.err[:,j]) for j in range(k)])
    link=PAD*np.maximum(1.,b.upper*((b.ell+b.s)/(b.upper+b.s))/b.x)
    # Positive scale matrix. Charge rounded subtraction and positive scale division
    # multiplicatively on the Gram bound, never on a small signed difference.
    a=(link/sigma)
    V=np.asfortranarray(np.column_stack((W[:n]-Y[:n],W[n:]-Y[n:])))
    gram=V.T@V
    w=norm(V,axis=0)
    pad=(n+6)*U*np.outer(w,w)
    coeff=a.ravel()
    sign=np.r_[np.ones(k),-np.ones(k)]
    # Within a given source all coefficients have a common sign.
    cap=max(coeff@(np.maximum(g,0.)+pad)@coeff for g in (gram,gram*np.outer(sign,sign)))
    cost=np.sqrt(cap)*PAD+TINY
    triangle=coeff@w*PAD
    # Decoded column norms, unrolling the same scalar path as verified C60.
    yscale=norm(Y.reshape(2,n,k).transpose(1,0,2),axis=0)
    online=(k+500)*U*np.sum(yscale*a)*PAD+TINY
    return cost,triangle,online


def _candidate(A,raw,l,u,tol):
    """Reproduce C60 including intermediate snapshot information for the cast."""
    start=cpu()
    B,back=lattice(raw)
    b=residue60.bank(A,B,l,u,.78*tol)
    G=(b.ell+b.s)/(b.x[:,None]+b.s)
    M=np.asfortranarray(np.row_stack(b.Y).T)
    W=np.asfortranarray(la.solve(G.T,M,assume_a='gen',overwrite_b=True,check_finite=False).T)
    tick=cpu()
    check=residue60.verify_fit(b,W,G)
    roots=residue60.roots(b.x)
    plan=NS(k=b.k,sites=b.x,roots=roots)
    require(check.total<=tol and np.max(abs(W))<2.**100,'unresolved residue model')
    t=cpu()
    build=single69.pack(W)
    Y=single69.unpack(build)
    storage,triangle,arith=envelope(b,W,Y)
    bound=max((b.rho+check.transfer+storage+arith)*PAD,2.**-31)
    require(np.isfinite(bound),'bad cast decision')
    accepted=bound<=tol
    if not accepted:
        bound=max(check.total,2.**-31)
    proof=NS(total=bound,fit=check.transfer,rho=b.rho,compressed=accepted,
             cast=storage,triangle=triangle,online=arith,first=check.total)
    st=NS(total=bound,check=cpu()-tick+(b.stats['cert_ns']+b.stats['correction_ns'])*1.e-9,
          factors=b.k,fallback=None if accepted else 'keep full precision',packing=cpu()-t,
          proof=vars(proof),setup=cpu()-start)
    d=NS(mode='short' if accepted else 'residue',record=st,B=B,back=back,total=bound,**vars(plan))
    if accepted:d.build=build
    else:d.W=W
    d.stored=sum(x.nbytes for x in [B,b.x,roots])+(build.nbytes if accepted else W.nbytes)
    return d


def calibrated(A,raw,l,u,tol=TOL):
    require(__debug__ and 2.**-31<=tol<=TOL,'unsupported tolerance or assertions disabled')
    outer=cpu()
    validate(A,np.zeros((len(raw),2)),l,u)
    require(raw.dtype==np.int64 and raw.shape==(len(raw),2) and l==17 and
            isinstance(u,(int,np.integer)) and 17<u<=2**28 and
            np.all(A.data==np.rint(A.data)) and max(abs(A)@np.ones(len(raw)))<=2**28,
            "outside integer solver contract")
    try:
        d=_candidate(A,raw,l,u,tol)
    except ArithmeticError as why:
        if str(why) not in ("nearly singular response","weak response lower bound"):
            raise
        failed=cpu()-outer
        other,undo=pivot67.change(raw)
        d=_candidate(A,other,l,u,tol)
        d.back=d.back@undo
        d.record.recoordinate=str(why)
        d.record.refused_cpu=failed
        d.record.factors+=residue60.design(int(l),int(u),.78*tol).k
    d.record.setup=cpu()-outer
    return d


def short_query(d,alpha,p):
    # Canonicalization is common to every arm in the wrapper below.
    if p>2**60:return d.B.copy(),F(1)/(1+p)
    v=residue60.fast_action._weights(d,alpha,p)
    X=single69.apply(d.build,v)
    if p:X*=float(1/(1+p))
    return X.reshape(2,-1).T,F(1)


def ask(d,alpha,p):
    a=interface68.rational(alpha)
    q=interface68.rational(p)
    if not (0<=a<=1 and q>=0):raise ValueError('unsupported order or shift')
    if d.mode=='short':return short_query(d,a,q)
    return dispatch(d,a,q)


def prepare():
    initialize()
    single69.compile_helper()


if __name__=='__main__':
    import json
    prepare()
    for n,c in [(31,256),(63,512)]:
        A,B,l,u=train(n,c)
        d=calibrated(A,B,l,u)
        print(json.dumps(vars(d.record),default=lambda x:x.item()),flush=True)
        x,s=ask(d,F(1),F(1,8))
        y,t=ask(d,F(1),F(np.int64(1),np.int64(8)))
        assert s==t and np.array_equal(x,y)


"""A posteriori certification of precontracted Cauchy residues for all directions."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'FracTransfer'
sys.path.insert(0,str(PREV))
from solver59 import *
from operator import index

def dual(s,x,ell,sub=8):
    """Uniform upper bounds for |L_i(t)|/K_t(x_i), by monotone factors."""
    k=len(s)
    assert k<=70 and np.min(s)>0. and np.all(np.diff(s)>0.) and np.all(x>=ell)
    # For a common adjacent interval every |(t-s_j)/(t+x_j)| attains its
    # maximum at an endpoint. Include the exterior endpoint at infinity.
    v=np.geomspace(s[:-1],s[1:],sub+1,axis=-1)
    knots=np.unique(np.r_[0.,s,v.ravel()])
    ratios=abs(knots[:,None]-s)/(knots[:,None]+x)
    end=np.vstack([ratios,np.ones(k)])
    top=np.maximum(end[1:],end[:-1])
    below=abs(s[:,None]-s)/(s[:,None]+x)
    np.fill_diagonal(below,1.)
    # Never divide by a zero endpoint value. The largest entries of each
    # adjacent interval are strictly positive even at a root.
    assert min(np.min(top),np.min(below))>1.e-90 and max(np.max(top),np.max(below))<1.e70
    cp=np.cumprod(top,axis=1);bp=np.cumprod(below,axis=1)
    assert min(np.min(cp),np.min(bp))>1.e-270 and max(np.max(cp),np.max(bp))<1.e270
    prod=cp[:,-1];base=bp[:,-1]
    assert min(np.min(prod),np.min(base))>1.e-180 and max(np.max(prod),np.max(base))<1.e150
    peak=np.max(prod[:,None]/top,axis=0)/base
    return peak*((s+x)/(s+ell))*PAD

def verify_fit(b,W,G):
    m=b.k;N=len(b.B)
    # Per-node lower bounds for ||Y_{s_i} c|| / |c_l|.
    sigma=np.column_stack([lower(np.column_stack([v[:,j] for v in b.Y]),
                                  b.err[:,j]) for j in range(m)])
    C=dual(b.s,b.x,b.ell)
    link=PAD*np.maximum(1.,b.upper*((b.ell+b.s)/(b.upper+b.s))/b.x)
    wnorm=norm(W.reshape(2,N,m).transpose(1,0,2))
    # Absolute matrix product perturbation, measured in column norms.
    R=W@G
    R[:N]-=b.Y[0];R[N:]-=b.Y[1]
    fit=norm(R.reshape(2,N,m).transpose(1,0,2))
    assert max(np.max(abs(W)),np.max(abs(R)))<2.**100
    backward=b.err+(1+3*U)*fit+(m+8)*U*(wnorm@abs(G))+1.e-100
    relative=np.sum(backward/sigma,axis=0)*PAD
    size=np.sum(wnorm/sigma,axis=0)*PAD
    transfer=np.sum(relative*C*link)*PAD
    online=(m+500)*U*np.sum(size*link)*PAD+1.e-90
    return NS(total=(b.rho+transfer+online)*PAD,transfer=transfer,online=online,
              dual_peak=max(C),dual_sum=sum(C),relative=max(relative),
              residue=max(size),mixed=sum(size*link))

def solve(A,B,ell,upper,eps=EPS):
    if not __debug__:raise RuntimeError('enable assertions')
    ell,upper=index(ell),index(upper)
    assert ell==17 and 1<upper<=2**28 and len(B)<=2**18
    start=clock();begin=wall()
    basis,back=lattice(B)
    b=bank(A,basis,ell,upper,.78*eps)
    G=(b.ell+b.s)/(b.x[:,None]+b.s)
    # All right-hand sides use one small factor. Treat W as proposed data.
    M=np.asfortranarray(np.row_stack(b.Y).T)
    W=linalg.solve(G.T,M,assume_a='gen',overwrite_b=True,
                   check_finite=False).T
    W=np.asfortranarray(W)
    t=clock()
    proof=verify_fit(b,W,G)
    root=roots(b.x)
    assert max(proof.total,2.**-32)<=eps,('uncertified',proof.total)
    ans=NS(mode='residue',W=W,k=b.k,sites=b.x,roots=root,B=basis,
           back=back,total=max(proof.total,2.**-32))
    stats=b.stats.copy();end=clock()
    check_ns=end-t+stats['cert_ns']+stats['correction_ns']
    stats.update(initial_solve_ns=stats['solve_ns']-stats['correction_ns'],k=b.k,
         rank=2*b.k,ranks=f'{b.k}/{b.k}',rho=b.rho,angle=None,attempts=1,certificate=ans.total,
         transfer=proof.transfer,interpolation=0.,online=proof.online,predict_ns=0,
         verify_ns=check_ns,build_ns=end-start-check_ns,setup_ns=end-start,wall_ns=wall()-begin,
         payload_bytes=W.nbytes+basis.nbytes+root.nbytes+b.x.nbytes,
         dual_peak=proof.dual_peak,dual_sum=proof.dual_sum,relative=proof.relative,
         residue=proof.residue,mixed=proof.mixed)
    ans.stats=stats
    return ans

def query(d,alpha,q):
    a,v=fast_action._q(alpha),fast_action._q(q)
    if not (0<=a<=1 and v>=0):raise ValueError('query range')
    if v>2**60:return d.B.copy(),1/(1+v)
    weight=fast_action._weights(d,a,v)
    y=d.W@weight
    if v:y*=float(1/(1+v))
    return y.reshape(2,-1).T,F(1)

if __name__=='__main__':
    refine59.prepare()
    for n,c in [(15,1),(31,256),(63,512)]:
        A,B,l,u=train(n,c)
        d=solve(A,B,l,u)
        t=clock()
        for i in range(124):ans,sc=query(d,F(i%14,13),F(i%65536))
        print(n,'query_us',round((clock()-t)/124000,2),{key:float('%.5g'%d.stats[key])
            for key in ['certificate','transfer','online','dual_peak','relative','residue','setup_ns']})


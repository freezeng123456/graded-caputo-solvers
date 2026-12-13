"""An exact change of source coordinates proposed by two shifted snapshots.
All charges refer to stored values. No eigensolver accuracy is assumed."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'FracPacked'))
from res69 import *
from time import process_time as clock


def sites(l,u,tol=.78*TOL):
    return residue60.design(l,u,tol)


def gather(A,raw,l,u,tol=.78*TOL):
    require(__debug__,'assertions required')
    validate(A,np.zeros((len(raw),2)),l,u)
    require(raw.dtype==np.int64 and raw.shape==(len(raw),2) and l==17 and
            isinstance(u,(int,np.integer)) and 17<u<=2**28 and
            np.all(A.data==np.rint(A.data)) and max(abs(A)@np.ones(len(raw)))<=2**28,
            "outside integer solver contract")
    b=sites(l,u,tol)
    b.B,b.back=lattice(raw)
    b.ell,b.upper=l,u
    r=[residue60.refine59.solve(A,b.B,s,l) for s in b.s]
    # Shape k by N by 2.
    b.Y=np.stack([z.Y for z in r])
    b.err=np.stack([z.err for z in r])
    b.yn=norm(b.Y,axis=1)
    b.fitcheck=sum(z.cert_ns+z.correction_ns for z in r)*1.e-9
    return b


def anchors(b):
    t=np.log((b.upper+b.s)/(b.ell+b.s))
    i,j=[np.argmin(abs(t-z*np.log(b.upper/b.ell))) for z in (.25,.75)]
    return int(i),int(j)


def pair(b,i,j):
    # Whiten one anchor via a thin QR. Choose right directions at the other.
    R=la.qr(b.Y[i],mode="economic",check_finite=False)[1]
    P=la.inv(R)
    U=la.svd(b.Y[j]@P,full_matrices=False,check_finite=False)[2].T
    W=P@U
    # Power-of-two normalizations keep entries and Gram calculations in range.
    return np.ldexp(W,-np.frexp(np.max(abs(W),axis=0))[1])


def tr_exact(P):
    a,b,c,d=[F(float(x)) for x in P.flat]
    den=a*d-b*c
    require(den!=0,'singular coordinate change')
    return np.array([[d,-b],[-c,a]],dtype=object)/den


def angles(b,P):
    """Lower bound on snapshot sine. Used for reporting only."""
    angles=[]
    for j in range(b.k):
        x=b.Y[j]@P
        n=norm(x,axis=0)
        require(np.min(n)>1e-28,'bad source norm')
        e=(b.err[j]+5*U*b.yn[j])@abs(P)*PAD+TINY
        cor=abs(x[:,0]@x[:,1])/np.prod(n)+5.e-10
        # sin for true columns from norm-wise perturbation of normalized vectors.
        sine=np.sqrt(max(0.,1-cor*cor)) - 2*sum(e/n)*PAD
        angles.append(max(0.,sine/PAD))
    return np.array(angles)


def rotate(b,P):
    require(type(P) is np.ndarray and P.shape==(2,2) and P.dtype==np.float64 and
            np.max(abs(P))<=2 and np.min(np.max(abs(P),axis=0))>=.25,'unscaled transform')
    back=tr_exact(P)@b.back
    B=b.B@P
    input_error=5*U*(norm(b.B,axis=0)@abs(P))+TINY
    den=residue60.lower(B,input_error)
    tail=(1+2.**-32)*np.sum(input_error/den)*PAD+2.**-32
    require(tail<=TOL,'unsafe large-shift response')
    # Include original verified solution radii and the full second multiply.
    Y=b.Y@P
    rad=((b.err+5*U*b.yn)@abs(P))*PAD+TINY
    require(np.min(norm(Y,axis=1))>1.e-25,'small transformed snapshot')
    r=NS(k=b.k,x=b.x,s=b.s,rho=b.rho,ell=b.ell,upper=b.upper,
         B=B,back=back,Y=[np.asfortranarray(Y[:,:,j].T) for j in range(2)],err=rad.T,
         tail=tail,P=P)
    return r


def solve_rotated(b,P,packed=True):
    t=rotate(b,P)
    G=(t.ell+t.s)/(t.x[:,None]+t.s)
    M=np.asfortranarray(np.row_stack(t.Y).T)
    W=np.asfortranarray(la.solve(G.T,M,assume_a='gen',overwrite_b=True,check_finite=False).T)
    q=residue60.verify_fit(t,W,G)
    roots=residue60.roots(t.x)
    require(q.total<=TOL and np.max(abs(W))<2.**100,'uncertified fit')
    bound=max(t.tail,q.total)
    cap=None
    if packed:
        build=single69.pack(W)
        Y=single69.unpack(build)
        cast,triangle,arith=envelope(t,W,Y)
        cap=max(t.tail,(t.rho+q.transfer+cast+arith)*PAD)
    mode='short' if packed and cap<=TOL else 'residue'
    if mode=='short':bound=cap
    r=NS(mode=mode,k=t.k,sites=t.x,roots=roots,B=t.B,back=t.back,
         total=bound,record=NS(total=bound,first=q.total,storage_cap=cap,tail=t.tail,transfer=q.transfer),
         P=P)
    if mode=='short':r.build=build
    else:r.W=W
    return r


def solve70(A,raw,l,u,packed=True):
    b=gather(A,raw,l,u)
    i,j=anchors(b)
    return solve_rotated(b,pair(b,i,j),packed)


def query70(d,alpha,p):
    return ask(d,alpha,p)


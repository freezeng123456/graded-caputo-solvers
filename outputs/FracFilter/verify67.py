"""Post hoc check of stored factors. The proposal, eigensolver and
candidate shift-selection rules are all outside the trusted calculation."""
from core67 import *
from fractions import Fraction as F

U=2.**-53
PAD=1.0000001
TINY=1.e-100
TOL=1.e-6


def require(ok,msg):
    if not ok:raise ArithmeticError(msg)


def norm(X,axis=None):
    return np.sqrt(np.sum(X*X,axis=axis))


def validate(A,B,lo,hi):
    n=len(B)
    require(all(isinstance(x,(int,np.integer,float,np.float64)) for x in (lo,hi)), "binary64 or integer endpoints required")
    require(A.dtype==np.float64 and A.shape==(n,n) and 2<=n<=2**18,'matrix')
    require(A.format=='csr' and A.has_canonical_format and np.max(np.diff(A.indptr))<=5,'CSR')
    require(B.shape==(n,2) and B.dtype==np.float64 and np.max(abs(B))<=2.**20,'sources')
    require(2.**-10<=lo<=hi<=2.**28 and max(abs(A.data))<=hi,'matrix enclosure')
    require((A-A.T).nnz==0,'symmetry')
    # As in C59, the actual SPD enclosure is an input hypothesis.


def grid_checked(lam,theta,lo,hi,loss):
    """Bound each actual phase gap by algebraic inequalities only."""
    nodes=np.r_[lam,theta,lo]
    q,_=phase_grid(nodes,lo,hi,loss)
    require(np.all(np.diff(q)>0) and 2.**-60<q[0] and q[-1]<2.**80,'grid scale')
    t=np.r_[0.,q]
    # Include 0 in the grid, so the first gap is an interior gap.
    s=np.sqrt(t)
    r=np.sqrt(nodes)
    a,b=np.sqrt(lo),np.sqrt(hi)
    left,right=s[:-1],s[1:]
    gap=(right-left)[:,None]
    d=np.sum(gap*r[None,:]/(nodes[None,:]+(left*right)[:,None]),axis=1)
    v=right-left
    e=v/a
    e[1:]=np.minimum(e[1:],np.minimum(.5*v[1:]/left[1:],b*v[1:]/(left[1:]*right[1:])))
    tail=(r.sum()+np.sqrt(2.)*b)/s[-1]
    x=PAD*max(2*tail,np.max(d+np.sqrt(2.)*e))+1.e-12
    require(x<1.,'insufficient angular resolution')
    return t,PAD/(1-x*x/2)


def col_floor(C):
    """Lower bound on distance of either column from the span of the other."""
    a=norm(C,axis=0)
    require(a.min()>1e-30,'null input')
    c=abs(C[:,0]@C[:,1])/np.prod(a)+1.e-12
    require(c<1.,'small column angle')
    return a*np.sqrt(1-c*c)/PAD


def angle(C,lam):
    """Transfer a column-angle floor from shifted squares to mixed squares."""
    # The nodes are arbitrary. Check adjacent and endpoint distortions.
    l,u=lam[0],lam[-1]
    t=np.r_[0.,np.geomspace(l*.05,u*20,200)]
    require(np.all(np.diff(t)>0) and t[-1]<2.**60,"invalid angle grid")
    Z=C[None,:,:]/(t[:,None,None]+lam[None,:,None])
    norms=norm(Z,axis=1)
    h=1.-np.max(abs((Z[:,:,0]*Z[:,:,1]).sum(axis=1))/(norms[:,0]*norms[:,1]))-1.e-12
    require(h>1.e-12,'direction unresolved')
    w=(l+t)/(u+t)
    R=max(1.,np.max(w[1:]/w[:-1]),1/w[-1]**2)*PAD
    return np.sqrt((R*(2-h)+h)/h)*PAD


def gap(S,C,B,L,H,lam,A,lo,D,theta):
    """Spatial errors evaluated on actual, already rotated binary64 factors."""
    n,m=S.shape
    # D[0]=L, D[j]=D[j-1]-A D[j-1]/theta[j-1] in ideal arithmetic.
    # All measured residuals are normed before division by the relevant floor.
    src=norm(B-S@C,axis=0)*(1+3*U)+(m+3)*U*(norm(S,axis=0)@abs(C))+TINY
    zero=np.sum(src/col_floor(C/lam[:,None]))/lo
    mag=norm(S)
    sparse_mag=norm(abs(A)@abs(S))
    RH=norm(L)*norm(H)
    E=A@S-S*lam[None,:]-L@H
    graph=(norm(E)*(1+4*U)+U*(7*sparse_mag+4*norm(S*lam)+6*RH)+TINY)/lo
    f=0.
    for X,Y,t in zip(D[:-1],D[1:],theta):
        v=norm(abs(A)@abs(X))
        cost=norm(X-A@X/t-Y)*(1+4*U)+U*(3*norm(X)+10*v/t)+TINY
        f+=cost
    iso=np.max(np.sum(abs(S.T@S-np.eye(m))+(n+5)*U*np.outer(norm(S,axis=0),norm(S,axis=0)),axis=1))*PAD
    require(iso<.01,'lift conditioning')
    return NS(zero=zero*PAD,graph=graph*PAD,filter=(f*norm(H)/lo+TINY)*PAD,iso=iso)


def gram_upper(X,K):
    """Upper bound on ||X K||_2 at every node for a tall X of width two.
    K is taken as exact here. Actual uncertainty in K is charged separately.
    """
    a=K.transpose(0,2,1)@(X.T@X)@K
    xx,yy=a[:,0,0],a[:,1,1]
    xy=.5*(a[:,0,1]+a[:,1,0])
    lam=.5*(xx+yy+np.sqrt((xx-yy)**2+4*xy**2))
    pad=2.e-9*norm(X)**2*np.sum(K*K,axis=(1,2))+TINY
    return np.sqrt(np.maximum(lam,0.)+pad)*PAD


def nodes_checked(C,lam,H,D,theta,t,lo):
    m=len(lam)
    z=C[None,:,:]/(lam[None,:,None]+t[:,None,None])
    J=np.linalg.inv(np.linalg.qr(z,mode='r'))
    require(np.max(abs(J))<1.e40 and np.all(np.isfinite(J)),'direction transform')
    W=z@J
    ew=9*U*norm(abs(z)@abs(J),axis=(1,2))+TINY
    # Uniform lower singular bound by Gershgorin on the two computed columns.
    selfgram=W.transpose(0,2,1)@W
    sl=np.minimum(selfgram[:,0,0],selfgram[:,1,1])-abs(selfgram[:,0,1])-1.e-12
    require(np.min(sl)>.8 and np.max(norm(W,axis=(1,2)))<2.,'unstable load combination')
    floor=np.sqrt(sl)-ew
    require(np.min(floor)>.8,'insufficient load resolution')
    K=H@W
    ek=norm(H)*ew+(m+4)*U*norm(abs(H)@abs(W),axis=(1,2))+TINY
    def envelop(X):
        num=gram_upper(X,K)+norm(X)*ek
        return (num/floor)/(lo+t)*PAD
    base=envelop(D[0])
    if len(theta):
        beta=np.prod(theta[None,:]/(t[:,None]+theta[None,:]),axis=1)
        corrected=envelop(D[-1])*beta*PAD
    else:corrected=base
    return corrected,base


def verify_space(A,B,lo,hi,z,loss=1.03):
    validate(A,B,lo,hi)
    lam,C,H,D,theta,S=z.lam,z.C,z.H,z.D,z.theta,z.S
    d=len(theta)
    m=len(lam)
    require(2<=m<=120 and 0<=d<=5 and C.shape==(m,2) and H.shape==(2,m) and
            S.shape==(len(B),m) and D.shape==(d+1,len(B),2),'shape')
    require(np.all(np.diff(lam)>=0) and min(np.r_[theta,lam])>=lo and
            max(np.r_[theta,lam])<=hi,'node enclosure')
    for X in [lam,C,H,D,theta,S]:
        require(X.dtype==np.float64 and (X.size==0 or np.max(abs(X))<=2.**40),'scale')
    require(np.max(abs(C))<=2.**32 and norm(D)<32 and norm(H)<4*hi,'factor range')
    g=gap(S,C,B,D[0],H,lam,A,lo,D,theta)
    t,infl=grid_checked(lam,theta,lo,hi,loss)
    r,base=nodes_checked(C,lam,H,D,theta,t,lo)
    # Verified elementary upper log via a positive atanh series after binary scaling.
    x=lam[-1]/lam[0]
    f,e=np.frexp(x)
    w=(2*f-1)/(2*f+1)
    logx=(int(e)-1)*.69314718056+2*sum(w**(2*k+1)/(2*k+1) for k in range(14))+1.e-12
    amp=np.sqrt(1+logx/3.14159265358**2)*PAD
    floor=np.sqrt(1-g.iso)/PAD-amp*(infl*max(base)+g.zero+g.graph)*PAD
    require(floor>.05,'no reference lower bound')
    spatial=amp*(infl*max(r)+g.zero+g.graph+g.filter)/floor*PAD
    direction=angle(C,lam)
    return NS(**vars(g),spatial=spatial,nodes=len(t),inflate=infl,peak=max(r),
              worst=t[np.argmax(r)],amp=amp,raw=max(base),floor=floor,angle=direction)


def total(z,g,err,base_err):
    # f(M_i)[j,0] belongs to [0,f(lam_i)] exactly.
    m,d=len(z.lam),len(z.theta)
    require(0<=err<.01 and 0<=base_err<.01,'scalar allowance')
    w=norm(z.S)*(base_err+(m+2*d+8)*U*(1+base_err))
    b=sum(norm(D)*norm(z.H)/theta for D,theta in zip(z.D[:-1],z.theta))
    corr=b*(err+(2*m+2*d+24)*U*(1+err))
    return (w+corr)*g.angle/g.floor*PAD+TINY


"""Certified directional transport of measured spatial errors.
No changes to the previous cycle's frozen policies."""
import sys
from pathlib import Path
ROOT68=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT68.parent/'FracFilter'))
from adapt67 import *
from verify67 import gap as old_gap


def inverse(C,lam):
    Z=C/lam[:,None]
    J=np.linalg.inv(np.linalg.qr(Z,mode="r"))
    require(np.max(abs(J))<1.e40,'unresolved inverse direction')
    W=Z@J
    ew=9*U*norm(abs(Z)@abs(J))+TINY
    M=W.T@W
    c=abs(M[0,1])+1.e-12
    require(min(M[0,0],M[1,1])-c>.8 and max(M[0,0],M[1,1])+c<1.2 and ew<.01,
            'inverse normalization')
    a=np.sqrt(min(M[0,0],M[1,1])-c)-ew
    b=np.sqrt(max(M[0,0],M[1,1])+c)+ew
    return NS(J=J,W=W,ew=ew,floor=a/PAD,norm=b*PAD)


def weighted_gap(A,B,lo,z,inv):
    S,C,H,D,lam,theta=z.S,z.C,z.H,z.D,z.lam,z.theta
    L=D[0]
    n,m=S.shape
    sn=norm(S,axis=0)
    src=(1+3*U)*norm(B-S@C,axis=0)+(m+3)*U*(sn@abs(C))+TINY
    E=A@S-S*lam-L@H
    # Per spectral mode, with no orthogonality assumption on L.
    mags=norm(abs(A)@abs(S),axis=0)
    cols=(norm(E,axis=0)*(1+4*U)+U*(7*mags+4*sn*lam+6*norm(L)*norm(H,axis=0))+TINY)*PAD
    zero=norm(inv.J,axis=1)@src/(lo*inv.floor)*PAD
    graph=(norm(inv.W,axis=1)@cols+norm(cols)*inv.ew)/(lo*inv.floor)*PAD
    naive=norm(cols)/lo*PAD
    f=0.
    for X,Y,t in zip(D[:-1],D[1:],theta):
        v=norm(abs(A)@abs(X))
        f+=norm(X-A@X/t-Y)*(1+4*U)+U*(3*norm(X)+10*v/t)+TINY
    iso=np.max(np.sum(abs(S.T@S-np.eye(m))+(n+5)*U*np.outer(sn,sn),axis=1))*PAD
    require(iso<.01,'lift conditioning')
    # The filter error acts only on H z_t. Use the uncorrected score times
    # the norm of a left inverse for L instead of the norm of the full H.
    G=L.T@L
    lmin=min(G[0,0],G[1,1])-abs(G[0,1])-2.e-9*norm(L)**2
    require(lmin>.7,'residual factor')
    return NS(zero=zero,graph=graph,filter=f/np.sqrt(lmin)*PAD,iso=iso,old=naive)


def verify68(A,B,lo,hi,z,loss=1.025):
    validate(A,B,lo,hi)
    lam,C,H,D,theta,S=z.lam,z.C,z.H,z.D,z.theta,z.S
    d=len(theta)
    m=len(lam)
    require(2<=m<=120 and 0<=d<=5 and C.shape==(m,2) and H.shape==(2,m) and
            S.shape==(len(B),m) and D.shape==(d+1,len(B),2),'shape')
    require(np.all(np.diff(lam)>=0) and min(np.r_[theta,lam])>=lo and
            max(np.r_[theta,lam])<=hi,'node enclosure')
    for X in [lam,C,H,D,theta,S]:
        require(type(X) is np.ndarray and X.dtype==np.float64 and (X.size==0 or np.max(abs(X))<=2.**40),'scale')
    require(np.max(abs(C))<=2.**32 and norm(D)<32 and norm(H)<4*hi,'factor range')
    col_floor(C/lam[:,None])
    inv=inverse(C,lam)
    g=weighted_gap(A,B,lo,z,inv)
    t,infl=grid_checked(lam,theta,lo,hi,loss)
    r,base=nodes_checked(C,lam,H,D,theta,t,lo)
    x=lam[-1]/lam[0]
    f,e=np.frexp(x)
    w=(2*f-1)/(2*f+1)
    logx=(int(e)-1)*.69314718056+2*sum(w**(2*k+1)/(2*k+1) for k in range(14))+1.e-12
    amp=np.sqrt(1+logx/3.14159265358**2)*PAD
    initial=amp*infl*max(base)*PAD
    floor=np.sqrt(1-g.iso)/PAD-(initial+g.zero+g.graph)*PAD
    require(floor>.05,'no reference lower bound')
    spatial=(amp*infl*max(r)+g.zero+g.graph+g.filter*initial)/floor*PAD
    direction=angle(C,lam)
    return NS(**vars(g),spatial=spatial,nodes=len(t),inflate=infl,peak=max(r),
              worst=t[np.argmax(r)],amp=amp,raw=max(base),floor=floor,angle=direction)


def certify68(A,B,lo,hi,z,loss=1.025):
    g=verify68(A,B,lo,hi,z,loss)
    plan=online67.prepare(z.lam,z.theta)
    g.online=total(z,g,plan.err,plan.base_err)
    g.total=max((g.spatial+g.online)*PAD,2.**-31)
    require(np.isfinite(g.total),'nonfinite certificate')
    return g,plan


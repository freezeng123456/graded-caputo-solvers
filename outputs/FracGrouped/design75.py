"""Rational Chebyshev proposals and separate exact checks for grouped poles."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
WORK=HOME.parents[1]/'work'/'cycle75'
for p in (HOME.parent/'FracComplex',WORK/'real'):sys.path.insert(0,str(p))
from complex74 import *
from scipy.special import expit
from math import prod


def nodes(l,h,k,groups,equalize=True):
    """Log-spaced paired initial guess. Newton on the rational Chebyshev phases."""
    r=l/h
    a=(np.arange(k)+.5)/k
    dn=ellipj(ellipkm1(r*r)*np.minimum(a,1-a),1-r*r)[2]
    x=np.where(a<.5,l/dn,h*dn)
    # Equal counts except for rounding. Sites remain in increasing order.
    idx=np.rint(np.arange(groups+1)*k/groups).astype(int)
    m=np.diff(idx)
    require(min(m)>0,'empty group')
    G=np.repeat(np.eye(groups),m,axis=0).T/m[:,None]
    if equalize:
        q=np.log((x-l)/(h-x))
        target=(np.arange(k)+.5)*np.pi
        for it in range(12):
            x=l+(h-l)*expit(q)
            s=np.exp(G@np.log(x))
            d=.5*(q[:,None]-np.log((l+s)/(h+s)))
            res=(2*np.arctan(np.exp(d)))@m-target
            if max(abs(res))<2.e-12:break
            slope=m/(2*np.cosh(d))
            r=slope.sum(axis=1)
            # (diag(r)−T H)*dq=res, solve the small Schur complement.
            T=slope/r[:,None]*(s/(l+s))*((h-l)/(h+s))
            H=G*((x-l)/x)*((h-x)/(h-l))
            v=res/r
            q-=v+T@la.solve(np.eye(groups)-H@T,H@v,check_finite=False)
    require(x.dtype==np.float64 and x.shape==(k,) and np.all(np.diff(x)>0)
            and x[0]>l and x[-1]<h,'site proposal')
    s=np.exp(G@np.log(x))
    return x,s,idx


def certify(x,y,idx):
    blocks=[]
    maxK=1.
    inflation=F(1)
    for s,i,j in zip(y,idx[:-1],idx[1:]):
        group=x[i:j]
        require(group[-1]<=32.*group[0],'width')
        # Downward proposal only. Exact dyadic products verify both sides.
        p=F(float(s*(1.-2.**-44)))
        small=sorted([F(a) for a in group if a<p])
        large=sorted([F(a) for a in group if a>=p])
        seq=[]
        val=F(1)
        while small or large:
            j=next((j for j,v in enumerate(small) if val*v>=p),None)
            if j is not None:v=small.pop(j)
            else:
                require(len(large)>0,'pole')
                v=large.pop()
            val=val*v/p
            require(1<=val<=33,'prefix')
            maxK=max(maxK,float(val))
            seq.append(float(v))
        inflation*=val
        blocks.append((float(p),np.array(seq)))
    require(inflation<=F(100000001,100000000),'pole rounding')
    # Start with high groups to attenuate high eigenmodes early.
    return blocks[::-1],maxK


def peak75(x,s,l,h):
    """Envelope on the interval with a derivative check in each gap."""
    x=np.sort(x)
    require(2<=len(x)==len(s)<=80 and np.min(s)>=1. and np.max(s)<=h
            and x[0]>l and x[-1]<h and np.all(np.diff(x)>0),'product domain')
    L=x[:-1].copy()
    H=x[1:].copy()
    def deriv(v):
        t=v[:,None]
        a=(t*(x+s))/((t-x)*(t+s))
        return np.sum(a,axis=1),np.sum(abs(a),axis=1)
    with np.errstate(divide='raise',invalid='raise',over='raise'):
        for _ in range(31):
            mid=.5*(L+H)
            inc=deriv(mid)[0]>0.
            L=np.where(inc,mid,L)
            H=np.where(inc,H,mid)
        q=(L+H)*.5
        require(np.all((x[:-1]<q)&(q<x[1:])),'stationary point')
        a,b=deriv(q)
        e=(abs(a)+1.e-12*b)*(x[1:]/x[:-1])*PAD
        require(np.max(e)<.25,'derivative residual')
        t=np.r_[l,q,h][:,None]
        v=np.cumprod(abs(t-x)/(t+s),axis=1)
        require(np.min(v)>1.e-175 and np.max(v)<1.e150,'range')
        return max(v[:,-1]/(1.-np.r_[0.,e,0.]))*PAD


def design(l,h,groups=6,budget=7.5e-7,equalize=True):
    for k in range(max(4,groups),81):
        # Only a lower prefilter. No guarantee relies on the special functions.
        if np.log(4*h/l)*np.log(2/budget)*2/np.pi**2>k+1.:continue
        x,y,idx=nodes(l,h,k,groups,equalize)
        s=np.repeat(y,np.diff(idx))
        proposal=np.max(np.abs(np.prod((np.r_[l,h][:,None]-x)/(np.r_[l,h][:,None]+s),axis=1)))
        if proposal>budget*1.01:continue
        blocks,amp=certify(x,y,idx)
        xx=np.concatenate([r for w,r in blocks])
        ss=np.concatenate([np.full(len(r),w) for w,r in blocks])
        require(len(xx)==k and np.array_equal(np.sort(xx),x),'site coverage')
        rho=peak75(xx,np.sort(ss),l,h)
        if 0.<rho<=budget:
            return NS(k=k,x=xx,s=ss,blocks=blocks,amp=amp,rho=rho)
    raise ArithmeticError('degree cap')


if __name__=='__main__':
    for groups in [6,7,8,9]:
        try:
            t=cpu()
            d=design(17,2**28,groups)
            print(groups,d.k,d.rho,d.amp,cpu()-t,[round(max(b)/min(b),3) for p,b in d.blocks])
        except Exception as e:print(groups,str(e))


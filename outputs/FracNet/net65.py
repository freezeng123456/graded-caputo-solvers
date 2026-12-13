"""Finite test of every nonnegative shifted inverse from SPD partial data.

The sample theorem is exact arithmetic. The implementation uses ordinary
floating arithmetic and reports a numerical bound, not an interval enclosure.
"""
import numpy as np
import scipy.linalg as la
from time import process_time


def phase_grid(nodes,lo,hi,loss=1.08):
    """Compute a grid for q=s² using a monotone upper bound on phase gaps.
    Grid density is a performance choice. Recompute the actual largest phase gap."""
    z=.5*np.log(nodes/lo)
    b=.5*np.log(hi/lo)
    total=len(z)*2*np.pi+4*np.sqrt(2.)*(np.pi/2+b/2)
    if not (loss>1 and lo>0 and hi>lo):
        raise ValueError('Invalid parameters')
    def phase(x):
        x=x[:,None]
        base=4*np.arctan(np.exp(x-z)).sum(axis=1)
        x=x[:,0]
        # Integrated quartic bound after taking the chord at any maximizing point.
        quartic=np.where(x<=0,np.arctan(np.exp(x)),
                          np.where(x<=b,np.pi/4+x*.5,np.arctan(np.exp(x-b))+b*.5))
        return base+4*np.sqrt(2.)*quartic
    n=int(np.ceil(total/(4*np.arccos(1/loss))))
    cutoff=np.log(1200*(1+len(z)))
    rough=np.linspace(-cutoff,b+cutoff,int(18*(2*cutoff+b))+2)
    y=phase(rough)
    x=np.interp(total*(np.arange(n)+.5)/n,y,rough)
    # Any grid works if the a posteriori gap is small. End distances count twice.
    pos=phase(x)
    gap=max(2*pos[0],2*(total-pos[-1]),np.max(np.diff(pos)))
    if gap>=2*np.pi: raise ArithmeticError('Grid too coarse')
    return lo*np.exp(2*x),1/np.cos(gap*.25)


class Endpoints:
    def __init__(self,Aminus,Aplus,B,k,lo,hi):
        self.lo,self.hi=lo,hi
        self.B=B
        self.k=k
        self.delta=.5*(Aplus-Aminus)[-k:,-k:]
        L,U=la.eigh(Aminus)
        M,V=la.eigh(Aplus)
        self.nodes=np.r_[L,M]
        self.out=np.hstack((U,V))
        self.weights=self.out.T@B
        self.lift=None
        self.tails=(U[-k:],V[-k:])
        self.sq=self.weights[:,:,None]*self.weights[:,None,:]

    def ratios(self,q):
        """Compute the all-direction radius / rms endpoint norm via small Grams."""
        q=np.asarray(q)
        P=1./(q[:,None]+self.nodes)
        m=len(self.nodes)//2
        U,V=self.tails
        k=self.k
        p=self.B.shape[1]
        G=.5*((P*P)@self.sq.reshape(2*m,-1)).reshape(-1,p,p)
        # Factored inverse difference avoids subtracting nearly equal endpoints.
        R=P[:,:m]@(U.T[:,:,None]*self.weights[:m,None,:]).reshape(m,-1)
        T=P[:,m:]@(V.T[:,:,None]*self.weights[m:,None,:]).reshape(m,-1)
        R=R.reshape(-1,k,p)
        T=T.reshape(-1,k,p)
        H=R.transpose(0,2,1)@(self.delta@T)
        H=.5*(H+H.transpose(0,2,1))
        h=.5*(self.hi-self.lo)/((self.lo+q)*(self.hi+q))
        if p==1:
            score=H[:,0,0]/G[:,0,0]
        else:
            eig=np.linalg.eigvalsh(G)
            bad=eig[:,0]<=1e-6*eig[:,-1]
            chol=np.empty_like(G)
            if np.any(~bad): chol[~bad]=np.linalg.cholesky(G[~bad])
            if np.any(bad):
                stack=(P[bad,:,None]*self.weights)/np.sqrt(2.)
                chol[bad]=np.linalg.qr(stack,mode='r').transpose(0,2,1)
            W=np.linalg.inv(chol)
            score=np.linalg.eigvalsh(W@H@W.transpose(0,2,1))[:,-1]
        return np.sqrt(h*np.maximum(score,0.))

    def certify(self,loss=1.08):
        q,factor=phase_grid(self.nodes,self.lo,self.hi,loss)
        q=np.r_[0.,q]
        score=self.ratios(q)
        j=int(np.argmax(score))
        peak=score[j]
        s=factor*peak
        if s>=1/np.sqrt(2.):
            rho=1.
        else:
            rho=s/np.sqrt(1-s*s)
        amp=np.sqrt(1+np.log(self.hi/self.lo)/np.pi**2)
        self.scale=1-rho*rho
        self.rho=rho
        return dict(nodes=len(q),inflation=factor,peak=peak,worst=q[j],shift_bound=rho,
                    uniform=(1. if rho==1 else rho*amp),lower_if_spare=peak/np.sqrt(1+peak*peak))

    def query(self,alpha,q):
        if not 0<=alpha<=1 or q<0: raise ValueError('Invalid request')
        if alpha==0: return self.B/(1+q)
        return self.out@((.5*self.scale/(q+self.nodes**alpha))[:,None]*self.weights)


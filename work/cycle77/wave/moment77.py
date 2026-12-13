"""Test an equal-multiplicity moment compression with exact scalar validation."""
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import root
from scipy.integrate import solve_ivp
from fractions import Fraction as F
import wave77 as wave


def merge(t,n):
    # There are d+1 sorted nodes for odd d. Adjacent pairs move inward.
    d=len(t)-1
    a,b=(t[0]+t[-1])/2,(t[-1]-t[0])/2
    z=(t-a)/b
    deriv=cheb.chebder(np.eye(d+1),axis=0)
    def V(x):
        return cheb.chebvander(x,d)[:,1:]
    def grad(x):
        return cheb.chebval(x,deriv)[1:,:]
    rhs=n@V(z)
    v=1/(n*np.prod(z[:,None]-z[None,:]+np.eye(d+1),axis=1))
    guess=np.argsort((z[1::2]-z[::2])/(v[1::2]-v[::2]))
    for pair in guess:
        j=2*pair
        nx=np.delete(n,j+1)
        nx[j]+=n[j+1]
        init=np.delete(z,j+1)
        init[j]=(n[j]*z[j]+n[j+1]*z[j+1])/nx[j]
        ans=root(lambda x:nx@V(x)-rhs,init,jac=lambda x:grad(x)*nx,
                 options={'xtol':1.e-12})
        x=ans.x
        if (np.max(np.abs(ans.fun))<2.e-11 and np.max(np.abs(x))<1+1.e-11
                and np.min(np.diff(x))>0):
            return a+b*x,nx
    # The cheap proposal missed. Continue to the collision in regularized
    # pair coordinates, then polish the surviving moment equations.
    ni,nj=n[::2],n[1::2]
    nm=ni+nj
    def decode(y):
        center,g2=np.split(y,2)
        gap=np.sqrt(np.maximum(0.,g2))
        return np.column_stack([center-gap*nj/nm,center+gap*ni/nm]).ravel()
    def flow(t,y):
        x=decode(y)
        dif=x[:,None]-x[None,:]
        cond=np.arange(len(x))//2
        F=1/np.prod(np.where(cond[:,None]==cond[None,:],1.,dif),axis=1)
        mean=(F[::2]-F[1::2])/np.maximum(1.e-12,(x[1::2]-x[::2]))/nm
        width=-2*(F[::2]/ni+F[1::2]/nj)
        return np.r_[mean,width]/np.max(-width)
    def event(t,y):
        return min(y[len(y)//2:])
    event.terminal=True
    y0=np.r_[(z[::2]*ni+z[1::2]*nj)/nm,(z[1::2]-z[::2])**2]
    sol=solve_ivp(flow,(0,5),y0,events=event,rtol=2.e-9,atol=1.e-11)
    y=sol.y[:,-1]
    i=np.argmin(y[len(y)//2:])*2
    xx=decode(y)
    xx[i]=(xx[i]*n[i]+xx[i+1]*n[i+1])/(n[i]+n[i+1])
    nx=np.delete(n,i+1)
    nx[i]+=n[i+1]
    ans=root(lambda x:nx@V(x)-rhs,np.delete(xx,i+1),jac=lambda x:grad(x)*nx,
             options={'xtol':1.e-12})
    if max(abs(ans.fun))>2.e-11 or max(abs(ans.x))>1+1.e-11 or min(np.diff(ans.x))<=0:
        raise ArithmeticError('no admissible merge found')
    return a+b*ans.x,nx


def compress(h,d):
    assert d%2==1
    t,n=np.unique(h,return_counts=True)
    while len(t)>d:
        indices=np.rint(np.linspace(0,len(t)-1,d+1)).astype(int)
        u,m=merge(t[indices],n[indices])
        t,n=np.r_[np.delete(t,indices),u],np.r_[np.delete(n,indices),m]
        idx=np.argsort(t)
        t,n=t[idx],n[idx]
    return np.repeat(t,n)


def polynomial(h,h0):
    c=[F(1)]
    for t in h:
        q=(F(float(t))-F(h0))/(F(float(t))+F(h0))
        out=[x*(1+q*q) for x in c]+[F(0)]
        for k,x in enumerate(c):
            out[abs(k-1)]+=q*x
            out[k+1]+=q*x
        c=out
    return c


def corrected(h,d):
    h0=.75
    beta=(h-h0)/(h+h0)
    z=compress(beta,d)
    hh=h0*(1+z)/(1-z)
    c1,c2=polynomial(h,h0),polynomial(hh,h0)
    den=min(sum(c2),sum(x*(-1)**j for j,x in enumerate(c2)))
    err=sum(abs(x-y) for x,y in zip(c1,c2))/den
    q=max(abs(beta))
    tail=4*len(h)*q**(d+1)/((d+1)*(1-q))
    print('moment compression, multiplicities',np.unique(hh,return_counts=True)[1],
          'ideal log tail %.5g, verified scalar %.10g'%(tail,float(err)))
    assert den>0 and err<F(1,4000000)
    def factor(x):
        return cheb.chebval((x*h0**2-1)/(x*h0**2+1),list(map(float,c1)))/cheb.chebval(
                           (x*h0**2-1)/(x*h0**2+1),list(map(float,c2)))
    return hh,factor,float(err)


if __name__=='__main__':
    rng=np.random.default_rng(761320)
    h=rng.permutation(np.arange(64.,128.)/128)
    A=wave.pde(rng,13)
    B=rng.standard_normal((A.shape[0],2))
    c=rng.standard_normal((len(h),2))
    wave.correction=corrected
    wave.test(A,B,h,c,9)
    wave.test(A,B,h,c,11)

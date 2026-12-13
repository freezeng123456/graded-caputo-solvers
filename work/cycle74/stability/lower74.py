"""Verify lower bounds on amplification, using rational arithmetic.

Float operations propose one rational tau and the integer bound. The proof
uses exact fractions, alternating arctangent and positive logarithm series.
Only the scalar spectral ratio is needed. No test data are read.
"""
from fractions import Fraction as Q
from math import atan, exp, isqrt, log, pi, sqrt


def root_upper(x):
    # Square root rounded upwards to a multiple of 10**-24.
    p=10**24
    return Q(1+isqrt((p*p*x.numerator)//x.denominator),p)


def atan_sum(x,n):
    # n is the last index, zero-based. Even n gives an upper bound.
    assert 0<x<=1
    return sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(n+1))


# pi/4 = 4 atan(1/5) - atan(1/239).
PI_LO=16*atan_sum(Q(1,5),19)-4*atan_sum(Q(1,239),6)


def series(y,n=30):
    # ln(y)=2 atanh((y-1)/(y+1)).
    assert 1<=y<=2
    t=(y-1)/(y+1)
    assert isinstance(t,Q)
    lo=2*sum(t**(2*j+1)/(2*j+1) for j in range(n))
    return lo,lo+2*t**(2*n+1)/((2*n+1)*(1-t*t))


L2,U2=series(Q(2))


def log_bounds(x):
    assert isinstance(x,Q) and x>=1
    n=0
    while x>=2:
        n+=1
        x/=2
    lo,hi=series(x)
    return n*L2+lo,n*U2+hi


def propose(kappa,eps):
    k=float(kappa)
    r=atan(1/sqrt(k))/pi
    w=.5-2*r
    p=max(.5*w*log(2),.5*log(2)+r*(.5*log(k)-log(k+1)-1))
    d=1+1/sqrt(k+1)
    t=(sqrt(w*w*d*d+8*(1+w)*(1-w))-w*d)/(4*(1+w))
    tau=Q(round(t*10**6),10**6)
    b=tau*(exp((w*log(1/eps)+p-log(2*(1+d*tau+2*tau*tau)))/(1-w))-1)
    return tau,Q(int(1000*b),1000)


def verify(k,eps,tau,n):
    if not __debug__: raise RuntimeError('assertions required')
    assert all(isinstance(x,Q) for x in (k,eps,tau))
    assert k>=4 and 0<eps<1 and tau>0 and isinstance(n,(int,Q)) and n>=0
    r=atan_sum(root_upper(1/k),32)/PI_LO
    r=Q(1+int(r*10**24),10**24)
    w=Q(1,2)-2*r
    assert 0<w<Q(1,2)
    p=max(w*L2/2,L2/2-r*(1+log_bounds(k+1)[1]-log_bounds(k)[0]/2))
    d=1+root_upper(1/(k+1))
    M=1+d*tau+2*tau*tau
    left=w*log_bounds(1/eps)[0]+p-log_bounds(2*M)[1]
    right=(1-w)*log_bounds(1+n/tau)[1]
    assert left>right, (k,n,float(left-right))
    return (Q(n-1)-eps)/2


if __name__=='__main__':
    eps=Q(1,10**6)
    print('kappa,tau,strict_total_lower,strict_paid_lower')
    for k in map(Q,[4,10,30,64,100,256,1000,10**4,10**5,10**6,10**7,Q(2**28,17)]):
        tau,n=propose(k,eps)
        paid=verify(k,eps,tau,n)
        print(f'{k},{tau},{int(n)},{int(paid)}')

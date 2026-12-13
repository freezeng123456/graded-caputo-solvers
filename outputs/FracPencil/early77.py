"""Certified finite-pole bounds for L1 on integer power grids t_j=(j/N)^g."""
from chain77 import *
from design75 import design
from math import inf,nextafter
import json


def up(x):
    return nextafter(float(x.upper()),inf)


def down(x):
    return nextafter(float(x.lower()),-inf)


def positive_power(x,t):
    if x==0:return arb(0)
    return arb(int(x))**t


def grid(n,g,beta,length):
    """First length steps in the Euclidean coordinates sqrt(H)."""
    if not (isinstance(n,int) and isinstance(g,int) and 1<=g<=100 and
            0<beta<1 and 1<=length<=n):raise ValueError('grid')
    b=scalar(beta)
    p=1-b
    y=[j**g for j in range(length+1)]
    steps=[v-u for u,v in zip(y,y[1:])]
    D=arb_mat(length,length)
    a=arb(n)**(g*b)/(1+p).gamma()
    for i in range(length):
        v=y[i+1]
        row=[positive_power(v-y[j],p) for j in range(i+2)]
        weight=[(row[j]-row[j+1])/steps[j] for j in range(i+1)]
        weight.append(arb(0))
        for j in range(i+1):
            D[i,j]=a*(weight[j]-weight[j+1])*(arb(steps[i])/steps[j]).sqrt()
    return D


def weights(n,g,beta,uniform=False):
    """Return only the prefix where q_j>1. q outside is identically 1."""
    if not (isinstance(n,int) and isinstance(g,int) and n>=1 and 1<=g<=100 and 0<beta<1):
        raise ValueError('domain')
    if g<=2:return []
    K=min(n,2*g+2)
    b=scalar(beta)
    p=1-b
    q=[]
    base=arb(1)
    for j in range(K-1,0,-1):
        t=j**g
        dt=t-(j-1)**g
        r=arb((j+1)**g-t)/dt
        u=arb(dt)/t
        if uniform:
            z=(1+r)/4 if j==1 else (1+7*(r-1)/12)/(1+u)
        else:
            # s_k exactly in real arithmetic, with high-precision enclosure.
            s=arb(dt)**b*(arb(t)**p-positive_power(t-1,p))
            a=(r**p-1).upper()
            c=(p*(arb(1)/2+b/12)*(r-1)).upper()
            delta=c if c<a else a
            z=(1+delta)/(1+s)
        if not z.is_finite():raise ArithmeticError('weight')
        if z.upper()>1:base=(base*z.upper()).upper()
        if base>1:q.append(base)
    return q[::-1]


def finite(D,poles,q):
    # D has been conjugated to physical coordinates. Missing weights are one.
    n=D.nrows()
    W=arb_mat(n,n)
    for i,u in enumerate(q):W[i,i]=u-1
    C=[cayley(D,v) for v in poles]
    B=product(C)
    s=arb(1)
    excess=arb(0)
    for i,u in enumerate(q):
        for z in C:s*=z[i,i]**2
        v=q[i+1] if i+1<len(q) else arb(1)
        excess+=q[0]*(1/v-1/u)*(1-s)
    upper=(1+largest(W-B.transpose()*W*B)).sqrt()
    cheap=(1+excess).sqrt()
    lowerfull=lower(B.transpose()*B)
    lo=upper_max(arb(1),lowerfull)
    for z in C:lo=upper_max(lo,lower(z.transpose()*z))
    return NS(scalar_lower=down(lo.sqrt()),upper=up(upper),det=up(cheap),
              weight=up(q[0].sqrt()) if q else 1.,block=len(q),t=D.nrows())


def bound(n,g,beta,poles,uniform=False):
    tick=cpu()
    q=weights(n,g,beta,uniform)
    if q:
        result=finite(grid(n,g,beta,len(q)),poles,q)
    else:
        result=NS(scalar_lower=1.,upper=1.,det=1.,weight=1.,block=0,t=0)
    result.cpu=cpu()-tick
    return result


def exact_demo():
    for g,n in [(10,2),(10,5),(12,6)]:
        b=F(1,2)
        D=grid(n,g,b,n)
        q=weights(n,g,b)
        for v in [[1,2,4],[17,36,80,190,300]]:
            poles=list(map(arb,v))
            z=finite(D,poles,q)
            e=solve(D,poles)
            record=dict(n=n,g=g,p=v,**vars(z),low=down(e.low),high=up(e.high),
                        proposed=e.proposal,status=e.status,solve=e.optimization,verify=e.check)
            assert z.scalar_lower<=record['high'] and record['low']<=min(z.upper,z.det,z.weight)
            print(json.dumps(record),flush=True)


def table():
    d=design(17,2**28)
    for g in [2,6,10,14]:
        for a in [F(1,2),F(1)]:
            p=[arb(float(x))**scalar(a) for x in d.x]
            for N in (32,128,512,2048,8192):
                r=bound(N,g,F(1,2),p)
                print(json.dumps(dict(g=g,a=str(a),n=N,count=d.k,**vars(r))),flush=True)


if __name__=='__main__':
    if 'table' in sys.argv:table()
    else:exact_demo()

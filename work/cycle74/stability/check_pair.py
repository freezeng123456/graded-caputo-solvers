"""Arb regression for the real Schur-flow extension and the Clark pair.

Uses direct complex partial fractions, unrelated to the dense residue fit.
No sampled number serves as a bound on a continuum.
"""
import numpy as np
from flint import arb, acb, ctx
from clark import poles


def pair_case(k):
    l,u=17,2**28
    # Avoid exact sites at the test endpoints.
    sites=np.geomspace(18.,2**27,k)
    X=list(map(lambda a:arb(float(a)),sites))
    p=poles(sites,l)
    Y=[]
    for j,(t,d) in enumerate(zip(p.y,p.dy)):
        ball=arb(float(t),float(d))
        for _ in range(5):
            mid=ball.mid()
            diff=sum((mid/x).atan() for x in X)-(j*2+1)*arb.pi()/2
            slope=sum(x/(x*x+ball*ball) for x in X)
            ball=mid-diff/slope
        Y.append(ball)
    residues=[]
    for j,x in enumerate(X):
        a=2*x
        for h,v in enumerate(X):
            if h!=j:
                a*=(v+x)/(v-x)
        residues.append(a)
    # A pole row is formed independently by clearing the nodal denominator.
    rows=[]
    for y in Y:
        slope=sum(2*x/(x*x+y*y) for x in X)
        rows.append([r/(slope*acb(-x,-y)) for x,r in zip(X,residues)])
    top,condition=0.,0.
    for num,den in ((0,1),(1,64),(1,3),(1,2),(9999,10000),(1,1)):
        a=arb(num)/den
        for z in (acb(0),acb(1,2),acb(0,-3),acb(0,60000),acb(0,1<<32)):
            f=[1/(x**a+z) for x in X]
            c=[(sum(u*v for u,v in zip(row,f)),
                sum(u.conjugate()*v for u,v in zip(row,f))) for row in rows]
            for q in (l,70000,u):
                B=arb(1)
                for x in X:
                    B*=(x-q)/(x+q)
                yscale=arb(q)**a+z
                total=acb(0)
                for j,((cp,cn),t) in enumerate(zip(c,Y)):
                    total+=cp/acb(q,t)+cn/acb(q,-t)
                    ratio=(abs(cp)+abs(cn))*abs(yscale)/(2*float(p.amp[j])*abs(acb(q,t)))
                    assert ratio<1
                    condition=max(condition,float(ratio))
                ratio=abs(1-total*yscale)*abs(1+B)/(2*abs(B))
                # Equality is attained at zero shift, so permit an Arb radius.
                assert ratio<1+arb('1e-65')
                top=max(top,float(ratio))
    return top,condition


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    ctx.prec=380
    print('sites,scalar_ratio,pair_ratio')
    for k in (4,62):
        print(k,*pair_case(k),sep=',')

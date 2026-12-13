"""Synthetic diagonal and complex near-dependent histories. No held-out data."""
from pathlib import Path
from decimal import Decimal as D,getcontext
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'outputs'/'FracL1'))
import caputo78 as c
from scipy.sparse import diags
from fractions import Fraction as F
import numpy as np
import complex74 as z
getcontext().prec=180

def dec(x):
    a=F(x)
    return D(int(a.numerator))/D(int(a.denominator))

def inverse(q):
    a,b,d,e=q.flat
    return np.array([[e,-b],[-d,a]],dtype=object)/(a*e-b*d)

def checkanchors(p,t,B):
    """For each order-one probe compare distances to exact rational distances."""
    L=B.astype(object)@inverse(p.back)
    s=np.zeros((p.k,2))
    h=int(t[-1])
    rr=[]
    for w in (.5,.25,.75,.125,.375,.625,.875):
        v=float(17*(h/17)**w)
        U=z.query(p,1,v).real
        X=L/np.array([int(x)+F(v) for x in t],dtype=object)[:,None]
        M=X.T@X
        try:d=z.lower(U,np.zeros(2))/((1+p.total)*z.PAD)
        except ArithmeticError:continue
        for j,x in enumerate(d):
            true=M[j,j]-M[0,1]**2/M[1-j,1-j]
            assert F(x)**2<true
            rr.append(float(F(x)**2/true)**.5)
        s=np.maximum(s,np.minimum(17+v,p.sites*(1+v/h))[:,None]*d/z.PAD)
    old=p.stats['assembly']/((p.k+600)*z.U)*z.PAD
    new,count,elapsed=c.anchors(p,17,h,old,0.)
    print('anchor ratio',max(rr),'checks',len(rr),'amplification',old,new,'queries',count)
    assert new<=z.charge(z.norms(p.W),s)*z.PAD

def histories(t,B,n,g):
    h=int(t[-1])
    table=c.fit(diags(t,format='csr',dtype=float),B,17,h,n,g)
    print('grid',n,g,'metric',table.stats['metric'],'bound',table.stats['total'],'anchors',table.stats['anchors'])
    # Decimal Gauss-Legendre pi and exact integer mesh powers.
    a,b,u,w=D(1),D(.5).sqrt(),D(.25),1
    for _ in range(9):
        m=(a+b)/2
        b=(a*b).sqrt()
        u-=w*(a-m)**2
        a=m
        w*=2
    gamma=(a+b)/(4*u.sqrt())
    q=[D(j**g)/D(n**g) for j in range(n+1)]
    tau=[b-a for a,b in zip(q,q[1:])]
    mat=[]
    for i in range(n):
        a=[((q[i+1]-q[j]).sqrt()-(q[i+1]-q[j+1]).sqrt())/tau[j]/gamma for j in range(i+1)]+[D(0)]
        mat.append([x-y for x,y in zip(a,a[1:])])
    K=int(B[0,1])
    C=np.zeros((n,2),complex)
    for i in range(1,n):
        C[i]=((-K+(-1.)**i*((i-1)%3)*2**-8+1j*K),1.-1j)
        if i%3==1:C[i]*=2**-90
    for f in [F(0),F(1,2**85),F(1,3),F(2,3),1-F(1,2**100),F(1)]:
        y=table.evaluate(f,C)
        err=[D(0)]*n
        den=[D(0)]*n
        for part in ('real','imag'):
            for l,x in enumerate(t):
                p=D(int(x))**dec(f)
                r=[]
                for i in range(n):
                    load=sum(int(k)*dec(j) for k,j in zip(B[l],getattr(C[i],part)))
                    v=(load-sum(q*z for q,z in zip(mat[i],r)))/(p+mat[i][i])
                    r.append(v)
                    err[i]+=tau[i]*(v-dec(getattr(y.Y,part)[l,i])*dec(y.scale))**2
                    den[i]+=tau[i]*v**2
        assert err[0]==0 and den[0]==0
        actual=max((sum(err[:j])/sum(den[:j])).sqrt() for j in range(2,n+1))
        print(str(f),float(actual),float(actual/dec(y.bound)))
        assert actual<dec(y.bound)

if __name__=='__main__':
    t=np.array([17,2**14,2**28])
    K=2**44
    B=np.array([[1,K],[1,K+1],[0,1]],dtype=np.int64)
    A=diags(t,format='csr',dtype=float)
    p=c.bank78.grouped(A,B,17,int(t[-1]),7.25e-7)
    checkanchors(p,t,B)
    for n,g in [(12,1),(12,10),(12,14)]:
        try:histories(t,B,n,g)
        except ArithmeticError as er:print('refuse',str(er)[:180])

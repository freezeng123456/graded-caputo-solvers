from history76 import *
import bench74,json

def schedules(n):
    return [np.ldexp(np.ones(n),np.arange(n)%6-14),
        np.r_[np.full(n//2,2.**-40),np.full(n-n//2,2.**-4)],
        np.ldexp(np.ones(n),np.arange(n)%2*50-40)]

def grid(tiny=False):
    if not tiny:return bench74.instance(0,True)
    from scipy.sparse import diags
    A=diags([18,2**28,123,960,400,417],dtype=float,format='csr')
    b=2**46
    B=np.array([[b,3*b+1],[b,3*b-2]]+[[0,0]]*4,dtype=np.int64)
    return NS(A=A,B=B,l=17,h=2**28,c=np.array([3,-1]))

def run():
    prepare()
    for tiny in (True,False):
        d=grid(tiny)
        p=fit(d.A,d.B,d.l,d.h)
        for i,tau in enumerate(schedules(128)):
            c=np.array([d.c*(-1)**j for j in range(len(tau))],float)
            c[:2]=0
            for a in [F(0),F(1,3),F(1)]:
                r=p.evaluate(a,tau,c)
                e=p.evaluate(a,tau,c,'dd')
                assert r.scale==e.scale
                row=dict(grid=tiny,idx=i,a=str(a),bound=r.bound,fast=r.stats['fast'],mode=r.stats['kernel'],
                        discrepancy=np.max(abs(r.Y-e.Y))/np.max(abs(e.Y)))
                if tiny:
                    from decimal import Decimal as D,getcontext
                    getcontext().prec=100
                    err=np.zeros(len(tau))
                    den=err.copy()
                    m=D(r.scale.numerator)/r.scale.denominator
                    for j,x in enumerate(d.A.diagonal()):
                        v=D(0)
                        q=D(float(x))**(D(a.numerator)/a.denominator)
                        for t,step in enumerate(tau):
                            dt=D(float(step))
                            b=sum(D(float(y))*int(z) for y,z in zip(c[t],d.B[j]))
                            v=(v+dt*b)/(1+dt*q)
                            diff=v-D(float(r.Y[j,t]))*m
                            err[t]+=float(dt*diff*diff)
                            den[t]+=float(dt*v*v)
                    row['maxprefix']=float(np.sqrt(np.max(np.cumsum(err)[2:]/np.cumsum(den)[2:])))
                    require(row['maxprefix']<=r.bound,'reference breach')
                print(json.dumps(row))

if __name__=='__main__':run()

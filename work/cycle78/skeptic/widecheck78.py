"""Independent Decimal L1 checks and exact chart corner tests for the wider kernel."""
from stress78 import *
from range78 import A,B,C
from functools import lru_cache

@lru_cache(None)
def direct(n,g):
    # Compute sqrt(pi)/2 by Gauss-Legendre, then difference L1 weights directly.
    a,b,u,w=D(1),D(.5).sqrt(),D(.25),1
    for _ in range(9):
        m=(a+b)/2
        b=(a*b).sqrt()
        u-=w*(a-m)**2
        a=m
        w*=2
    gamma=(a+b)/(4*u.sqrt())
    t=[D(i**g)/D(n**g) for i in range(n+1)]
    tau=[y-x for x,y in zip(t,t[1:])]
    mat=[]
    for i in range(n):
        a=[((t[i+1]-t[j]).sqrt()-(t[i+1]-t[j+1]).sqrt())/tau[j]/gamma for j in range(i+1)]+[D(0)]
        mat.append([x-y for x,y in zip(a,a[1:])])
    return tau,mat

def check(t,B,g,order,src,y,scale,bound):
    n=len(src)
    tau,mat=direct(n,g)
    err=[D(0)]*n
    den=[D(0)]*n
    for part in ('real','imag'):
        for l,x in enumerate(t):
            p=dec(x)**dec(order)
            r=[]
            for i in range(n):
                load=sum(int(k)*dec(j) for k,j in zip(B[l],getattr(src[i],part)))
                v=(load-sum(q*z for q,z in zip(mat[i],r)))/(p+mat[i][i])
                r.append(v)
                err[i]+=tau[i]*(v-dec(getattr(y,part)[l,i])*dec(scale))**2
                den[i]+=tau[i]*v**2
    worst=D(0)
    for i in range(1,n+1):
        e=sum(err[:i])
        d=sum(den[:i])
        if d==0: assert e==0
        else: worst=max(worst,(e/d).sqrt())
    assert worst<dec(bound)
    return float(worst)

def replay():
    t=[17,18,257]
    for n,g in [(2,1),(2,14),(16,14)]:
        p=c.fit(A,B,17,257,n,g)
        v=np.zeros((n,2))
        v[:len(C)]=C
        w=v[::-1].copy()
        variants=(v,v+1j*v,v+1j*w,w+1j*v,-w,w+1j*w,v*0.)
        count=0
        worst=0.
        for x in variants:
            high,dropped,scale=c.map_history(p.chart,x)
            assert not dropped
            for a in (F(0),F(1,3),1-F(1,2**100),F(1)):
                out=p.evaluate(a,x)
                assert out.stats['dropped']==0
                e=check(t,B,g,a,x,out.Y,out.scale,out.bound)
                worst=max(worst,e)
                count+=1
        print('replay',n,g,'cases',count,'prefixes',count*n,'worst',worst,'bound',out.bound,flush=True)

def edge():
    # Synthetic chart with tiny off-diagonals. The C75 proposal need not select it.
    h=1<<780
    chart=((h,2,-1,h),h)
    x=np.array([[1j,1.],[1.,-1j],[-1.,1j],[1j,-1.]])
    hi,dropped,m=c.map_history(chart,x)
    assert dropped==4 and m==2
    assert np.count_nonzero(abs(hi)==2.**-780)==4
    for r,part in enumerate((x.real,x.imag)):
        for i,(u,v) in enumerate(part):
            exact=(F(u)/2+F(v)/h,F(v)/2-F(u)/(2*h))
            for j,z in enumerate(exact):
                assert hi[2*r+j,i]==(float(z) if abs(z)>=F(1,h) else 0.)
    print('constructed chart boundary retained',np.count_nonzero(abs(hi)==2.**-780),'dropped',dropped,flush=True)
    # Isotropic synthetic spatial problem A=17 I, B=I. Let L be the
    # exact inverse of this chart so L times the chart equals B.
    grid=c.half78.grid(len(x),14)
    coeff=np.array(chart[0],dtype=object).reshape(2,2)/F(h)
    L=np.asarray(inverse(coeff),float)
    part=np.vstack([grid.evaluate(np.array([17.]),v) for v in hi])
    Y=L@part[:2]+1j*(L@part[2:])
    e=check([17,17],np.eye(2,dtype=int),14,F(1),x,Y,m,2*grid.bound())
    print('synthetic dropped chart plus scalar solve and inverse',e,flush=True)
    t=[1,17,2**28]
    B=np.ones((3,1),dtype=np.int64)
    for n,g in [(4,14),(128,14)]:
        grid=c.half78.grid(n,g)
        x=np.resize(np.array([1.,-1.,0.,1.])*2.**-780,n)
        out=grid.evaluate(np.asarray(t,float),x)
        e=check(t,B,g,F(1),x[:,None],out,F(1),grid.bound())
        print('scalar edge',n,g,'worst',e,'bound',grid.bound(),flush=True)
        try:grid.evaluate(np.asarray(t,float),x/2)
        except ValueError:pass
        else:raise AssertionError('scalar lower guard')
if __name__=='__main__':
    replay()
    edge()

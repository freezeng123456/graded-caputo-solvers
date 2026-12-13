"""Small adversarial checks and independent Decimal prefix references."""
from decimal import Decimal as D, getcontext
from time import perf_counter_ns
from statistics import median
import json
import numpy as np
from step76 import prepare, ldlt, evaluate, evaluate_fast, fast_bound, DD_BOUND, U

getcontext().prec=120
prepare()


def check(tau,hi,lo,p):
    site=np.array([p],np.float64)
    a=evaluate_fast(site,tau,hi,lo)[0]
    b=evaluate(site,tau,hi,lo)[0]
    v=d=e=f=r=s=D(0)
    for t, h, l, x, y in zip(tau,hi,lo,a,b):
        t,h,l,x,y=map(D.from_float,(t,h,l,x,y))
        v=(v+t*(h+l))/(1+t*D.from_float(p))
        d+=t*v*v
        e+=t*(x-v)**2
        f+=t*(y-v)**2
        if d:
            r=max(r,e/d)
            s=max(s,f/d)
        else:
            assert e==f==0
    bound=fast_bound(tau,p)
    assert r.sqrt()<=bound and s.sqrt()<=DD_BOUND
    return dict(max_prefix_fast=float(r.sqrt()), max_prefix_dd=float(s.sqrt()),
                fast_bound=bound, dd_bound=DD_BOUND)


n=4096
t=2.**-40
tau=np.repeat(np.array([t,2.**-20]),n)
hi=np.zeros(2*n)
lo=np.zeros(2*n)
hi[0]=(1+t)/2
hi[1:n-1]=t/2
hi[n-1]=-0.5
p=1.+2.**-13
d=check(tau,hi,lo,p)
assert d['max_prefix_fast']>4.6e-10
print(json.dumps({'denominator_ties':d}))

hi[0]=(1+t)*.375
hi[1:n-1:2]=-(2+t)*.375
hi[2:n-1:2]=(2+t)*.375
hi[n-1]=-.375
lo[1:n-1]=U/2
for sign in [-1,1]:
    assert np.array_equal(hi+sign*lo,hi)
    d=check(tau,hi,sign*lo,1.)
    assert d['max_prefix_fast']>6.e-10
    print(json.dumps({'source_ties':sign, **d}))

rng=np.random.default_rng(76490)
small=np.exp2(rng.integers(-40,11,size=45).astype(float))
p=np.geomspace(1.,2.**28,9)
hs=np.ldexp(rng.choice([-1.,1.],size=45),rng.integers(-320,0,size=45))
ls=rng.uniform(-U,U,size=45)*hs
hs[:2]=ls[:2]=0.
hs[2]=2.**-320
ls[2]=0.
hs[18]=2.**-200
ls[18]=2.**-1074
refs=[check(small,hs,ls,float(z)) for z in p]
for kernel in [evaluate,evaluate_fast]:
    combined=kernel(p,small,hs,ls)
    assert np.array_equal(combined,np.vstack([kernel(p[i:i+1],small,hs,ls) for i in range(9)]))
    zeros=np.zeros_like(hs)
    assert not kernel(p,small,zeros,zeros).any()
# Compare LDL admission to independently formed short dense matrices.
for z in p:
    K=np.eye(len(small))
    for j in range(1,len(small)):
        K[j]+=K[j-1]/(1+z*small[j])
    norm=np.linalg.norm(K*np.sqrt(small[:,None]/small[None,:]),ord=2)
    assert ldlt(small,norm*1.00001,z)
    assert not ldlt(small,norm*0.99999,z)
for grid in [np.array([2.**-41]),np.array([2.**11]),np.array([.75]),np.array([np.nan])]:
    try:
        ldlt(grid,2.)
    except ValueError:
        pass
    else:
        raise AssertionError(grid)
print(json.dumps({'nine_site_max_prefix_fast':max(q['max_prefix_fast'] for q in refs),
                  'nine_site_max_prefix_dd':max(q['max_prefix_dd'] for q in refs),
                  'dense_ldl_checks':len(p)}))
# Smoke timings, single channel including input validation and output allocation.
sites=np.geomspace(1.,2.**28,48)
for fun,args in [(evaluate_fast,(sites,tau,hi,lo)),(evaluate,(sites,tau,hi,lo)),
                 (fast_bound,(tau,)),(ldlt,(tau,2.**20))]:
    times=[]
    for _ in range(6):
        stamp=perf_counter_ns()
        fun(*args)
        times.append((perf_counter_ns()-stamp)*1.e-6)
    print(json.dumps({'kernel':fun.__name__,'n':len(tau),'k':len(sites),
                      'ms_median_warm':median(times[1:])}))

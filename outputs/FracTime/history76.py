"""Full histories on variable time grids. Spatial and temporal checks are separate."""
from pathlib import Path
import sys
from math import gcd
from dataclasses import dataclass
HOME76=Path(__file__).resolve().parent
LAB76=HOME76.parents[1]/'work'/'cycle76'
for path in (HOME76.parent/'FracGrouped',LAB76/'scalar',LAB76/'march',LAB76/'oracle'):
    sys.path.insert(0,str(path))
import grouped75,step76,scan76,checked74,direct74
from complex74 import U,fast_action,TOL,require,F,NS,cpu,np,refine59,PAD


def prepare():
    refine59.prepare()
    direct74.prepare()
    step76.prepare()
    scan76.prepare()


def common(D):
    den=1
    for x in D.flat:den=den*x.denominator//gcd(den,x.denominator)
    ints=tuple(int(x*den) for x in D.flat)
    require(all(F(j,den)==x for j,x in zip(ints,D.flat)),'inexact chart')
    return ints,den


def binary(x):
    a,d=float(x).as_integer_ratio()
    h=153-d.bit_length()
    require(h>=0,'not on 152-bit grid')
    return a<<h


def map_history(chart,C):
    vals,den=chart
    a,b,d,e=vals
    n=len(C)
    columns=[]
    for pair in ([C.real,C.imag] if np.iscomplexobj(C) else [C]):
        L,R=[],[]
        for u,v in pair.tolist():
            i,j=binary(u),binary(v)
            L.append(a*i+b*j)
            R.append(d*i+e*j)
        columns.extend([L,R])
    peak=max(max(map(abs,col)) for col in columns)
    exponent=peak.bit_length()
    scale=F(1<<exponent,den<<152) if peak else F(1)
    high=np.zeros((len(columns),n))
    low=np.zeros_like(high)
    m=1<<exponent
    for j,row in enumerate(columns):
        for i,x in enumerate(row):
            if x:
                require((abs(x)<<320)>=m,'chart dynamic range')
                h=x/m
                t,s=h.as_integer_ratio()
                require(m%s==0,'chart grid')
                high[j,i]=h
                low[j,i]=(x-t*(m//s))/m
    return high,low,scale


@dataclass(frozen=True)
class Plan:
    spatial:object
    chart:tuple
    matrix:np.ndarray
    stats:dict

    def evaluate(self,alpha,tau,c,policy='auto'):
        require(policy in ('auto','dd','fast','scan','double_scan','fast_scan'),'temporal rule')
        t=cpu()
        p=self.spatial
        require(type(tau) is np.ndarray and tau.dtype==np.float64 and tau.ndim==1 and
                1<=len(tau)<=8192,'step array')
        require(type(c) is np.ndarray and c.dtype in (np.float64,np.complex128) and
                c.shape==(len(tau),2),'source array')
        for part in ([c.real,c.imag] if np.iscomplexobj(c) else [c]):
            q=np.abs(part)
            require(np.max(q)<=2.**100 and np.all((q==0)|(q>=2.**-100)),'source range')
        a=fast_action._q(alpha)
        require(0<=a<=1,'order')
        powers=fast_action._powers(p,a)
        require(np.min(powers)>=1 and np.max(powers)<=2.**28,'scalar range')
        # LDL bound shared by every channel. Scalar backward equations are real.
        fast=step76.fast_bound(tau,float(np.min(powers)))
        def charge(e):
            # Reuse the scalar assembly allowance, including the power perturbation.
            extra=max(0.,((2*p.k+420)*U+e*PAD)/((p.k+600)*U)-1.)
            return (p.total+extra*p.stats['assembly']*PAD)*PAD
        scan=policy in ('scan','double_scan','fast_scan')
        if scan:fast*=((6*(len(tau)-1).bit_length()+40)/8)
        bfast=charge(fast)
        dd=(policy in ('dd','double_scan') or (policy in ('auto','scan') and bfast>TOL))
        b=charge(100*U if scan else step76.DD_BOUND) if dd else bfast
        require(np.isfinite(b) and 0.<b<=TOL,f'time arithmetic unsupported {b:g}')
        valid=cpu()
        hi,lo,scale=map_history(self.chart,c)
        transform=cpu()
        kernel=step76.evaluate if dd else step76.evaluate_fast
        if scan:kernel=scan76.doubled if dd else scan76.evaluate
        filters=np.vstack([kernel(powers,tau,h,l) for h,l in zip(hi,lo)])
        convolve=cpu()
        out=self.matrix@filters[:2*p.k]
        if len(hi)==4:out=out+1j*(self.matrix@filters[2*p.k:])
        require(np.isfinite(out).all(),'output range')
        stop=cpu()
        return NS(Y=out,scale=scale,bound=b,stats=dict(full=stop-t,select=valid-t,
            transform=transform-valid,temporal=convolve-transform,assembly=stop-convolve,
            kernel=('scan_' if scan else '')+('dd' if dd else 'fast'),fast=bfast,temporal_charge=((100*U if scan else step76.DD_BOUND) if dd else fast),
            bytes=out.nbytes,buffers=filters.nbytes+hi.nbytes+lo.nbytes))


def fit(A,raw,l,h,method='group'):
    start=cpu()
    p=(checked74.fit if method=="clark" else grouped75.fit)(A,raw,l,h,method)
    n=len(raw)
    W=np.ascontiguousarray(np.column_stack([p.W[:n],p.W[n:]]))
    W.flags.writeable=False
    chart=common(p.back)
    del p.W
    stats=dict(**p.stats)
    stats.update(setup=cpu()-start)
    return Plan(p,chart,W,stats)


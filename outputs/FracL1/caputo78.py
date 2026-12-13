"""Checked half-order time derivative, arbitrary space order on [0,1]."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
WORK=HOME.parents[1]/'work'
for name in ('FracGrouped','FracTime','FracPencil'):
    sys.path.insert(0,str(HOME.parent/name))
for name in ('half','separate','oracle'):sys.path.insert(0,str(WORK/'cycle78'/name))
import bank78,history76,checked74,metric77 as mt,wide78 as half78
from complex74 import U,fast_action,TOL,require,F,NS,cpu,np,refine59,PAD
from dataclasses import dataclass
from operator import index


def prepare():
    refine59.prepare()
    history76.direct74.prepare()
    half78.prepare()


def metric(N,g):
    # β=1/2. A single norm equates all poles and all source directions.
    q=mt.weights(N,g,F(1,2))
    m=len(q)
    if not m:return NS(block=0,raw=1.,factor=1.,method='physical')
    raw=mt.up(q[0].sqrt())
    try:
        D,K=mt.ground(N,g,F(1,2),m,extra=2)
        result=mt.admit(D,K,mt.zero(m))
        if 1.<=result.metric<=raw:
            return NS(block=m,raw=raw,factor=result.metric,method='local')
    except (ArithmeticError,ValueError,ZeroDivisionError):pass
    return NS(block=m,raw=raw,factor=raw,method='diagonal')


def map_history(chart,C):
    (a,b,d,e),den=chart
    columns=[]
    for pair in ([C.real,C.imag] if np.iscomplexobj(C) else [C]):
        L,R=[],[]
        for u,v in pair.tolist():
            i,j=history76.binary(u),history76.binary(v)
            L.append(a*i+b*j)
            R.append(d*i+e*j)
        columns.extend([L,R])
    peak=max(max(map(abs,col)) for col in columns)
    m=1<<peak.bit_length()
    scale=F(m,den<<152) if peak else F(1)
    require(scale<=2**263,'scale verification')
    hi=np.zeros((len(columns),len(C)))
    dropped=0
    for j,row in enumerate(columns):
        for i,x in enumerate(row):
            if x and (abs(x)<<780)<m:
                dropped+=1
                continue
            hi[j,i]=x/m
    return hi,dropped,scale


@dataclass(frozen=True)
class Plan:
    kernel:object
    P:object
    chart:tuple
    W:np.ndarray
    stats:dict

    def evaluate(self,alpha,c):
        t=cpu()
        require(type(c) is np.ndarray and c.dtype in (np.float64,np.complex128)
                and c.shape==(self.kernel.N,2),'history shape')
        for x in ([c.real,c.imag] if np.iscomplexobj(c) else [c]):
            require(np.max(abs(x))<=2.**100 and np.all((x==0.)|(abs(x)>=2.**-100)),'history range')
        a=fast_action._q(alpha)
        require(0<=a<=1,'fractional order')
        p=fast_action._powers(self.P,a)
        # The spatial fits and time certificates use exact powers.
        # The charge for relative shift perturbations was included at setup.
        hi,dropped,scale=map_history(self.chart,c)
        chart_time=cpu()-t
        begin=cpu()
        V=np.vstack([self.kernel.evaluate(p,v) for v in hi])
        time_cost=cpu()-begin
        start=cpu()
        out=self.W@V[:2*self.P.k]
        if len(hi)==4:out=out+1j*(self.W@V[2*self.P.k:])
        require(np.isfinite(out).all(),'arithmetic')
        elapsed=cpu()
        return NS(Y=out,scale=scale,bound=self.stats['total'],stats=dict(
            chart=chart_time,filters=time_cost,assembly=elapsed-start,cpu=elapsed-t,
            output_bytes=out.nbytes,dropped=dropped,buffers=hi.nbytes+V.nbytes))


def anchors(p,l,h,size,want):
    import complex74 as z
    start=cpu()
    norms=z.norms(p.W)
    sigma=np.zeros_like(norms)
    count=0
    for f in (.5,.25,.75,.125,.375,.625,.875):
        v=float(l*(h/l)**f)
        Y=checked74.query(p,F(1),v).real
        count+=1
        if not (np.isfinite(Y).all() and 1.e-50<np.min(np.max(abs(Y),axis=0)) and
                np.max(abs(Y))<1.e24):continue
        try:d=z.lower(Y,np.zeros(2))/((1.+p.total)*PAD)
        except ArithmeticError:continue
        if not np.isfinite(d).all() or np.min(d)<=1.e-55:continue
        factor=np.minimum(l+v,p.sites*(1.+v/h))
        sigma=np.maximum(sigma,factor[:,None]*d/PAD)
        size=min(size,z.charge(norms,sigma)*PAD)
        if size<=want:break
    return size,count,cpu()-start


def fit(A,B,l,h,N,g,arm='local'):
    start=cpu()
    N,g=index(N),index(g)
    require(1<=N<=2048 and 1<=g<=14 and arm in ('local','diagonal','clark'),'grid and policy')
    grid=half78.grid(N,g)
    time_error=grid.bound(1.)
    require(np.isfinite(time_error) and time_error<=1.e-7,'temporal allowance')
    gridtime=cpu()-start
    t=cpu()
    if arm=='diagonal':
        q=mt.weights(N,g,F(1,2))
        value=mt.up(q[0].sqrt()) if q else 1.
        z=NS(block=len(q),raw=value,factor=value,method='diagonal')
    else:z=metric(N,g)
    cond=z.factor
    normcost=cpu()-t
    require(1.<=cond<=1.e4,'time norm')
    budget=7.25e-7/cond
    if arm=='clark':
        import complex74
        p=checked74.admit(complex74.fit(A,B,l,h,'clark',budget=budget))
    else:p=bank78.grouped(A,B,l,h,budget)
    t=cpu()
    size=p.stats['assembly']/((p.k+600)*U)*PAD
    # Existing total includes a positive scalar-assembly allowance. Keep it.
    extra=(time_error+390*U*cond+(2*p.k+12)*U)*PAD
    initial=size
    count,anchor_time=0,0.
    want=(TOL/(PAD*PAD)-cond*p.total)/(cond*extra*PAD)
    if size>want>0.:
        size,count,anchor_time=anchors(p,int(l),int(h),size,want)
    online=cond*size*extra*PAD
    total=(cond*p.total+online+2.**-96)*PAD
    require(np.isfinite(total) and 0.<total<=TOL,
            f'unsupported budget {total:g}, time={time_error:g}, online={online:g}, size={size:g}')
    t=cpu()
    chart=history76.common(p.back)
    W=np.ascontiguousarray(np.column_stack([p.W[:len(B)],p.W[len(B):]]))
    W.flags.writeable=False
    del p.W
    stats=dict(**p.stats)
    stats.update(spatial=p.total,total=total,online=online,grid=gridtime,time_error=time_error,
            chart_and_layout=cpu()-t,arm=arm,comparison=z.raw,metric=cond,metric_cost=normcost,
            block=z.block,rule=z.method,amplification=size,
            original=initial,anchors=count,anchor_cpu=anchor_time,
            stored=p.stats['retained']+grid.nbytes,setup=cpu()-start)
    return Plan(grid,p,chart,W,stats)


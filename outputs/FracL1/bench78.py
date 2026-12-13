from caputo78 import *
from scipy.sparse import kron,eye,diags
from bench74 import path_matrix
import separate78
import hashlib,os,subprocess,traceback,resource,json,time

HOLD=WORK/"cycle78"/'held'
DIGEST='2647188a09101f16025e665d976d917d459a703383525c8b57818e9d76d2451f'
DIRECT=('cached','stream')
ARMS=('local','cached','clark','stream','diagonal')
CASES=[(0,1),(0,10),(1,14)]
def arms(i):return ARMS[:3] if i==0 else ARMS
ORDERS=[F(1),F(2,3),F(1,8)]
REPS=3
RES=HOME/'results'/'held'
BASE=HOME.parent

def verify():
    for path in (HOME/'FREEZE.sha256',BASE/'FracTime'/'FREEZE.sha256',BASE/'FracGrouped'/'FREEZE.sha256',
                 BASE/'FracComplex'/'FREEZE.sha256',BASE/'FracComplex'/'AUDIT.sha256',
                 HOLD/'SHA256SUMS'):
        if path.parent==HOLD:
            require(hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST,'held')
        for line in path.read_text().splitlines():
            h,f=line.split(None,1)
            require(hashlib.sha256((path.parent/f.strip()).read_bytes()).hexdigest()==h,f)


def data(i):
    grid,g=CASES[i]
    with np.load(HOLD/('grid_a.npz' if grid==0 else 'grid_b.npz')) as f:
        a,b,B,c=[f[s] for s in ('w0','w1','B','c')]
    n=len(B)
    N=c.shape[1]
    require(a.min()>0 and b.min()>0 and c.shape==(3,N,2),'input')
    A=(kron(path_matrix(a),eye(len(b)+1),format='csr')+
       kron(eye(len(a)+1),path_matrix(b),format='csr')+17.*eye(n,format='csr'))
    A.sort_indices()
    h=int(max(abs(A)@np.ones(n)))
    require(17<h<=2**28,'data bound')
    return NS(A=A,B=B,N=N,g=g,c=c,l=17,h=h,w0=a,w1=b)


def warm():
    prepare()
    separate78.prepare()
    from smoke76 import grid
    p=grid(True)
    p.g=3
    p.N=7
    p.c=np.array([np.ones((7,2))*p.c for _ in range(3)])
    for mode in ARMS:
        method=build(p,mode)
        calculate(method,mode,p,0,0)
    return p


def build(p,mode):
    if mode in DIRECT:return separate78.fit(p.A,p.B,p.l,p.h,p.N,p.g,mode=='cached')
    return fit(p.A,p.B,p.l,p.h,p.N,p.g,mode)


def calculate(plan,mode,p,j,s):
    if mode in DIRECT:
        out=plan.evaluate(p.c[s])
        out.scale=F(1)
        return out
    return plan.evaluate(ORDERS[j],p.c[s])


def signature(Y):
    require(Y.dtype==np.float64 and (Y.flags.c_contiguous or Y.flags.f_contiguous),'field')
    return hashlib.sha256(Y.ravel(order='K').view(np.uint8)).hexdigest()


def trial(p,mode,store=True):
    start=cpu()
    plan=build(p,mode)
    setup=cpu()-start
    rows=[]
    for j in range(1 if mode in DIRECT else len(ORDERS)):
        for s in range(len(p.c)):
            times=[]
            for r in range(1 if mode in DIRECT else 3):
                w=time.perf_counter()
                t=cpu()
                q=calculate(plan,mode,p,j,s)
                elapsed=cpu()-t
                times.append((elapsed,time.perf_counter()-w))
                require(q.Y.shape==(len(p.B),p.N),'output shape')
                ok=0.<=q.bound<=TOL and np.isfinite(q.Y).all()
                h=signature(q.Y) if ok else None
                if r==0:
                    row=dict(j=j,s=s,status='ok' if ok else 'refused',times=times,
                             scale=str(q.scale),sha=h,stats=q.stats,bound=q.bound,
                             bytes=q.Y.nbytes)
                    if store and ok and not (RES/(h+'.npy')).exists():
                        np.save(RES/(h+'.npy'),q.Y)
                else:
                    require(h==row['sha'] and row['scale']==str(q.scale) and row['bound']==q.bound,'repeated response')
                del q
            rows.append(row)
    return dict(setup=setup,setup_stats=plan.stats,rows=rows,
                status='ok' if all(r['status']=='ok' for r in rows) else 'refused',
                n=len(p.B),N=p.N,h=p.h,g=p.g)


def measure(dest,i,mode,rep):
    verify()
    warm()
    p=data(i)
    start=cpu()
    t=time.perf_counter()
    try:report=trial(p,mode)
    except Exception as e:
        traceback.print_exc()
        report=dict(status='failure',reason=repr(e))
    report.update(case=i,mode=mode,rep=rep,full=cpu()-start,wall=time.perf_counter()-t,
                  rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    dest.write_text(json.dumps(report,default=lambda a:a.item()))
    print(i,mode,rep,report['status'],report.get('setup'),report['full'],flush=True)


def run():
    verify()
    RES.mkdir(exist_ok=True)
    env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for rep in range(REPS):
        for j in range(len(CASES)):
            i=(rep+j)%len(CASES)
            order=arms(i)[rep:]+arms(i)[:rep]
            for mode in (order if not i else order[::-1]):
                dest=RES/f'{i}_{mode}_{rep}.json'
                if dest.exists():continue
                try:
                    subprocess.run([sys.executable,'-Bu',__file__,str(dest),str(i),mode,str(rep)],
                                   env=env,timeout=240,check=True)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as ex:
                    if not dest.exists():
                        dest.write_text(json.dumps(dict(case=i,rep=rep,mode=mode,status='failure',reason=str(ex))))


if __name__=='__main__':
    if len(sys.argv)==1:run()
    elif sys.argv[1]=='dev':
        p=warm()
        for mode in ARMS:
            r=trial(p,mode,False)
            print(mode,r['status'],max(x['bound'] for x in r['rows']))
    else:measure(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))


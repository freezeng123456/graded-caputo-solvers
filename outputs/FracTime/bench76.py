from history76 import *
from scipy.sparse import kron,eye,diags
from bench74 import path_matrix
import march76
import hashlib,os,subprocess,traceback,resource,json,time

HOLD=LAB76/'held'
DIGEST='baf2230788d847a1126780a77aa3b454fcc461295c1a051cbb3d2bda9c823f58'
ARMS=('scan','march','clark','serial')
ORDERS=[F(1),F(2,3),F(1,8)]
REPS=3
RES=HOME76/'results'/'held'
BASE=HOME76.parent

def verify():
    for path in (HOME76/'FREEZE.sha256',BASE/'FracGrouped'/'FREEZE.sha256',
                 BASE/'FracComplex'/'FREEZE.sha256',BASE/'FracComplex'/'AUDIT.sha256',
                 HOLD/'SHA256SUMS'):
        if path.parent==HOLD:
            require(hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST,'held')
        for line in path.read_text().splitlines():
            h,f=line.split(None,1)
            require(hashlib.sha256((path.parent/f.strip()).read_bytes()).hexdigest()==h,f)


def data(i):
    with np.load(HOLD/('grid_a.npz' if i==0 else 'grid_b.npz')) as f:
        a,b,B,tau,c=[f[s] for s in ('w0','w1','B','tau','c')]
    n=len(B)
    require(a.min()>0 and b.min()>0 and c.shape==(3,len(tau),2),'input')
    A=(kron(path_matrix(a),eye(len(b)+1),format='csr')+
       kron(eye(len(a)+1),path_matrix(b),format='csr')+17.*eye(n,format='csr'))
    A.sort_indices()
    h=int(max(abs(A)@np.ones(n)))
    require(17<h<=2**28,'data bound')
    return NS(A=A,B=B,tau=tau,c=c,l=17,h=h,w0=a,w1=b)


def warm():
    prepare()
    march76.prepare()
    from smoke76 import grid,schedules
    p=grid(False)
    p.tau=schedules(7)[0]
    p.c=np.array([np.ones((7,2))*p.c for _ in range(3)])
    for mode in ARMS:
        method=build(p,mode)
        calculate(method,mode,p,0,0)
    return p


def build(p,mode):
    if mode=='march':return march76.fit(p.A,p.B,p.l,p.h,p.tau)
    return fit(p.A,p.B,p.l,p.h,'clark' if mode=='clark' else 'group')


def calculate(plan,mode,p,j,s):
    if mode=='march':
        out=plan.evaluate(p.c[s])
        out.scale=F(1)
        return out
    policy='auto' if mode=='serial' else 'scan'
    return plan.evaluate(ORDERS[j],p.tau,p.c[s],policy)


def signature(Y):
    require(Y.dtype==np.float64 and (Y.flags.c_contiguous or Y.flags.f_contiguous),'field')
    return hashlib.sha256(Y.ravel(order='K').view(np.uint8)).hexdigest()


def trial(p,mode,store=True):
    start=cpu()
    plan=build(p,mode)
    setup=cpu()-start
    rows=[]
    for j in range(1 if mode=='march' else len(ORDERS)):
        for s in range(len(p.c)):
            times=[]
            for r in range(1 if mode=='march' else 3):
                w=time.perf_counter()
                t=cpu()
                q=calculate(plan,mode,p,j,s)
                elapsed=cpu()-t
                times.append((elapsed,time.perf_counter()-w))
                require(q.Y.shape==(len(p.B),len(p.tau)),'output shape')
                ok=0.<q.bound<=TOL and np.isfinite(q.Y).all()
                h=signature(q.Y)
                if r==0:
                    row=dict(j=j,s=s,status='ok' if ok else 'refused',times=times,
                             scale=str(q.scale),sha=h,stats=q.stats,bound=q.bound,
                             bytes=q.Y.nbytes)
                    if store and not (RES/(h+'.npy')).exists():
                        np.save(RES/(h+'.npy'),q.Y)
                else:
                    require(h==row['sha'] and row['scale']==str(q.scale) and row['bound']==q.bound,'repeated response')
                del q
            rows.append(row)
    return dict(setup=setup,setup_stats=plan.stats,rows=rows,
                status='ok' if all(r['status']=='ok' for r in rows) else 'refused',
                n=len(p.B),N=len(p.tau),h=p.h,distinct=len(np.unique(p.tau)))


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
        for i in (rep%2,1-rep%2):
            order=ARMS[rep:]+ARMS[:rep]
            for mode in (order if not i else order[::-1]):
                dest=RES/f'{i}_{mode}_{rep}.json'
                if dest.exists():continue
                try:
                    subprocess.run([sys.executable,'-Bu',__file__,str(dest),str(i),mode,str(rep)],
                                   env=env,timeout=180,check=True)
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


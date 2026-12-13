"""Single-process C74 measurements. No changes to earlier protocols."""
from direction74 import *
import os,time,subprocess,traceback,json,resource,hashlib
from scipy.sparse import eye,diags,kron
import clark,costly74
HOLD=LAB/'held'
DIGEST='4fb15679e74fca29fc4ebb33d6aabb71452e563caeed750dee6e75047190a55e'
ARMS=('adi','separate','clark','independent')
REPS=3
BATCH=9

def warm():
    refine59.prepare()
    direct74.prepare()
    costly74.prepare()
    A=diags([17.,18.,19.,20.],format='csr')
    B=np.array([[2,0],[0,1],[0,1],[1,0]],dtype=np.int64)
    for method in ('adi','clark','independent'):
        plan=fit(A,B,17,20,method)
        action(plan,F(1,2),1j,[1,-1])
    d=separate(A,B,17,20)
    apply(individual(d,1j)[0],d.back,[1,-1])


def hashes():
    require(__debug__,'assertions required')
    for base,file in [(HERE,'FREEZE.sha256'),(HOLD,'SHA256SUMS')]:
        if base==HOLD:require(hashlib.sha256((base/file).read_bytes()).hexdigest()==DIGEST,'holdout')
        for line in (base/file).read_text().splitlines():
            h,f=line.split(None,1)
            require(hashlib.sha256((base/f.strip()).read_bytes()).hexdigest()==h,f)


def path_matrix(w):
    d=np.r_[w,0]+np.r_[0,w]
    return diags([-w,d,-w],[-1,0,1],format='csr',dtype=float)


def instance(i,dev=False):
    if dev:
        rng=np.random.default_rng(668)
        w0,w1=[rng.integers(1,2**21,size=n) for n in (13,14)]
        B=rng.integers(-202,203,size=((len(w0)+1)*(len(w1)+1),2))
        c=np.array([1,-1])
        B[:,1]+=B[:,0]*2**36
        c[0]=2**36
    else:
        with np.load(HOLD/('grid_a.npz' if i==0 else 'grid_b.npz')) as z:
            w0,w1,B,c=[z[key] for key in ('w0','w1','B','c')]
    require(B.dtype==np.int64 and c.dtype==np.int64 and min(w0)>0 and min(w1)>0,'data')
    n=len(B)
    A=(kron(path_matrix(w0),eye(len(w1)+1),format='csr')+
       kron(eye(len(w0)+1),path_matrix(w1),format='csr')+17.*eye(n,format='csr'))
    A.sort_indices()
    h=int(max(abs(A)@np.ones(n)))
    require(17<h<=2**28 and np.max(np.abs(B))<2**53,'data contract')
    return NS(A=A,B=B,l=17,h=h,w0=w0,w1=w1,c=c)


def requests(p):
    v=np.sqrt(17.*p.h)
    u=float(p.h)
    a,b=map(int,p.c)
    wobble=[complex(a,a),complex(b,b)+1j]
    alt=[1-2j,3+1j]
    # Common resolvent path, then noninteger orders and end cases.
    first=[0.,17j,-1j*v,v*.25+1j*v,1j*u,1.-.25j*u,2**-90+1j*.03125,1j*2**50]
    second=[(F(0),1j),(F(1,2),1j*np.sqrt(v)),(F(3,4),-.5j*v),
            (F(1,3),3.+4j),(F(2**64-1,2**64),-1j*v),(F(1,2**60),1j*2.**-900),
            (F(5,11),0.),(F(17,18),complex(2**60,-2**60))]
    queries=[(F(1),z) for z in first]+second
    return [(a,z,(p.c if j%4 in (0,2) else wobble if j%4==1 else alt))
            for j,(a,z) in enumerate(queries)]


def sequence(p,method,strict=True,batch=BATCH):
    start=cpu()
    x=(p.A,p.B,p.l,p.h)
    if method=='separate':
        obj=separate(*x)
        calls=requests(p)[:8]
        batch=1
        stats=dict(method=method,factors=0,retained=p.A.indptr.nbytes+p.A.indices.nbytes+
                   p.A.data.nbytes+obj.g.nbytes)
    else:
        obj=fit(*x,method=method,strict=strict)
        stats=obj.stats.copy()
        calls=requests(p)
    stats['prepare']=cpu()-start
    stats['batch']=batch
    stats['size']=len(p.B)
    stats['upper']=p.h
    stats['shiftchecks']=[]
    if method!='separate' and obj.total>TOL:
        return stats,None
    data=dict(back=np.array([str(t) for t in obj.back.flat]))
    groups=[]
    for j in range(batch):
        samples=[]
        for k,(alpha,z,c) in enumerate(calls):
            t=cpu()
            if method=='separate':
                Y,bound,s=individual(obj,z)
            else:
                Y=query(obj,alpha,z)
                bound=obj.total
            a=cpu()
            V,sc=apply(Y,obj.back,c)
            t2=cpu()
            samples.append([a-t,t2-a])
            if not j:
                if method=='separate':
                    stats['shiftchecks'].append(dict(lu=s.factor_ns*1.e-9,
                        solve=(s.solve_ns-s.correction_ns)*1.e-9,
                        check=(s.cert_ns+s.correction_ns)*1.e-9))
                data[f'Y{k}']=Y
                data[f'v{k}']=V
                data[f'scale{k}']=str(sc)
                data[f'b{k}']=bound
            else:
                require(np.array_equal(Y,data[f'Y{k}']) and np.array_equal(V,data[f'v{k}']) and
                        str(sc)==data[f'scale{k}'],'inconsistent repeats')
        groups.append(samples)
    times=np.array(groups)
    stats['costs']=times.tolist()
    stats['single']=np.mean(times[:,:8].sum(axis=-1))
    stats['overall']=np.mean(times.sum(axis=-1))
    stats['application']=np.mean(times[:,:,1])
    stats['max_bound']=max(data[f'b{k}'] for k in range(len(calls)))
    return stats,data


def trial(dest,i,method,rep):
    hashes()
    warm()
    p=instance(i)
    start=cpu()
    wall=time.perf_counter()
    stats=dict(case=i,rep=rep,method=method)
    data=None
    try:
        record,data=sequence(p,method,strict=False)
        stats.update(record)
        stats['status']='ok' if data is not None else 'refused'
    except Exception as ex:
        stats.update(status='failed',reason=repr(ex))
        traceback.print_exc()
    stats.update(wall=time.perf_counter()-wall,full=cpu()-start,
                 peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    if data is not None:
        np.savez(dest.with_suffix('.npz'),**data)
    dest.write_text(json.dumps(stats,default=lambda o:o.item()))
    print(i,rep,method,stats['status'],round(stats.get('prepare',stats['full']),5),
          stats.get('single'),stats.get('max_bound',stats.get('bound')),flush=True)


def run():
    hashes()
    root=HERE/'results'/'held'
    root.mkdir(exist_ok=True)
    env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for rep in range(REPS):
        for i in (rep%2,1-rep%2):
            order=ARMS[rep:]+ARMS[:rep]
            for method in (order if not i else order[::-1]):
                dest=root/f'{i}_{method}_{rep}.json'
                if dest.exists():continue
                try:
                    subprocess.run([sys.executable,'-Bu',__file__,str(dest),str(i),method,str(rep)],
                                   env=env,timeout=180,check=True)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as ex:
                    if not dest.exists():
                        dest.write_text(json.dumps(dict(case=i,rep=rep,method=method,status='failed',reason=str(ex))))


if __name__=='__main__':
    if len(sys.argv)==1:run()
    elif sys.argv[1]=='dev':
        warm()
        for m in ARMS:
            r,d=sequence(instance(0,True),m,False,2)
            print(m,r.get('max_bound',r.get('bound')),r.get('single'))
    else:trial(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))


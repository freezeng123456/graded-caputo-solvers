"""C75. Same C74 timings and applications, on new inputs."""
from grouped75 import *
import bench74 as old
import hashlib,json,os,subprocess
import complex74

HOLD=WORK/'held'
DIGEST='88a39644118c54bd7b7b97a577b4b2e7125fd132070842bb3038b3962db7f145'
ARMS=('group','clark','separate','paired')
REPS=3

def fit_trial(A,B,l,h,method='group',strict=True):
    p=(complex74.fit if method in ('clark','adi','independent') else fit)(
        A,B,l,h,method=method,strict=strict)
    if p.total<=TOL:return checked74.admit(p)
    return p


def hashes():
    for path in (HOME/'FREEZE.sha256',HOME.parent/'FracComplex'/'FREEZE.sha256',
                 HOME.parent/'FracComplex'/'AUDIT.sha256',HOLD/'SHA256SUMS'):
        if path.parent==HOLD:
            require(hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST,'held manifest')
        for line in path.read_text().splitlines():
            h,f=line.split(None,1)
            require(hashlib.sha256((path.parent/f.strip()).read_bytes()).hexdigest()==h,f)


def install():
    # Adapt only this process. Never mutate a frozen file.
    old.fit=fit_trial
    old.hashes=hashes
    old.HOLD=HOLD


def run():
    hashes()
    root=HOME/'results'/'held'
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
    install()
    if len(sys.argv)==1:run()
    elif sys.argv[1]=='dev':
        old.warm()
        for m in ARMS:
            r,d=old.sequence(old.instance(0,True),m,False,2)
            print(m,r.get('max_bound',r.get('bound')),r.get('single'),r.get('factors'))
    else:old.trial(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))


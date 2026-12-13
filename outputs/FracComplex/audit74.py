"""Audit every distinct captured output. Never use floating-point input rebasing."""
from bench74 import *
sys.path.insert(0,str(LAB/'reference'))
sys.path.insert(0,str(LAB.parent/'cycle63'/'deps'))
import ref74

def captures(root,i,arms):
    records=[]
    for mode in arms:
        for j in range(REPS):
            path=root/f'{i}_{mode}_{j}.json'
            stats=json.loads(path.read_text())
            if stats['status']!='ok':continue
            if mode!='separate':
                require(0.<stats['scalar']<=stats['bound']<=TOL,'bad scalar bound')
            with np.load(path.with_suffix('.npz')) as f:
                records.append((mode,j,{a:f[a] for a in f.files}))
    return records


def audit(i,root,output,arms=ARMS,problem=instance,bits=256):
    p=problem(i)
    files=captures(root,i,arms)
    ref=ref74.Oracle(p.w0,p.w1,p.B,bits=bits)
    print('grid',i,'reference setup',ref.setup_seconds,flush=True)
    seen={}
    count=0
    total=0
    with output.open('x') as out:
        for k,(a,z,c) in enumerate(requests(p)):
            for mode,j,d in files:
                key=f'Y{k}'
                if key not in d:
                    require(mode=='separate' and k>=8,'missing output')
                    continue
                Y,v=d[key],d[f'v{k}']
                scale=F(str(d[f'scale{k}']))
                D=np.array(list(map(F,d['back']))).reshape(2,2)
                bound=float(d[f'b{k}'])
                ident=(k,tuple(D.flat),scale,hashlib.sha256(Y.tobytes()+v.tobytes()).hexdigest())
                if ident not in seen:
                    ref.check(a,z,Y,D)
                    lo,hi=ref.last_interval
                    ref.direction(a,z,v,scale,c)
                    lower,upper=ref.last_interval
                    seen[ident]=(lo,hi,lower,upper)
                    count+=1
                lo,hi,lower,upper=seen[ident]
                ok=max(hi,upper)<=bound<=TOL
                row=dict(i=i,method=mode,rep=j,query=k,alpha=str(a),shift=str(z),
                         worst=[lo,hi],applied=[lower,upper],bound=bound,sha=ident[-1],ok=ok)
                out.write(json.dumps(row)+'\n')
                out.flush()
                total+=1
                if not ok:print('unresolved',row,flush=True)
            ref.clear_cache()
    print('grid',i,'unique',count,'total',total,flush=True)


def summarize(output):
    rows=[json.loads(line) for line in output.read_text().splitlines()]
    for method in sorted({r['method'] for r in rows}):
        v=[r for r in rows if r['method']==method]
        w=max(v,key=lambda r:r['worst'][1])
        e=max(v,key=lambda r:r['applied'][1])
        print(method,sum(r['ok'] for r in v),len(v),'block',w['worst'],w['query'],'applied',e['applied'],e['query'],
              'max_ratio',max(max(q['worst'][1],q['applied'][1])/q['bound'] for q in v),flush=True)


if __name__=='__main__':
    hashes()
    for i in range(2):
        out=HERE/'results'/f'checked{i}.jsonl'
        audit(i,HERE/'results'/'held',out)
        summarize(out)

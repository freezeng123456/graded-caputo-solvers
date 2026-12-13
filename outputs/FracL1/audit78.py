from bench78 import *
from ref78 import Oracle
from statistics import median
from math import floor


def records(i):
    return {m:[json.loads((RES/f'{i}_{m}_{r}.json').read_text()) for r in range(REPS)] for m in arms(i)}


def cost(i,records):
    pool={}
    for mode,rows in records.items():
        entries=[]
        for r in rows:
            if r['status']!='ok':
                print('failed',i,mode,r['rep'],r.get('reason'),r.get('full'),r.get('rss'))
                continue
            a=r['setup_stats']
            Q=r['rows']
            common=Q[:3]
            def mean(q):return float(np.mean([t[0] for row in q for t in row['times']]))
            v=dict(setup=r['setup'],common=mean(common),mixed=mean(Q),peak=r['rss'],
                factors=a['factors'],bound=max(z['bound'] for z in Q),memory=a.get('stored'),
                dd=sum(z['stats'].get('kernel','').endswith('dd') for z in Q),
                full=Q[0]['bytes'],grading=r['g'],anchors=a.get('anchors',0),metric=a.get('metric',0))
            for key in ('checks','chart','filters','loads','correction','lu','factors_query','assembly','refinements','solves','select'):
                v[key]=np.mean([item['stats'].get('factors' if key=='factors_query' else key,0.) for item in common])
            entries.append(v)
        if len(entries)!=REPS:continue
        med={k:median(e[k] for e in entries) for k in entries[0]}
        pool[mode]=[med]+entries
        print(i,mode,' '.join(f'{k}={v:.6g}' for k,v in med.items()))
    valid=[key for key in DIRECT if key in pool]
    if valid:
        for mode,entries in pool.items():
            if mode in DIRECT:continue
            points=[]
            for j,a in enumerate(entries):
                lower,upper=1,float('inf')
                for key in valid:
                    d=pool[key][j]
                    gain=d['common']-a['common']
                    diff=a['setup']-d['setup']
                    if gain>0:lower=max(lower,1+floor(diff/gain))
                    elif gain<0:upper=min(upper,-floor(-diff/gain)-1)
                    elif diff>=0:upper=0
                points.append((lower,upper) if lower<=upper else None)
            print('break even',i,mode,points)
    return pool


def audit(i,items,p,bits=192):
    target=HOME/'results'/f'checked{i}_{bits}.jsonl'
    ref=Oracle(p.w0,p.w1,p.B,bits=bits)
    print(i,'oracle',ref.setup_seconds)
    seen={}
    with target.open('x') as out:
        for j,alpha in enumerate(ORDERS):
            for s,c in enumerate(p.c):
                for mode,rr in items.items():
                    for r in rr:
                        if r['status']=='failure':continue
                        for q in r['rows']:
                            if (q['j'],q['s'])!=(j,s) or q['status']!='ok':continue
                            key=(j,s,q['sha'],q['scale'])
                            if key not in seen:
                                Y=np.load(RES/(q['sha']+'.npy'))
                                require(signature(Y)==q['sha'],'field hash')
                                e=ref.check(alpha,p.g,c,Y,F(q['scale']))
                                seen[key]=e
                            e=seen[key]
                            bound=q['bound']
                            good=(e<=bound)&(bound<=TOL)
                            a=dict(i=i,mode=mode,rep=r['rep'],j=j,s=s,bound=bound,sha=q['sha'],
                                high=e.tolist(),worst=float(e.max()),where=int(e.argmax()),ratio=float(max(e)/bound) if bound else 0.,
                                passed=int(good.sum()),total=len(e),kernel=q['stats'].get('kernel'))
                            out.write(json.dumps(a)+'\n')
                            out.flush()
                            if not good.all():print('unresolved',i,mode,j,s,a['worst'],bound)
                print('grid',i,'order',alpha,'history',s,'distinct so far',len(seen),flush=True)
    print('distinct',i,len(seen))
    summarize(target)


def summarize(target):
    rows=[json.loads(l) for l in target.read_text().splitlines()]
    for mode in ARMS:
        v=[r for r in rows if r['mode']==mode]
        if v:
            w=max(v,key=lambda r:r['worst'])
            print(mode,sum(r['passed'] for r in v),sum(r['total'] for r in v),w['worst'],w['j'],w['s'],w['where'],
                max(r['ratio'] for r in v),flush=True)


if __name__=='__main__':
    verify()
    for i in range(len(CASES)):cost(i,records(i))
    if 'cost' not in sys.argv:
        for i in range(len(CASES)):
            f=HOME/'results'/f'checked{i}_192.jsonl'
            if f.exists():summarize(f)
            else:audit(i,records(i),data(i))


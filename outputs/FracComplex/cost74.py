from bench74 import *
from statistics import median
from math import floor

def summary(folder,arms=ARMS):
    for i in range(2):
        table={}
        for mode in arms:
            rows=[json.loads((folder/f'{i}_{mode}_{j}.json').read_text()) for j in range(REPS)]
            if any(r['status']!='ok' for r in rows):
                print(i,mode,[r['status'] for r in rows])
                continue
            for r in rows:
                if mode!='separate':
                    require(0.<r['scalar']<=r['bound']<=TOL,'invalid scalar envelope')
                else:
                    r.update({k:np.mean([z[f] for z in r['shiftchecks']]) for k,f in
                             [('lu','lu'),('solve','solve'),('residual','check')]})
            fields='prepare single overall application max_bound peak retained lu solve residual design convert_and_check factors k'.split()
            avg={k:median(r.get(k,0) for r in rows) for k in fields}
            print(i,mode,' '.join(f'{k}={v:.6g}' for k,v in avg.items()))
            table[mode]=[avg]+rows
        ch={}
        for mode in table:
            if mode=='separate':continue
            split=[]
            for a,d in zip(table[mode],table['separate']):
                split.append(max(1,1+floor((a['prepare']-d['prepare'])/(d['single']-a['single'])))
                             if a['single']<d['single'] else None)
            ch[mode]=split
        print('break even median and by run',ch)
        for r in range(1+REPS):
            t={m:(rows[r]['prepare'],rows[r]['single']) for m,rows in table.items()}
            points={1}
            for a,b in t.values():
                for c,d in t.values():
                    if b!=d:
                        p=(c-a)/(b-d)
                        if 0<p<1.e10:points.add(1+floor(p))
            order=[]
            for q in sorted(points):
                m=min(t,key=lambda key:t[key][0]+q*t[key][1])
                if not order or order[-1][1]!=m:order.append((q,m))
            print(i,r,order)

if __name__=='__main__':summary(HERE/'results'/'held')


"""Reshape two source directions before or after the shared factorization bank."""
from minimax70 import *


# C59 Gauss reduction with an exact round-trip check.
def lattice(B):
    """Exact change of the two generator columns. Avoid Gram cancellation."""
    assert B.dtype==np.int64 and B.ndim==2 and B.shape[1]==2
    a,b=B.T.tolist()
    W=np.eye(2,dtype=object)
    for _ in range(180):
        aa=sum(j*j for j in a);bb=sum(j*j for j in b)
        if not aa or not bb:raise ValueError('dependent source pair')
        if aa>bb:
            a,b=b,a
            W=W[:,::-1].copy()
            continue
        ratio=round(F(sum(x*y for x,y in zip(a,b)),aa))
        if not ratio:break
        b=[y-ratio*x for x,y in zip(a,b)]
        W[:,1]-=ratio*W[:,0]
    else:raise ArithmeticError('integer reduction')
    Z=[]
    for i,z in enumerate([a,b]):
        d=max(map(abs,z)).bit_length()
        require(d<=80 and all(int(float(x))==x for x in z),'reduced integer cannot be normalized exactly')
        Z.append(np.array(z,float)*2.**-d)
        W[:,i]=[F(v,1<<d) for v in W[:,i]]
    a,b,c,d=W.flat
    back=np.array([[d,-b],[-c,a]],dtype=object)/(a*d-b*c)
    return np.asfortranarray(np.array(Z).T),back

def contract(A,raw,l,u):
    require(__debug__,'assertions required')
    validate(A,np.zeros((len(raw),2)),l,u)
    require(type(raw) is np.ndarray and raw.dtype==np.int64 and raw.shape==(len(raw),2)
            and l==17 and isinstance(u,(int,np.integer)) and 17<u<=2**28
            and np.all(A.data==np.rint(A.data)) and max(abs(A)@np.ones(len(raw)))<=2**28,
            "C59 integer contract")


def fit_t(t,delta):
    G=(t.ell+t.s)/(t.x[:,None]+t.s)
    M=np.asfortranarray(np.row_stack(t.Y).T)
    W=np.asfortranarray(la.solve(G.T,M,assume_a='gen',overwrite_b=True,check_finite=False).T)
    tick=clock()
    q=residue60.verify_fit(t,W,G)
    roots=residue60.roots(t.x)
    require(np.max(abs(W))<2.**100 and delta<.01,'unstable transform')
    require(np.all(np.isfinite([delta,q.total,q.transfer,q.online,t.tail,t.rho])) and
            min(delta,q.total,q.transfer,q.online,t.tail,t.rho)>=0.,'invalid bound')
    first=max(t.tail,(delta+q.total)/(1.-delta)*PAD)
    require(first<=TOL,f'unresolved full-precision fit {first:g}')
    build=single69.pack(W)
    Y=single69.unpack(build)
    cast,triangle,arith=envelope(t,W,Y)
    require(np.all(np.isfinite([cast,arith])) and min(cast,arith)>=0.,'invalid cast')
    cap=max(t.tail,(delta+t.rho+q.transfer+cast+arith)/(1.-delta)*PAD)
    require(np.isfinite(cap),'nonfinite conversion')
    mode='short' if cap<=TOL else 'residue'
    bound=cap if mode=='short' else first
    r=NS(mode=mode,k=t.k,sites=t.x,roots=roots,B=t.B,back=t.back,total=bound,
         record=NS(total=bound,first=first,cast=cast,packed=cap,transfer=q.transfer,
            source=delta,online=arith if mode=='short' else q.online,
            fitcheck=clock()-tick),P=t.P)
    if mode=='short':r.build=build
    else:r.W=W
    r.stored=(build.nbytes if mode=='short' else W.nbytes)+roots.nbytes+t.x.nbytes+t.B.nbytes
    return r


def run(A,raw,l,u,arm='early'):
    start=clock()
    contract(A,raw,l,u)
    l,u=int(l),int(u)
    if arm=='pivot':return calibrated(A,raw,l,u)
    require(arm in ('early','late','polar','middle'),'unknown strategy')
    b=sites(l,u)
    b.ell,b.upper=l,u
    b.B,b.back=lattice(raw)
    i,j=anchors(b)
    if arm=='middle':
        rho=np.log((u+b.s)/(l+b.s))
        i=j=int(np.argmin(abs(rho-.5*np.log(u/l))))
    ids=[i] if i==j else [i,j]
    seen={k:residue60.refine59.solve(A,b.B,b.s[k],l) for k in ids}
    orientation=clock()
    anchor=NS(Y={k:z.Y for k,z in seen.items()})
    P=pair(anchor,i,j) if i!=j else normalize(la.inv(la.qr(anchor.Y[i],mode='economic')[1]))
    elapsed=clock()-orientation
    if arm in ('late','polar'):
        for k in range(b.k):
            if k not in seen:seen[k]=residue60.refine59.solve(A,b.B,b.s[k],l)
        b.Y=np.stack([seen[k].Y for k in range(b.k)])
        b.err=np.stack([seen[k].err for k in range(b.k)])
        tick=clock()
        b.yn=norm(b.Y,axis=1)
        if arm=='polar':_,P=select(b)
        t=rotate(b,P)
        delta=0.
        check=clock()-tick
    else:
        tick=clock()
        require(np.max(abs(P))<=1. and np.min(np.max(abs(P),axis=0))>=.25,'coordinate scale')
        B=b.B@P
        back=tr_exact(P)@b.back
        eta=5*U*(norm(b.B,axis=0)@abs(P))*PAD+TINY
        data=[None]*b.k
        radii=[None]*b.k
        for k,z in seen.items():
            data[k]=z.Y@P
            radii[k]=((z.err+5*U*norm(z.Y,axis=0))@abs(P)+eta)*PAD+TINY
        check=clock()-tick
        for k in range(b.k):
            if k in seen:continue
            v=residue60.refine59.solve(A,B,b.s[k],l)
            seen[k]=v
            data[k]=v.Y
            radii[k]=v.err
        tick=clock()
        Y=np.stack(data)
        rad=np.stack(radii)
        sigma=residue60.lower(Y[0],rad[0])
        delta=(1+b.s[0]/b.ell)*np.sum(eta/sigma)*PAD
        require(delta<.01,'unresolved input change')
        tail=(delta+2.**-32)/(1.-delta)*PAD
        t=NS(k=b.k,x=b.x,s=b.s,rho=b.rho,ell=l,upper=u,B=B,back=back,
             Y=[np.asfortranarray(Y[:,:,i].T) for i in range(2)],err=rad.T,tail=tail,P=P)
        check+=clock()-tick
    ticks=sum(z.cert_ns+z.correction_ns for z in seen.values())*1.e-9
    tick=clock()
    # Statistical output only. The full verification uses directional distances.
    tmp=NS(Y=np.stack(t.Y,axis=2).transpose(1,0,2),err=t.err.T,s=t.s,upper=u,ell=l)
    tmp.yn=norm(tmp.Y,axis=1)
    sample,angle=certified_sine(tmp,np.eye(2))
    check+=clock()-tick
    obj=fit_t(t,delta)
    r=obj.record
    r.check=check+ticks+r.fitcheck
    r.orientation=elapsed
    r.factors=len(seen)
    r.anchors=ids
    r.sample=sample
    r.sine=angle
    r.sine_for='rounded source' if delta else 'exact transformed source'
    require(np.isfinite(obj.total) and 0.<=obj.total<=TOL,'unsupported result')
    r.setup=clock()-start
    return obj


if __name__=='__main__':
    from test70 import cases,exact
    import json
    prepare()
    for name,A,B,c,l,u,y in cases():
        for arm in ['late','early','middle','polar']:
            try:
                z=run(A,B,l,u,arm)
                X,s=ask(z,1,0)
                err=exact(z,c,(X,y),s)
                require(err<=z.total,'failed directional check')
                d=dict(name=name,mode=arm,err=err,**vars(z.record))
            except (ArithmeticError,ValueError) as why:d=dict(name=name,mode=arm,failure=str(why))
            print(json.dumps(d,default=lambda o:o.item()),flush=True)


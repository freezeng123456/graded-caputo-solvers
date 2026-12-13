"""Verified spatial weights and optional measured storage compression."""
from store68 import *
import lift68


def attempt(A,B,lo,hi,depth,info,limit=44,packed=True):
    validate(A,B,lo,hi)
    n=len(B)
    cap=min(2*(limit+1),n-n%2)
    grid=np.r_[0.,np.geomspace(lo*.002,hi*500,max(140,int(16*np.log(hi/lo))))]
    V=np.empty((n,cap),order='F')
    AV=np.empty_like(V,order='F')
    T=np.empty((cap,cap),order='F')
    C=np.zeros((cap,2))
    block,C[:2]=la.qr(B,mode='economic')
    for k in range(2,cap+1,2):
        tick=cpu()
        sl=slice(k-2,k)
        V[:,sl]=block
        AV[:,sl]=A@block
        T[:k,sl]=V[:,:k].T@AV[:,sl]
        T[sl,:k-2]=T[:k-2,sl].T
        T[sl,sl]=(T[sl,sl]+T[sl,sl].T)*.5
        Q=V[:,:k]
        try:
            shift,s=soon(T[:k,:k],Q,AV[:,:k],C[:k],A,lo,hi,depth,grid)
        except (ArithmeticError,ValueError,la.LinAlgError):
            shift,s=0.,0.
        info.trial+=cpu()-tick
        if s<=.97*TOL or k==cap:
            tick=cpu()
            z=propose(A,B,Q,depth)
            info.lift+=cpu()-tick
            tick=cpu()
            try:
                g,plan=certify68(A,B,lo,hi,z,loss=1.025)
            finally:info.check+=cpu()-tick
            info.steps.append(dict(rank=k,trial=s,**vars(g)))
            if g.total<=TOL:
                if not packed:
                    o=pack(z,B,g,plan)
                    o.mode='filtered'
                    return o
                tick=cpu()
                o,charge=compress(z,B,g,plan)
                info.packing=cpu()-tick
                info.check+=info.packing
                info.storage=vars(charge)
                return o
            shift=g.worst
            if g.zero+g.graph>.75*TOL or g.online>.6*TOL:
                raise ArithmeticError('arithmetic floor')
        if k==cap:break
        info.shifts.append(shift)
        Z=A.tocsc(copy=True)
        Z.setdiag(Z.diagonal()+shift)
        info.factors+=1
        X=spl.splu(Z,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                   options={'SymmetricMode':True}).solve(block)
        scale=la.norm(X)
        for _ in range(2):X-=Q@(Q.T@X)
        block,G=la.qr(X,mode='economic',check_finite=False)
        if min(abs(G.diagonal()))<1.e-13*scale:raise ArithmeticError('deflated candidate')
    raise ArithmeticError('basis limit')


def solve(A,raw,l,u,depth=None,limit=44,packed=True):
    if not __debug__:raise RuntimeError("assertions required")
    start=cpu()
    validate(A,np.zeros((len(raw),2)),l,u)
    require(raw.dtype==np.int64 and raw.shape==(len(raw),2) and l==17 and
            isinstance(u,(int,np.integer)) and 17<u<=2**28 and
            np.all(A.data==np.rint(A.data)) and max(abs(A)@np.ones(len(raw)))<=2**28,
            "outside integer solver contract")
    info=NS(depth=depth,shifts=[],steps=[],trial=0.,check=0.,lift=0.,factors=0,fallback=None)
    if depth is not None:
        B,back=lattice(raw)
        try:
            z=attempt(A,B,l,u,depth,info,limit,packed)
            z.back=back
            info.total=info.storage['cap'] if z.mode=='packed' else z.proof.total
            info.setup=cpu()-start
            z.record=info
            return z
        except (ArithmeticError,ValueError,la.LinAlgError) as why:
            info.fallback=str(why)
            info.failed_cpu=cpu()-start
    tick=cpu()
    try:
        d=residue60.solve(A,raw,l,u)
    except ArithmeticError as why:
        if str(why) not in ('nearly singular response','weak response lower bound'):
            raise
        # These two refusals occur after generating the full C60 bank.
        info.refused_cpu=cpu()-tick
        info.factors+=residue60.design(int(l),int(u),.78*TOL).k
        info.recoordinate=str(why)
        other,undo=pivot67.change(raw)
        d=residue60.solve(A,other,l,u)
        d.back=d.back@undo
    info.factors+=d.stats['nfactor']
    info.check+=1.e-9*d.stats['verify_ns']
    info.total=d.total
    info.setup=cpu()-start
    d.stored=d.stats['payload_bytes']
    d.record=info
    return d


def dispatch(d,alpha,p):
    return apply(d,alpha,p)


def initialize():
    lift68.compile_helper()
    online67.compile_helper()
    residue60.refine59.prepare()



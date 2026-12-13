"""Packed float32 constants, full binary64 products. Only accept checked casts."""
from weighted68 import *


def round_charge(X,Y):
    """X original real binary64 lift, Y exact decoded stored binary32."""
    require(Y.dtype==np.float64 and Y.shape==X.shape and np.max(abs(Y))<2.**41,'bad packed array')
    n=len(X)
    E=X-Y
    vn=norm(E,axis=0)
    G=E.T@E
    # Covers subtraction, tall Gram and positive sum. No assumption on the packer.
    return np.sqrt(np.max(np.sum(abs(G)+(n+5)*U*np.outer(vn,vn),axis=1)))*PAD+TINY


def assess_pack(z,g,plan,X,Y):
    require(Y.shape==X.shape and X.shape==(len(z.S),len(z.lam)+2*len(z.theta)),'lift shape')
    charge=round_charge(X,Y)
    shape=np.sqrt(1.+norm(z.H)**2*sum(1./t**2 for t in z.theta))*PAD
    storage=charge*shape/g.floor*PAD
    d=len(z.theta)
    reps=Y[:,len(z.lam):].reshape(len(Y),d,2).transpose(1,0,2)
    cast=NS(lam=z.lam,theta=z.theta,H=z.H,S=Y[:,:len(z.lam)],D=np.concatenate([reps,z.D[-1:]]))
    arithmetic=total(cast,g,plan.err,plan.base_err)
    cap=max((g.spatial+storage+arithmetic)*PAD,2.**-31)
    return NS(cap=cap,operator=charge,storage=storage,arithmetic=arithmetic,scale=shape)


def compress(z,B,g,plan):
    import lift68
    X=np.column_stack([z.S,*z.D[:-1]])
    build=lift68.pack(X)
    Y=lift68.unpack(build)
    test=assess_pack(z,g,plan,X,Y)
    if test.cap<=TOL:
        obj=NS(build=build,H=z.H,C=z.C,theta=z.theta,plan=plan,B=B,proof=g,mode='packed')
        obj.stored=plan.nbytes+build.nbytes+sum(x.nbytes for x in [z.H,z.C,z.theta,B])
        return obj,test
    obj=pack(z,B,g,plan)
    obj.mode='filtered'
    return obj,test


def apply(obj,alpha,p):
    if obj.mode!='packed':return dispatch(obj,alpha,p)
    import lift68
    if not (0<=alpha<=1 and p>=0):raise ValueError("invalid query")
    if p>2**60:return obj.B.copy(),F(1)/(1+F(p))
    w=online67.weights(obj.plan,alpha,p)
    reduced=w[:,0,None]*obj.C
    if len(obj.theta):
        coeff=obj.H@(w[:,1:].T[:,:,None]*obj.C)
        reduced=np.vstack((reduced,-(coeff/obj.theta[:,None,None]).reshape(-1,2)))
    return lift68.apply(obj.build,reduced),F(1)


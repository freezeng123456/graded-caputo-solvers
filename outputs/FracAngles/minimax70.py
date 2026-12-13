"""Worst-angle proposals from a bank of two-column snapshots."""
from angle70 import *
from scipy.spatial import ConvexHull,QhullError


def normalize(W):
    scale=np.frexp(np.max(abs(W),axis=0))[1]
    p=np.ldexp(W,-scale)
    tr_exact(p)
    return p


def frames(b):
    """The matrices may be badly conditioned. Used only for proposals."""
    return np.stack([la.qr(Y,mode="economic",check_finite=False)[1] for Y in b.Y])


def polar(R):
    middle=la.inv(R[len(R)//2])
    Q=R@middle
    G=Q.transpose(0,2,1)@Q
    a,c,b=G[:,0,0],G[:,1,1],G[:,0,1]
    det=abs(np.linalg.det(Q))
    rows=np.column_stack(((a-c)*.5,b,(a+c)*.5))/det[:,None]
    if np.linalg.cond(rows)>1.e11:raise ArithmeticError('flat hull')
    hull=ConvexHull(np.vstack([rows,-rows]))
    r=hull.equations
    v=r[:,:3]/(-r[:,3,None])
    v/=np.max(abs(v@rows.T),axis=1)[:,None]
    q=v[:,0]**2+v[:,1]**2-v[:,2]**2
    i=q.argmax()
    if q[i]<=0:raise ArithmeticError('no spacelike direction')
    x,y,t=v[i]
    phi=np.arctan2(y,x)
    delta=np.arctan2(np.sqrt(q[i]),t)
    ang=.5*np.array([phi+delta,phi-delta])
    P=np.stack([np.cos(ang),np.sin(ang)])
    return normalize(middle@P)


def jdi(R):
    # Small sum-of-squares joint diagonalizer. Lorentz quadratic formulation.
    Z=la.inv(R[len(R)//2])
    X=R@Z
    G=X.transpose(0,2,1)@X
    a,c,b=G[:,0,0],G[:,1,1],G[:,0,1]
    rows=np.column_stack(((a-c)*.5,b,(a+c)*.5))/abs(np.linalg.det(X))[:,None]
    _,D=la.eigh(np.diag([1.,1.,-1.]),rows.T@rows)
    x,y,t=D[:,-1]
    q=x*x+y*y-t*t
    if not q>0:raise ArithmeticError('nonpositive quadratic form')
    phi=np.arctan2(y,x)
    delta=np.arctan2(np.sqrt(q),t)
    ang=.5*np.array([phi+delta,phi-delta])
    return normalize(Z@np.stack([np.cos(ang),np.sin(ang)]))


def certified_sine(b,P):
    """Conservative uniform lower bounds using verified snapshot correlations."""
    Y=b.Y@P
    n=norm(Y,axis=1)
    require(np.min(n)>1e-28,'source norm')
    delta=((b.err+5*U*b.yn)@abs(P))*PAD+TINY
    c=np.abs(np.sum(Y[:,:,0]*Y[:,:,1],axis=1))/(n[:,0]*n[:,1])+5.e-10
    cor=c+2*PAD*np.sum(delta/n,axis=1)+1.e-13
    if np.max(cor)>=1.:return 0.,0.
    h=1.-np.max(cor)
    w=(b.ell+b.s)/(b.upper+b.s)
    require(np.all(np.diff(w)>0),'nonincreasing projective grid')
    v=w[1:]/w[:-1]
    ch=(1+v)/(2*np.sqrt(v))
    R=max((w[0]*b.upper/b.ell)**2,1/w[-1]**2,np.max(ch*(ch+1)/2))*PAD
    K=(2.-h)/h*R*PAD
    return np.sqrt(h*(2-h))/PAD,2*np.sqrt(K)/(1.+K)/PAD


def proposals(b):
    Q=frames(b)
    i,j=anchors(b)
    yield 'input',np.eye(2)
    yield 'middle',normalize(la.inv(Q[len(Q)//2]))
    yield 'quarter',pair(b,i,j)
    # New minimax-spacing positions. Select two existing shifts by brute force
    # since the number of solved snapshots never exceeds 70.
    w=(b.ell+b.s)/(b.upper+b.s)
    def loss(ij):
        i,j=ij
        v=w[j]/w[i]
        ch=(1+v)/(2*np.sqrt(v))
        return max((w[i]*b.upper/b.ell)**2,1/w[j]**2,ch*(1+ch)/2)
    i,j=min(((i,j) for i in range(len(w)) for j in range(i+1,len(w))),key=loss)
    yield 'spacing',pair(b,i,j)
    for key,foo in [('jdi',jdi),('polar',polar)]:
        try:
            yield key,foo(Q)
        except (ArithmeticError,ValueError,QhullError,la.LinAlgError):
            continue


def select(b):
    R=frames(b)
    def merit(P):
        Y=R@P
        return np.min(abs(np.linalg.det(Y))/np.prod(norm(Y,axis=1),axis=1))
    return max(proposals(b),key=lambda z:merit(z[1]))


if __name__=='__main__':
    from test70 import cases
    from scipy.sparse import diags
    import json
    prepare()

    def tests():
        for name,A,B,_,l,u,_ in cases():
            yield name,A,B,l,u
        # Integer three-level obstruction, with unit ratio v_1+v_2 at the middle.
        q=3900
        A=diags([17*q*q,17*q,17],format='csr',dtype=float)
        raw=np.array([[q,0],[105,105],[0,1]],dtype=np.int64)
        yield 'tripod',A,raw,17,17*q*q
        A,raw,l,u=train(31,256)
        yield 'contrast',A,raw,l,u
    for name,A,B,l,u in tests():
        b=gather(A,B,l,u)
        for tag,P in proposals(b):
            sample,allshift=certified_sine(b,P)
            r=dict(name=name,tag=tag,sample=sample,uniform=allshift)
            try:
                z=solve_rotated(b,P)
                r.update(total=z.total,mode=z.mode)
            except (ArithmeticError,ValueError) as why:
                r.update(reason=str(why))
            print(json.dumps(r),flush=True)


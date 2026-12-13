"""Local energy correction for causal L1. No time-grid-sized dense work."""
from early77 import *


def diag(d):
    a=arb_mat(len(d),len(d))
    for j,x in enumerate(d):a[j,j]=x
    return a


def ground(n,g,beta,m,extra=1):
    """Work with unscaled t_j=j^g, in physical weighted coordinates."""
    if not 1<=m<=n or extra<1:raise ValueError('prefix')
    D=grid(1 if m==1 else m,g,beta,m)/(arb(m)**(g*scalar(beta)))
    if m==n:return D,D+D.transpose()
    p=1-scalar(beta)
    end=min(n,m+extra)
    t=[j**g for j in range(end+1)]
    step=[t[j+1]-t[j] for j in range(end)]
    cost=[arb(0) for i in range(m)]
    for a in range(m+1,end+1):
        x=[positive_power(t[a]-t[j],p) for j in range(m+2)]
        slopes=[(x[j]-x[j+1])/step[j] for j in range(m+1)]
        for i in range(m):cost[i]+=step[a-1]*(slopes[i+1]-slopes[i])
    if end<n:
        # Integral from t_end to infinity of the nonnegative decreasing difference.
        x=[positive_power(t[end]-t[j],p+1) for j in range(m+2)]
        av=[(x[j]-x[j+1])/((1+p)*step[j]) for j in range(m+1)]
        for i in range(m):cost[i]+=av[i]-av[i+1]
    loss=diag([c/(step[i]*(1+p).gamma()) for i,c in enumerate(cost)])
    return D,D+D.transpose()-loss


def sylvester(D,R):
    # D^T W+W D=R in triangular order. All enclosures independently retained.
    m=D.nrows()
    W=arb_mat(m,m)
    for i in range(m-1,-1,-1):
        for j in range(m-1,i-1,-1):
            x=R[i,j]
            for a in range(i+1,m):x-=D[a,i]*W[a,j]
            for a in range(j+1,m):x-=W[i,a]*D[a,j]
            W[i,j]=W[j,i]=x/(D[i,i]+D[j,j])
    return W


def quick(D,K,B):
    c=np.diag(floats(D))**.5
    w=c[:,None]*c[None,:]
    a,v=la.eigh(floats(K)/w)
    return NS(X=((v*np.maximum(-a,0))@v.T)*w,status='negative part')


def tuned(D,K,B):
    n=D.nrows()
    S=mapping(n)
    D,K,B=map(floats,(D,K,B))
    k=S.r
    def svec(X):return X[...,S.row,S.col]*S.s
    I=np.eye(n)
    rows=[]
    rhs=[]
    def cone(T,M,b):
        rows.append(np.column_stack((svec(T).T,svec(M))))
        rhs.append(svec(b))
    c=np.diag(D)**.5
    w=c[:,None]*c[None,:]
    R=(D.T@S.E+S.E@D)/w
    cone(-R,np.zeros_like(I),0.*I)
    cone(-R,np.zeros_like(I),K/w)
    cone(S.E-B.T@S.E@B,-I,0.*I)
    config=cl.DefaultSettings()
    config.verbose=False
    config.max_threads=1
    config.max_iter=85
    solver=cl.DefaultSolver(sp.csc_matrix((k+1,k+1)),np.r_[np.zeros(k),1.],
                            sp.csc_matrix(np.vstack(rows)),np.concatenate(rhs),
                            [cl.PSDTriangleConeT(n) for _ in rows],config)
    sol=solver.solve()
    W=np.zeros_like(I)
    W[S.row,S.col]=W[S.col,S.row]=np.asarray(sol.x[:-1])/S.s
    return NS(X=D.T@W+W@D,status=str(sol.status))


def admit(D,K,B,method=quick):
    n=D.nrows()
    if checked_pd(K):return NS(factor=1.,status='accretive',metric=1.,slack=0.)
    out=method(D,K,B)
    # Symmetrize and convert exactly to balls. Shift a diagonal to repair both tests.
    A=arb_mat(out.X.tolist())
    R=(A+A.transpose())/2
    L=diag([1/D[j,j].sqrt() for j in range(n)])
    correction=upper_max(repair(L*R*L),repair(L*(K+R)*L))
    R=R+diag([correction*D[j,j] for j in range(n)])
    if not (checked_pd(R) and checked_pd(K+R)):raise ArithmeticError('metric slacks')
    W=sylvester(D,R)
    t=largest(W-B.transpose()*W*B)
    return NS(factor=up((1+t).sqrt()),metric=up((1+largest(W)).sqrt()),
              status=out.status,slack=up(correction))


def certify(n,g,beta,poles,margin=0,extra=1,opt=True,full=False):
    start=cpu()
    q=weights(n,g,beta)
    if not q:return dict(n=n,g=g,k=len(poles),factor=1.,metric=1.,m=0)
    m=min(n,len(q)+margin)
    if m<len(q):raise ValueError('margin')
    D,K=ground(n,g,beta,m,extra)
    scale=arb(n)**(g*scalar(beta))
    C=[cayley(D,z/scale) for z in poles]
    B=product(C)
    allsites=lower(B.transpose()*B)
    lo=upper_max(arb(1),allsites)
    for c in C:lo=upper_max(lo,lower(c.transpose()*c))
    basic=admit(D,K,B)
    row=dict(n=n,g=g,m=m,k=len(poles),physical=up(q[0].sqrt()),lower=down(lo.sqrt()),
             product=down(allsites.sqrt()),factor=basic.factor,metric=basic.metric,quick=cpu()-start)
    if opt:
        tick=cpu()
        try:
            r=admit(D,K,B,tuned)
            row.update(tuned=r.factor,tuned_metric=r.metric,status=r.status,
                       repair=r.slack,tuning=cpu()-tick)
        except Exception as e:row['failed']=repr(e)
    if full:
        if m!=n:raise ValueError('full')
        out=enclose(C,propose(C))
        row.update(low=down(out.low),high=up(out.high),chain=out.optimization+out.check)
    return row


if __name__=='__main__':
    for g,n in [(10,2),(10,5),(12,6)]:
        for p in [[1,2,4],[17,36,80,190,300]]:
            print(json.dumps(certify(n,g,F(1,2),list(map(arb,p)),margin=n,full=True)),flush=True)
    d=design(17,2**28)
    for n in [32,128,512,2048]:
        print(json.dumps(certify(n,10,F(1,2),[arb(float(x)) for x in d.x])),flush=True)


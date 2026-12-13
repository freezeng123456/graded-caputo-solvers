"""Leading-block chain certificate. Every accepted bound holds on every prefix."""
from metric77 import *


def short_chain(D,K,ps):
    n=D.nrows()
    I=eye(n)
    L=zero(n)
    for p in reversed(ps):
        V=(D+I*p).inv()
        C=I-2*p*V
        target=mid(C.transpose()*L*C-2*p*(V.transpose()*K*V)-L)
        v,w=la.eigh(floats(target))
        A=arb_mat(((w*np.maximum(v,0.))@w.T).tolist())
        candidate=(A+A.transpose())/2
        # Use exact interval residuals even when the proposal was inaccurate.
        T=C.transpose()*L*C-2*p*(V.transpose()*K*V)-L
        delta=upper_max(repair(candidate),repair(candidate-T))
        add=candidate+delta*I
        if not (checked_pd(add) and checked_pd(add-T)):raise ArithmeticError('chain repair')
        L=L+add
    return up((1+largest(L)).sqrt())


def certificate(n,g,beta,poles,do_chain=True,extra=2,margin=0):
    if not n>=1 or not poles or not all(z>0 and z.is_finite() for z in poles):
        raise ValueError('domain')
    start=cpu()
    q=weights(n,g,beta)
    if not q:
        return NS(factor=1.,common=1.,prefix=0,elapsed=cpu()-start,cond=1.,strategy='direct')
    m=min(n,len(q)+margin)
    if m<len(q):raise ValueError('short prefix')
    D,K=ground(n,g,beta,m,extra)
    scale=arb(n)**(g*scalar(beta))
    ps=[v/scale for v in poles]
    W=up(q[0].sqrt())
    info=NS(prefix=m,cond=W)
    estimates={'diagonal':W}
    common={'diagonal':W}
    if checked_pd(K):
        estimates['direct']=common['direct']=1.
    else:
        B=product([cayley(D,p) for p in ps])
        try:
            h=admit(D,K,B)
            estimates['complement']=h.factor
            estimates['common']=common['lyapunov']=h.metric
        except (ArithmeticError,ValueError,ZeroDivisionError):pass
        if do_chain:
            try:estimates['chain']=short_chain(D,K,ps)
            except (ArithmeticError,ValueError,ZeroDivisionError):pass
    info.values=estimates
    info.factor=min(estimates.values())
    info.strategy=min(estimates,key=estimates.get)
    info.common=min(common.values())
    info.elapsed=cpu()-start
    if not 1.<=info.factor<=info.common<1.e150:raise ArithmeticError('condition')
    return info


def tests():
    for g,n in [(10,2),(10,5),(12,6)]:
        b=F(1,2)
        D=grid(n,g,b,n)
        for p in [[1,2,4],[17,36,80,190,300]]:
            poles=list(map(arb,p))
            z=certificate(n,g,b,poles)
            e=solve(D,poles)
            row=dict(n=n,g=g,p=p,low=down(e.low),high=up(e.high),**vars(z))
            assert row['low']<=z.factor
            print(json.dumps(row),flush=True)
    d=design(17,2**28)
    for n in [32,128,512,2048]:
        ps=list(map(lambda z:arb(float(z)),d.x))
        b=F(1,2)
        a=certificate(n,10,b,ps)
        print(json.dumps(dict(n=n,g=10,k=d.k,**vars(a))),flush=True)


if __name__=='__main__':tests()

"""Small arithmetic regressions, independent of any PDE data."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
import numpy as np

import half78

getcontext().prec = 170


def atan_bracket(k):
    a = sum(F((-1)**j,(2*j+1)*k**(2*j+1)) for j in range(17))
    return a-F(1,35*k**35), a


def check_constant():
    a,b = atan_bracket(5)
    c,d = atan_bracket(239)
    L,H = 16*a-4*d, 16*b-4*c
    g = F(float.fromhex('0x1.c5bf891b4ef6bp-1'))
    assert 4*(g-F(1,2**54))**2 < L < H < 4*(g+F(1,2**54))**2


def atan(k):
    return sum(D((-1)**j)/((2*j+1)*k**(2*j+1)) for j in range(130))


gamma32 = (16*atan(5)-4*atan(239)).sqrt()/2


def weights(n,g):
    t=[(D(i)/n)**g for i in range(n+1)]
    step=[t[j+1]-t[j] for j in range(n)]
    rows=[]
    for i in range(n):
        r=[(t[i+1]-v).sqrt() for v in t[:i+2]]
        a=[(r[j]-r[j+1])/(gamma32*step[j]) for j in range(i+1)]
        rows.append([a[j]-a[j+1] for j in range(i)]+[a[i]])
    return rows, step


def ref(rows,step,p,c,out):
    v=[]
    num=den=worst=D(0)
    for i,(row,h,y) in enumerate(zip(rows,step,out)):
        x=(c[i]-sum(b*z for b,z in zip(row,v)))/(row[-1]+D(float(p)))
        v.append(x)
        num+=h*(x-D(float(y)))**2
        den+=h*x*x
        if den:
            worst=max(worst,num/den)
        else:
            assert not y
    return float(worst.sqrt())


def short_test(n,g):
    G=half78.grid(n,g)
    rows,step=weights(n,g)
    # Prescribe an impulse in the solution. Almost the entire load cancels.
    source=[row[0]/(4*rows[0][0]) for row in rows]
    source[0]+=D(1)/(4*rows[0][0])
    p=np.array([1.,1.+2.**-52,1.25,128.,2.**28])
    M=G.norm_bound()
    bound=G.bound()
    err=0.
    for c in (source, [D(0)]*(n//3)+[D(-1)**i*D(2)**(-(i*83)%321-320)
                                      for i in range(n-n//3)]):
        h=np.array([float(z) for z in c])
        y=G.evaluate(p,h)
        assert np.array_equal(G.evaluate(np.resize(p,80),h),np.tile(y,(16,1)))
        for a,z in zip(p,y):
            err=max(err,ref(rows,step,a,c,z))
        assert err<=bound
    A=np.zeros((n,n))
    for i,row in enumerate(rows): A[i,:i+1]=row
    w=np.array(step,float)
    for x in p:
        mat=A+np.eye(n)*x
        H=np.linalg.inv(mat/np.diag(mat)[:,None])*np.sqrt(w[:,None]/w[None,:])
        assert np.linalg.norm(H,2)<=G.norm_bound(x)<=M
    print(f'n={n} gamma={g} max_prefix={err:.5g} bound={bound:.5g} M={M:.6g}')


def edge_test():
    n,g=2048,14
    G=half78.grid(n,g)
    # Independent evaluation by direct differencing at the most graded edge.
    t=lambda j: (D(j)/n)**g
    worst=D(0)
    for i in (2,16,1025,n):
        def a(j):
            return ((t(i)-t(j-1)).sqrt()-(t(i)-t(j)).sqrt())/(gamma32*(t(j)-t(j-1)))
        for j in (1,i//2,i-1):
            r=D(float(G._q[(i-1)*(i-2)//2+j-1]))/(a(j+1)-a(j))
            worst=max(worst,abs(1-r)/D(half78.U))
    assert worst<=19
    assert not G.evaluate(np.array([1.,2.**28]),np.zeros(n)).any()
    assert G.bound()<1e-8
    print(f'edge coefficient max relative error in u={float(worst):.5g}')


if __name__=='__main__':
    check_constant()
    half78.prepare()
    for n,g in ((1,1),(17,4),(65,10),(65,14)): short_test(n,g)
    edge_test()

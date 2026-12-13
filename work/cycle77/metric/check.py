"""Exact integer enclosures for beta=1/2 and t_n=n^g, S multiplied by Gamma(3/2)."""
from math import isqrt

Q = 10**60
def up(a, b):
    return -((-a)//b)

def trial(g, m):
    r = 2*g
    assert m >= r
    t = [i**g for i in range(m+2)]
    h = [0]+[t[j]-t[j-1] for j in range(1,m+2)]
    sq = lambda x: isqrt(Q*Q*x)
    bmat = [[0]*(i+1) for i in range(m+1)]
    bplus = [[0]*(i+1) for i in range(m+1)]
    columns = [0]*(m+1)
    for n in range(1,m+2):
        roots = [sq(t[n]-t[i]) for i in range(n+1)]
        low = [0]+[(Q*Q)//(roots[i-1]+roots[i]+2) for i in range(1,n+1)]
        high = [0]+[up(Q*Q,roots[i-1]+roots[i]) for i in range(1,n+1)]
        for i in range(1,n):
            lo = max(0,h[n]*(low[i+1]-high[i]))
            hi = h[n]*(high[i+1]-low[i])
            if n <= m:
                columns[i] += lo
                bmat[n][i] = -hi
                bplus[n][i] = -lo
            else:
                # upper bound of first omitted step plus the remaining integral
                def meanroot(j, upper):
                    x,y = t[n]-t[j-1],t[n]-t[j]
                    if upper:
                        return up(2*(x*(roots[j-1]+1)-y*roots[j]),3*h[j])
                    return 2*(x*roots[j-1]-y*(roots[j]+1))//(3*h[j])
                integ = hi + meanroot(i,True)-meanroot(i+1,False)
                # delta <= 13/48 * (step ratio - 1)
                cap = up((sq(h[i])+1)*(48*h[i]+13*(h[i+1]-h[i])),48*h[i])-columns[i]
                b = min(integ,cap)
                assert b > 0
                bmat[i][i] = 2*sq(h[i])-b
                bplus[i][i] = 2*(sq(h[i])+1)
    # Off-diagonals stay negative. Each lower (upper) entrywise bound
    # propagates to another lower (upper) bound through a positive pivot.
    def eliminate(A, j, lower):
        pivot=A[j][j]
        assert pivot > 0,(g,m,j,pivot)
        for a in range(1,j):
            for k in range(1,a+1):
                p=A[j][a]*A[j][k]
                A[a][k] -= up(p,pivot) if lower else p//pivot
    for j in range(m,r,-1):
        eliminate(bmat,j,True)
        eliminate(bplus,j,False)
    trace = sum(up(bplus[i][i]-bmat[i][i],h[i]) for i in range(1,r+1))
    for j in range(r,1,-1):
        eliminate(bmat,j,True)
        eliminate(bplus,j,False)
    lo,hi=bmat[1][1],bplus[1][1]
    verdict='yes' if lo>0 else 'no' if hi<0 else '?'
    print(g,r,m,verdict,lo*10**8//Q,up(hi*10**8,Q),up(trace*10**12,Q))

if __name__ == '__main__':
    print('gamma r m all_accretive lo*1e8 hi*1e8 gap_upper*1e12')
    for g in (5,6,7,8,9):
        for m in (24,48,96):
            trial(g,m)

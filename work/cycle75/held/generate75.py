"""Reproduce the sealed C75 cases in an empty directory. No solves."""
from pathlib import Path
from math import isqrt
import argparse
import numpy as np

SEED = 0xfd2f3b7aaa411dcaa8397f5c7105410fe4fa001c

def path(rng, n, high):
    # Geometrically graded conductances along independently phased runs.
    # The edge sets are injective to avoid any axial reflection symmetries.
    used = set()
    weights = []
    while len(weights) < n-1:
        width = int(rng.integers(7, 27))
        upslope = int(rng.integers(0, 2))
        for k in range(width):
            if len(weights) == n-1:
                break
            j = k if upslope else width-1-k
            power = (j*20)//(width-1)
            nominal = high >> (20-power)
            lo = (nominal*29)//32
            hi = nominal+1
            value = int(rng.integers(lo, hi))
            while value in used:
                value += 1
            weights.append(value)
            used.add(value)
    s,t = sorted(map(int,rng.choice(np.arange(3,n-5),2,replace=False)))
    if t-s < 4:
        s,t = n//7,n*5//7
    weights[s] = 1
    weights[t] = high-1
    weights[t+1] = high
    return np.asarray(weights,dtype='<i8')


def localized(rng, m, n):
    # Highly concentrated input with several much smaller off-axis needles.
    # A unit determinant mix leaves exact integer information in both columns.
    f = np.zeros((m,n),dtype=np.int64)
    g = np.zeros_like(f)
    i,j = int(rng.integers(9,m-9)), int(rng.integers(9,n-9))
    f[i,j] = 142
    for u in range(-5,6):
        k = (i+u,j+(u*u+u)//6)
        if u:
            f[k] = int(rng.integers(1,105))//abs(u)+1
        g[k] = int(rng.choice([-3,-2,-1,1,2,3]))
    for k in range(9):
        u,v = int(rng.integers(m)), int(rng.integers(n))
        if not f[u,v]:
            g[u,v] = 1-2*(k%2)
    f *= (1<<42)+int(rng.integers(1<<28,1<<35))
    p,q = 8*f + 5*g, 13*f + 8*g
    # Sum of p projected onto the constant mode lower bounds its norm.
    # This proves cancellation under every nonnegative real resolvent and
    # inverse power too, since the constant eigenvector has largest gain.
    assert m*n*sum(int(x)**2 for x in g.flat)*10**26 < sum(map(int,p.flat))**2
    return p,q,(13,-8),g


def broadband(rng,w0,w1):
    x,y = np.indices((len(w0)+1,len(w1)+1),dtype=np.int64)
    # A pair of crossing chirps gives two independent spatial frequencies.
    h = ((x*x+5*x*y-7*y+int(rng.integers(927)))//927)%2
    v = ((2*y*y-3*x*y+17*x+int(rng.integers(431)))//431)%2
    ripple = (1-2*h)*(2+((x+2*y)%7)) + (1-2*v)*(4+((3*x-y)%11))
    f = (6000 * (ripple+4)) + rng.integers(-800,801,size=x.shape)
    # Direction-dependent edge currents. Integer square-root weighting
    # retains weak layers at many scales. Prescribe a small constant mode.
    jx = np.array([isqrt(int(t)) for t in w0])[:,None]
    jy = np.array([isqrt(int(t)) for t in w1])[None,:]
    jx = jx * (ripple[1:] + rng.integers(-17,18,size=x[1:].shape))
    jy = jy * (ripple[:,:-1] + rng.integers(-11,12,size=x[:,:-1].shape))
    g = np.full_like(f,9)
    g[1:] += jx
    g[:-1] -= jx
    g[:,1:] += jy
    g[:,:-1] -= jy
    assert int(g.sum()) == 9*g.size
    # Independent check on excitation far above the constant mode.
    energy = sum(int(t)*sum(int(z)**2 for z in a) for w,d in (
        (w0,np.diff(g,axis=0)), (w1,np.diff(g,axis=1).T)) for t,a in zip(w,d))
    assert energy > (1<<24)*sum(int(z)**2 for z in g.flat)
    return 31*f+7*g,53*f+12*g,(53,-31),-g


def check_write(folder,name,w0,w1,src):
    p,q,c,witness = src
    m,n = len(w0)+1,len(w1)+1
    assert p.shape == q.shape == (m,n)
    B = np.ascontiguousarray(np.column_stack((p.ravel(),q.ravel())),dtype='<i8')
    c = np.asarray(c,dtype='<i8')
    for w in [w0,w1]:
        assert 0 < w.min() and w.max() > 10_000_000*w.min()
        assert len(set(map(int,w))) == w.size
    rowsum = 17+2*sum(int((w[:-1]+w[1:]).max()) for w in (w0,w1))
    assert 2**26 < rowsum <= 2**28
    assert 0 < np.abs(B).max() < 2**53
    assert np.any(witness) and np.array_equal(B@c,witness.ravel())
    assert sum(map(abs,map(int,c)))*int(np.abs(B).max()) < 2**63
    a,b = map(int,B[np.argmax(abs(B[:,0]))])
    assert any(a*int(s) != b*int(t) for t,s in B)
    pack = dict(w0=w0,w1=w1,B=B,c=c)
    out = folder / name
    with out.open('xb') as file:
        np.savez(file,**pack)
    with np.load(out,allow_pickle=False) as z:
        assert set(z.files)==set(pack)
        for k,ref in pack.items():
            arr = z[k]
            assert np.array_equal(ref,arr)
            assert arr.dtype == np.dtype('<i8') and arr.flags.c_contiguous


def main(folder):
    if not __debug__:
        raise RuntimeError('assertions required')
    folder.mkdir(parents=True,exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    for name,m,n,u,v in [('grid_a.npz',101,97,29192703,32790151),
                         ('grid_b.npz',145,139,36627911,30044507)]:
        w0 = path(rng,m,u)
        w1 = path(rng,n,v)
        src = localized(rng,m,n) if name=='grid_a.npz' else broadband(rng,w0,w1)
        check_write(folder,name,w0,w1,src)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('empty_directory',type=Path)
    main(parser.parse_args().empty_directory)

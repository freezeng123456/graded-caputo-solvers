"""Create sealed C78 inputs in an empty directory. Uses only integer algebra.

Reproducibility environment: Python 3.9, NumPy 1.26.4. All axes use C ordering.
The two paths define 17 I + X (x) I + I (x) Y, with (x) the Kronecker product.
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np


SEED = 0x02f8248900e6adfc214aa55f286ce8c8


def path(rng, lengths, bands, weak):
    """Transmission layers with distinct, jittered conductances."""
    assert len(lengths) == len(bands)
    edges = []
    for length, (low, high) in zip(lengths, bands):
        while length:
            value = int(rng.integers(low, high+1))
            if value not in edges:
                edges.append(value)
                length -= 1
    edges[weak[0]] = weak[1]
    return np.array(edges, dtype='<i8')


def cap(x, y, u, v, a, b):
    return np.maximum(0, 100 - ((x-u)*10//a)**2 - ((y-v)*10//b)**2)


def grid_a(rng):
    hot = (26_000_000, 33_470_000)
    cool = (11, 7_000)
    mid = (230_000, 2_100_000)
    w0 = path(rng, [6, 4, 11, 5, 7, 5], [mid, cool, hot, mid, cool, hot], (9, 2))
    w1 = path(rng, [8, 7, 4, 9, 5, 9], [hot, cool, mid, hot, cool, mid], (28, 1))
    x, y = np.indices((39, 43), dtype='<i8')
    f = (4*cap(x, y, 12, 30, 13, 10) - 3*cap(x, y, 30, 12, 14, 12)
         + 59*((x-2*y+31)**2 < 36) - 23)
    s = ((1 << 39) + int(rng.integers(1, 1 << 21)))*f
    r = (cap(x, y, 20, 13, 6, 17) - cap(x, y, 9, 31, 5, 6)
         + (1-2*((x+2*y//3) % 2))*rng.integers(1, 29, x.shape))
    # Determinant -1. Both columns are themselves exactly binary64 integers.
    # Products with the witness generally require more than 53 bits.
    p, q = 19*s + 8*r, 31*s + 13*r
    assert np.array_equal(31*p - 19*q, r)
    assert max(abs(int(t)) for t in r.ravel()) * 10**14 < 31*int(abs(p).max())
    return w0, w1, p, q, (31, -19), 64


def grid_b(rng):
    hot = (21_000_000, 33_390_000)
    cold = (7, 101)
    mid = (450_000, 6_000_000)
    mild = (300, 87_000)
    w0 = path(rng, [10, 3, 8, 6, 5, 3, 11, 5],
              [hot, cold, mid, mild, hot, cold, hot, mid], (33, 1))
    w1 = path(rng, [3, 9, 4, 12, 7, 5, 6, 8],
              [mild, hot, cold, hot, mid, cold, hot, mild], (12, 2))
    x, y = np.indices((52, 55), dtype='<i8')
    s = ((1 << 28) + int(rng.integers(1, 1 << 22))) * (
        3*cap(x, y, 37, 37, 16, 23) - 4*cap(x, y, 8, 14, 14, 11)
        + 27*(2*(x >= 34)-1) + 18*(2*(y >= 13)-1))
    # Oblique strip waves, checkerboard, jump across a weak contact and noise.
    v = (19*(2*(x >= 34)-1) + (1-2*((3*x+y)//4 % 2))*(11+y//3)
         + (1-2*((x+y) % 2))*cap(x, y, 32, 28, 21, 18)
         + rng.integers(-4, 5, x.shape))
    # Conservative interface forcing, including the 17 I term.
    r = 17*v
    dx = w0[:, None]*(v[1:] - v[:-1])
    dy = w1[None, :]*(v[:, 1:] - v[:, :-1])
    r[:-1] -= dx
    r[1:] += dx
    r[:, :-1] -= dy
    r[:, 1:] += dy
    p, q = 9*s + 5*r, 16*s + 9*r
    assert np.array_equal(16*p - 9*q, -r)
    return w0, w1, p, q, (16, -9), 92


def histories(rng, witness, n):
    # The first history stays in the cancellation direction. The second
    # repeatedly changes direction. The third includes an alternating burst,
    # an inactive window, then repeated returns to the cancellation direction.
    c = np.zeros((3, n, 2), dtype='<i8')
    t = np.arange(n-1)
    mult = (1-2*((t*(t+3)//5) % 2)) * (1 + (7*t + t*t) % 33)
    mult[0], mult[-1] = 1, -33
    c[0, 1:] = mult[:, None]*np.array(witness)
    t = np.arange(n-5)
    c[1, 5:, 0] = (1-2*((t//7) % 2))*(5*t + 13) + rng.integers(-12, 13, len(t))
    c[1, 5:, 1] = ((t*t*7 + 11*t + 149) % 617)-308
    c[1, 5::9] = witness
    t = np.arange(n-9)
    c[2, 9:] = rng.integers(1, 25, (len(t), 1))*np.array(witness)
    c[2, 9:] *= (1-2*(t % 2))[:, None]
    c[2, 10::4, 1] += 1
    c[2, 11::6, 0] -= 1
    c[2, n//2:n//2+6] = 0
    c[2, -1] = witness
    assert [int(np.nonzero(row.any(axis=1))[0][0]) for row in c] == [1, 5, 9]
    assert all(np.any(np.all(row == witness, axis=1)) for row in c)
    assert np.max(np.abs(c)) <= 1024
    return np.ascontiguousarray(c, dtype='<f8')


def create(folder, name, rng, data):
    w0, w1, p, q, witness, n = data
    assert p.shape == q.shape == (len(w0)+1, len(w1)+1)
    B = np.ascontiguousarray(np.column_stack((p.ravel(), q.ravel())), dtype='<i8')
    assert 0 < abs(B).max() <= 2**53
    i = int(np.argmax(abs(B[:, 0])))
    assert any(int(B[i, 0])*int(v) != int(B[i, 1])*int(u) for u, v in B)
    for w in (w0, w1):
        assert 0 < w.min() and w.max() >= 10**7*w.min()
        assert len(set(w.tolist())) == len(w)
    rowsum = 17 + 2*sum(int((w[1:] + w[:-1]).max()) for w in (w0, w1))
    assert 2**24 <= rowsum <= 2**28
    c = histories(rng, witness, n)
    assert c.shape == (3, n, 2)
    arrays = dict(w0=w0, w1=w1, B=B, c=c)
    target = folder / name
    with target.open('xb') as out:
        np.savez(out, **arrays)
    with np.load(target, allow_pickle=False) as loaded:
        assert set(loaded.files) == set(arrays)
        for key, arr in arrays.items():
            a = loaded[key]
            assert a.flags.c_contiguous and a.dtype == arr.dtype and np.array_equal(a, arr)


def main(folder):
    if not __debug__:
        raise RuntimeError('enable assertions')
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve()
    if any(p.resolve() != source for p in folder.iterdir()):
        raise FileExistsError('choose an empty directory')
    if folder.resolve() != source.parent:
        with (folder / source.name).open('xb') as dest:
            dest.write(source.read_bytes())
    rng = np.random.Generator(np.random.PCG64(SEED))
    create(folder, 'grid_a.npz', rng, grid_a(rng))
    create(folder, 'grid_b.npz', rng, grid_b(rng))
    with (folder / 'SHA256SUMS').open('x', encoding='ascii') as file:
        for name in (source.name, 'grid_a.npz', 'grid_b.npz'):
            digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            file.write(f'{digest}  {name}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('empty_directory', type=Path)
    main(parser.parse_args().empty_directory)

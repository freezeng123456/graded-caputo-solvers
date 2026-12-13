"""Common positive-denominator controls. See CONTROLS.md for the proof."""
import math
import operator
from types import SimpleNamespace as NS

import numpy as np


def _multiply(coeff, roots):
    """Ascending coefficients after multiplication by prod(u + root)."""
    for c in roots:
        coeff = ([c * coeff[0]]
                 + [a + c * b for a, b in zip(coeff, coeff[1:])]
                 + [coeff[-1]])
    return coeff


def _remove(coeff, c):
    """Exact division by a known factor u + c."""
    q = []
    b = 0
    for a in coeff[:0:-1]:
        b = a - c * b
        q.append(b)
    assert c * b == coeff[0]
    q.reverse()
    return q


def _prefix(a):
    bits = max(0, a.bit_length() - 96)
    return a >> bits, bits


def _row(f, g, q, p, heads):
    """Correctly round f*q[j]/(g*p[j]). Short intervals avoid huge products."""
    F, ef = _prefix(f)
    G, eg = _prefix(abs(g))
    out = []
    for a, b, (B, eb) in zip(q, p, heads):
        if not a:
            out.append(0.0)
            continue
        A, ea = _prefix(abs(a))
        e = ef + ea - eg - eb
        if abs(e) > 800:  # Avoid overflow of an upper endpoint near DBL_MAX.
            out.append((f*a) / (g*b))
            continue
        left, right = max(0, e), max(0, -e)
        lo = ((F*A) << left) / (((G+1)*(B+1)) << right)
        hi = (((F+1)*(A+1)) << left) / ((G*B) << right)
        if lo == hi:
            out.append(-lo if (a < 0) != (g < 0) else lo)
        else:
            out.append((f*a) / (g*b))
    return out


def _radius(values):
    """Half the upper-binade gap, rounded up to at least a subnormal unit."""
    powers = np.frexp(values)[1]
    return np.ldexp(1.0, np.where(values == 0, -1074,
                                  np.maximum(-1074, powers - 54)))


def controls(s, x, theta, ell=17):
    """Return L, K and entrywise absolute radii Le, Ke. Inputs round to float64."""
    s, x, theta = [np.asarray(z, dtype=np.float64) for z in (s, x, theta)]
    ell = operator.index(ell)
    if (any(z.ndim != 1 or not np.isfinite(z).all() for z in (s, x, theta))
            or len(s) != len(x) or ell <= 0 or np.any(s < 0)
            or np.any(x <= 0) or np.any(theta <= 0) or len(set(s)) != len(s)):
        raise ValueError("Require finite vectors, distinct s >= 0, len(x) = len(s), "
                         "x, theta > 0 and positive integer ell")
    k, r = len(s), len(theta)
    ratios = [a.as_integer_ratio() for a in np.concatenate((s, x, theta)).tolist()]
    d = max((b for a, b in ratios), default=1)
    grid = [a * (d // b) for a, b in ratios]
    S, X, T, E = grid[:k], grid[k:2*k], grid[2*k:], ell*d

    common = _multiply([1], T)
    p = _multiply(common, X)
    h = _multiply(common, [-v for v in S] + [E])
    heads = [_prefix(b) for b in p]
    L = np.empty((k, k+r+1))
    K = np.empty((r, k+r+1))
    for i, v in enumerate(S):
        f = math.prod(v + a for a in X)
        g = (v + E) * math.prod(v - a for a in S if a != v)
        L[i] = _row(f, g, _remove(h, -v), p, heads)
    for i, v in enumerate(T):
        q = _remove(p, v)
        K[i] = [(E*a + b)/c for a, b, c in zip(q + [0], [0] + q, p)]
    return NS(L=L, K=K, Le=_radius(L), Ke=_radius(K))


def _check(s, x, theta, ell=17):
    """Independent direct products in t, no grid, division or prefix shortcut."""
    from fractions import Fraction

    got = controls(s, x, theta, ell)
    s, x, theta = [[Fraction(float(v)) for v in z] for z in (s, x, theta)]
    E = Fraction(ell)
    m = len(x) + len(theta)
    assert got.L.shape == got.Le.shape == (len(s), m+1)
    assert got.K.shape == got.Ke.shape == (len(theta), m+1)

    def polynomial(roots):
        c = np.array([1], dtype=object)
        for a in roots:
            c = np.convolve(c, np.array([a.numerator, a.denominator], dtype=object))
        return c, math.prod(a.denominator for a in roots)

    p, pd = polynomial(x + theta)

    def check(values, errors, roots, factor):
        q, qd = polynomial(roots)
        for a, b, v, e in zip(q, p, values.tolist(), errors.tolist()):
            n = a * factor.numerator * pd
            d = b * factor.denominator * qd
            vn, vd = v.as_integer_ratio()
            en, ed = e.as_integer_ratio()
            assert d > 0 and en >= 0 and abs(n*vd - vn*d)*ed <= en*d*vd
            assert v == n/d and math.copysign(1., v) == (-1 if n < 0 else 1)

    for i, v in enumerate(s):
        other = s[:i] + s[i+1:]
        c = math.prod(v + a for a in x) / ((v + E)*math.prod(v - a for a in other))
        check(got.L[i], got.Le[i], [E] + [-a for a in other] + theta, c)
    for i in range(len(theta)):
        check(got.K[i], got.Ke[i], [E] + x + theta[:i] + theta[i+1:], Fraction(1))


if __name__ == "__main__":
    import statistics
    import time

    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    _check([], [], [])
    _check([0.], [17.], [])
    _check([0., 3., 11.], [17., 13., 5.], [])
    _check([3., 0., np.nextafter(3., 4.)], [6., 6., 8.], [2., 3., 2., 17.])
    _check([0., 1e308], [1e-300, 1e-300], [17.], 1)
    args = np.geomspace(1, 1e9, 32), np.geomspace(17, 1e8, 32), np.geomspace(17, 1e8, 60)
    _check(*args)
    print("Direct rational products, signs and absolute error bounds passed.")
    cpu, wall = [], []
    for _ in range(9):
        t, w = time.process_time(), time.perf_counter()
        ans = controls(*args)
        cpu.append(1000 * (time.process_time() - t))
        wall.append(1000 * (time.perf_counter() - w))
    print("Median CPU %.3f ms, elapsed %.3f ms" %
          (statistics.median(cpu), statistics.median(wall)))
    print("Bytes returned", sum(a.nbytes for a in vars(ans).values()))
    print("Peak absolute L, Le, K, Ke",
          *(np.max(abs(a)) for a in (ans.L, ans.Le, ans.K, ans.Ke)))

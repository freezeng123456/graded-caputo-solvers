"""Certified Cauchy interpolation for normalized fractional actions. See WEIGHTS.md."""
from fractions import Fraction
from math import frexp, inf, isfinite, isqrt, ldexp, nextafter, prod
from operator import mul
from sys import getsizeof
from types import SimpleNamespace as NS

import numpy as np


def _rational(z):
    if isinstance(z, tuple):
        return Fraction(*z)
    if isinstance(z, np.floating):
        return Fraction(*z.as_integer_ratio())
    if isinstance(z, np.integer):
        return Fraction(int(z))
    q = Fraction(z)
    return Fraction(int(q.numerator), int(q.denominator))


def _size(obj):
    """Owned reachable storage, counted once per object."""
    seen = set()

    def visit(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        total = getsizeof(x)
        if isinstance(x, NS):
            total += visit(vars(x))
        elif isinstance(x, dict):
            total += sum(visit(y) for y in x.values())
        elif isinstance(x, tuple):
            total += sum(visit(y) for y in x)
        return total

    return visit(obj)


def _inverse(s, x, e, bits):
    """Cauchy inverse H with |returned / 2**bits - H| < 2**(-bits)."""
    a = [(prod(v + u for u in x),
          (v + e) * prod(v - u for u in s if u != v)) for v in s]
    b = [(prod(v + u for u in s),
          prod(v - u for u in x if u != v)) for v in x]

    # Scale each factor separately. The product error costs less than
    # half one output grid unit, then truncate to that half-unit grid.
    def exponents(factors):
        return [n.bit_length() - abs(d).bit_length() for n, d in factors]

    ea, eb = exponents(a), exponents(b)
    zmin = (min(s) + min(x)).bit_length() - 1
    precision = max(1, bits + max(ea) + max(eb) - zmin + 5)

    def scaled(factors, exps):
        for (n, d), h in zip(factors, exps):
            r = precision + 1 - h
            u = (n << max(0, r)) // (abs(d) << max(0, -r))
            yield (u if d > 0 else -u), r

    def entry(v, w, i, j):
        shift = i[1] + j[1] - bits - 1
        return ((i[0] * j[0]) << max(0, -shift)) // ((v+w) << max(0, shift))

    cols = list(scaled(b, eb))
    return tuple(tuple(entry(v, w, i, j) for w, j in zip(x, cols))
                 for v, i in zip(s, scaled(a, ea)))


def _logs(values, grid, P):
    """Return h, floor approximations to ln(z/2**h) and ln(2)."""
    scale = 1 << P
    coeff = [scale // (2*i+1) for i in reversed(range((P+2)//3))]

    def log(n, d):
        t = ((n-d) << P) // (n+d)
        t2 = (t*t) >> P
        y = 0
        for c in coeff:
            y = c + ((y*t2) >> P)
        return 2 * ((y*t) >> P)

    return (tuple((v.bit_length()-grid.bit_length(),
                   log(v, 1 << (v.bit_length()-1))) for v in values),
            log(2, 1))


def prepare(s, x, ell=17):
    """Build an immutable-by-convention plan. s,x,ell are cast to binary64."""
    s, x = tuple(map(float, s)), tuple(map(float, x))
    ell = float(ell)
    if (not s or len(s) != len(x) or len(set(s)) != len(s)
            or len(set(x)) != len(x) or min(s) < 0 or min(x) <= 0
            or ell <= 0 or not all(map(isfinite, s + x + (ell,)))):
        raise ValueError("Need distinct finite s>=0, distinct finite x>0 of "
                         "equal nonzero length and finite ell>0.")
    k = len(s)
    ratios = [z.as_integer_ratio() for z in s + x + (ell,)]
    grid = max(d for n, d in ratios)
    values = [n * (grid // d) for n, d in ratios]
    S, X, E = values[:k], values[k:2*k], values[-1]

    # F <= 2**m, ||Hhat||_inf <= 2**u. Store Hhat on b+1 bits after
    # the binary point and Fhat on f bits. See WEIGHTS.md for tolerances.
    m = ((E - 1) // min(X)).bit_length()
    b = 81 + m + (k-1).bit_length()
    H = _inverse(S, X, E, b)
    row_norm = max(sum(map(abs, row)) for row in H)
    u = max(0, (row_norm-1).bit_length() - b - 1)
    f = 82 + u
    d = max(110, f + m + 3)
    r = isqrt(d) + 2
    P = d + r + 3
    lo = ((grid-1) // min(E, min(X))).bit_length()
    p = lo + P
    logs, log2 = _logs([E] + X, grid, P)
    roots = [tuple((v << p) // grid for v in [E] + X)]
    for _ in range(4):
        roots.append(tuple(isqrt(v << p) for v in roots[-1]))
    internal = 2.0**-80
    # This intentionally loose bound uses only the row norm. Query-specific
    # radii below are much sharper when the inverse has large cancellations.
    error = (nextafter(internal + ldexp(1.0, u+m-52), inf)
             if u+m <= 1022 else inf)
    scale_error = (nextafter(2.0**-53, inf)
                   if 2.0**-1022 <= ell <= 2.0**1020 else inf)
    plan = NS(H=H, roots=tuple(roots), p=p, P=P, r=r, logs=logs,
              log2=log2, f=f, unit=1 << (b+1+f),
              internal=internal, error=error, scale_error=scale_error, nbytes=0)
    plan.nbytes = _size(plan)
    return plan


def _powers(plan, alpha):
    """Lower dyadics on 2**(-p), with relative error <= 2**(-d)."""
    a, b = int(alpha.numerator), int(alpha.denominator)
    p, P, r = plan.p, plan.P, plan.r
    if 16 % b == 0:
        bits = 16*a // b
        if not bits:
            return (1 << p,) * len(plan.logs)
        out = plan.roots[5 - bits.bit_length()]
        bits ^= 1 << (bits.bit_length()-1)
        while bits:
            root = plan.roots[5 - bits.bit_length()]
            out = tuple((v*w) >> p for v, w in zip(out, root))
            bits ^= 1 << (bits.bit_length()-1)
        return out

    # Write alpha * ln(z) = m*ln(2) + t exactly, with 0 <= t < 2.
    # Horner evaluation at t / 2**r followed by r integer squarings.
    scale = 1 << P
    terms = range((P+1)//(r-1), 0, -1)
    steps = range(r)
    vals = []
    for h, log in plan.logs:
        m, rem = divmod(h*a, b)
        v = (rem*plan.log2 + a*log) // (b << r)
        u = scale
        for j in terms:
            u = scale + ((u*v) >> P) // j
        for _ in steps:
            u = (u*u) >> P
        vals.append(u << (p-P+m))
    return vals


def weights(plan, alpha, q):
    """Return normalized w, absolute max error, scale and relative scale_error."""
    alpha, q = _rational(alpha), _rational(q)
    if not 0 <= alpha <= 1 or not 0 <= q <= 2**60:
        raise ValueError("Require 0 <= alpha <= 1 and 0 <= q <= 2**60.")
    v = _powers(plan, alpha)
    a, b = int(q.numerator) << plan.p, int(q.denominator)
    den = a + b*v[0]
    top = den << plan.f
    F = tuple(top // (a+b*y) for y in v[1:])
    vals = [sum(map(mul, row, F)) / plan.unit for row in plan.H]
    peak = max(map(abs, vals))
    rounding = ldexp(1.0, max(-1074, frexp(peak)[1]-54)) if peak else 2.0**-1074
    scale = (b << plan.p) / den
    rel = plan.scale_error
    if not isfinite(rel):
        n, h = scale.as_integer_ratio()
        t = (b << plan.p)*h
        diff = nextafter(abs(n*den - t) / t, inf)
        rel = nextafter(diff + 2.0**-108, inf)
    return NS(w=np.array(vals), scale=scale, scale_error=rel,
              error=nextafter(plan.internal + rounding, inf))


def _check_powers(s, x, e, orders):
    plan = prepare(s, x, e)
    D = 1 << (plan.P - plan.r - 3)
    for alpha in orders:
        a, b = alpha.numerator, alpha.denominator
        for z, v in zip([e] + list(x), _powers(plan, alpha)):
            # Compare the irrational root by clearing its exponent.
            n, d = float(z).as_integer_ratio()
            lhs = v**b * d**a
            rhs = (n**a) << (plan.p*b)
            assert lhs <= rhs and lhs*D**b >= rhs*(D-1)**b


def _check_solve(s, x, e, requests):
    """Independent exact Gaussian elimination, including rank-deficient float G."""
    plan = prepare(s, x, e)
    k = len(s)
    G = [[(Fraction(e)+t)/(Fraction(z)+t) for t in s] for z in x]
    aug = [row + [int(i == j) for j in range(k)] for i, row in enumerate(G)]
    for i in range(k):
        diag = aug[i][i]
        aug[i] = [v/diag for v in aug[i]]
        for j in range(k):
            if j != i:
                aug[j] = [v - aug[j][i]*w for v, w in zip(aug[j], aug[i])]
    H = [row[k:] for row in aug]
    unit = plan.unit >> plan.f
    for row, approx in zip(H, plan.H):
        assert all(abs(Fraction(v, unit)-u)*unit < 2 for u, v in zip(row, approx))

    for alpha, q, exact_powers in requests:
        z = weights(plan, alpha, q)
        norm = q + exact_powers[0]
        F = [norm/(q+y) for y in exact_powers[1:]]
        v = _powers(plan, alpha)
        den = (q.numerator << plan.p) + q.denominator*v[0]
        fixed = [(den << plan.f) // ((q.numerator << plan.p) + q.denominator*y)
                 for y in v[1:]]
        for row, approx, value in zip(H, plan.H, z.w):
            target = sum(map(mul, row, F))
            before = Fraction(sum(map(mul, approx, fixed)), plan.unit)
            assert abs(target-before) <= plan.internal
            assert abs(target-Fraction(float(value))) <= min(z.error, plan.error)
        assert abs(Fraction(z.scale)*norm-1) <= z.scale_error
    return np.linalg.matrix_rank(np.array(G, dtype=float))


if __name__ == '__main__':
    from statistics import median
    from time import perf_counter_ns, process_time_ns

    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    k = 6
    roots = [Fraction(2)] + [1+Fraction(i, 8192) for i in range(k)]
    xs = [float(v**3) for v in roots[1:]]
    requests = [(Fraction(i, 3), q, [v**i for v in roots])
                for i in range(4) for q in (Fraction(0), Fraction(11, 7), Fraction(2**30))]
    rank = _check_solve(list(range(k)), xs, 8, requests)
    _check_solve([0, 1, Fraction(2**52+1, 2**52)], [0.25, 1, 4], 1,
                 [(Fraction(1, 2), Fraction(3, 8),
                   [Fraction(1), Fraction(1, 2), Fraction(1), Fraction(2)])])
    _check_solve([0], [2.0**1023], 2.0**1023,
                 [(Fraction(1), Fraction(1), [Fraction(2**1023)]*2)])
    _check_powers([0, 1, 2], [2.0**-1074, 1.0, 2.0**1023], 0.5,
                  [Fraction(1, 3), Fraction(3, 4)])
    s, x = np.geomspace(1, 1e9, 32), np.geomspace(17, 1e8, 32)
    _check_powers(s, x, 17, [Fraction(i, 16) for i in range(17)]
                  + [Fraction(1, 3), Fraction(5, 7), Fraction(28, 29)])
    print("Exact comparisons passed. Clustered-site binary64 rank", rank, "of", k)

    def bench(name, fn, n):
        cpu, wall = [], []
        for _ in range(7):
            t, u = process_time_ns(), perf_counter_ns()
            for _ in range(n):
                fn()
            cpu.append((process_time_ns()-t)/n/1e3)
            wall.append((perf_counter_ns()-u)/n/1e3)
        print("%-18s CPU %.1f us, elapsed %.1f us" % (name, median(cpu), median(wall)))

    plan = prepare(s, x)
    print("Stored bytes", plan.nbytes)
    bench("setup", lambda: prepare(s, x), 1)
    bench("order 1/2", lambda: weights(plan, (1, 2), 3), 10)
    bench("order 1/3", lambda: weights(plan, (1, 3), 3), 10)

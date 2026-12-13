"""Fast binary64 assembly after FracProject validation. See ACTION.md.

prepare(data, ell=17) accepts a verified campaign54.load() object.
from_arrays(ticks,beta,t,B,ell,denom,bnlo,base=0) checks only assembly.
action(plan,alpha,q) represents the output as result.scale * result.values.
All bounds are Fractions. Spatial and reduced certificates are prerequisites.
"""
from fractions import Fraction as Q
from itertools import chain
from math import isqrt
from operator import index
from types import SimpleNamespace as NS

import numpy as np

VS = 1 << 58
EXP_BITS = 64
ROOT_BITS = 80
MIX_BITS = 96
U = Q(1, 1 << 53)


def _q(x):
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x.item()
    if isinstance(x, Q):
        return Q(int(x.numerator), int(x.denominator))
    if hasattr(x, "as_integer_ratio"):
        n, d = x.as_integer_ratio()
        return Q(int(n), int(d))
    return Q(index(x))


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _binary(n, d):
    """Round n/d in [2^-970,2^20], or zero, to binary64 using integers."""
    if not n:
        return 0.
    e = n.bit_length()-d.bit_length()
    if n << max(-e, 0) < d << max(e, 0):
        e -= 1
    shift = 52-e
    _require(0 <= shift <= 1022, "binary conversion outside certified range")
    k, rem = divmod(n << shift, d)
    if 2*rem > d or (2*rem == d and k & 1):
        k += 1
    # k <= 2^53, so both operands and this normal quotient are exact.
    return float(k)/float(1 << shift)


def _integer_roots(sites):
    roots = np.empty((EXP_BITS, len(sites)), dtype=np.float64)
    grid = 1 << ROOT_BITS
    for j, site in enumerate(sites):
        n, d = float(site).as_integer_ratio()
        x, rem = divmod(n*grid, d)
        _require(rem == 0, "site not representable on root grid")
        for i in range(EXP_BITS):
            x = isqrt(x << ROOT_BITS)
            roots[i, j] = _binary(x, grid)
    return roots


def _root_table(sites):
    """Validate proposed roots by squaring. No sqrt precision assumption."""
    rows = np.empty((EXP_BITS+1, len(sites)), dtype=np.float64)
    rows[0] = sites
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        for prev, row in zip(rows, rows[1:]):
            np.sqrt(prev, out=row)
    prev, roots = rows[:-1], rows[1:]
    if np.all((1. <= roots) & (roots <= 2.**20)):
        z = np.multiply(roots, roots)
        # Sterbenz makes the subsequent subtraction exact.
        if (np.all((.5*prev <= z) & (z <= 2.*prev))
                and np.all(np.abs(z-prev) <= 2.**-51*prev)):
            return roots.copy()
    return _integer_roots(sites)


def _powers(plan, alpha):
    if alpha == 1:
        return plan.sites
    power = np.ones(plan.k, dtype=np.float64)
    r = (alpha.numerator << EXP_BITS)//alpha.denominator
    while r:
        i = EXP_BITS-r.bit_length()
        np.multiply(power, plan.roots[i], out=power)
        r ^= 1 << (EXP_BITS-1-i)
    return power


def _weights(plan, alpha, q):
    # theta = 1/(1+q). First round theta onto a 96-bit grid. Its
    # complement on the same grid is exact even for huge rational q.
    m = 1 << MIX_BITS
    d = q.numerator+q.denominator
    k = ((q.denominator << MIX_BITS) + d//2)//d
    theta, phi = _binary(k, m), _binary(m-k, m)
    x = np.multiply(_powers(plan, alpha), theta)
    np.add(x, phi, out=x)
    np.divide(1., x, out=x)
    return x


def _tree(work):
    """Sum along the first axis, destroying the temporary workspace."""
    n = len(work)
    while n > 1:
        # First half absorbs second. An unpaired row survives this level.
        h, pairs = (n+1)//2, n//2
        np.add(work[:pairs], work[h:n], out=work[:pairs])
        n = h
    return work[0]


def _pairwise(columns, coeff):
    """Columns are contiguous rows of the transposed matrix."""
    return _tree(np.multiply(columns, coeff[:, None])).copy()


def _binary_array(data, ndim, name):
    if not isinstance(data, np.ndarray):
        # Do not silently round an integer in a mixed list of exact inputs.
        _require(all(type(x) in (float, np.float64)
                     for x in np.asarray(data, dtype=object).flat),
                 f"{name} entries must be binary64")
    a = np.asarray(data)
    _require(a.dtype == np.float64 and a.ndim == ndim and np.isfinite(a).all(),
             f"{name} must be finite binary64 with dimension {ndim}")
    return a


def _grid_exp(bt):
    """Exact common grid from the lowest set bit of each significand."""
    raw = bt.view(np.uint64)
    e = ((raw >> 52) & 2047).astype(np.int32)
    sig = raw & ((1 << 52)-1)
    _require(np.all((e != 0) | (sig == 0)), "subnormal B entry")
    sig |= 1 << 52
    # The low bit is a power of two between 1 and 2^52, exactly convertible.
    bit = (sig & -sig).astype(np.float64)
    trailing = (bit.view(np.uint64) >> 52).astype(np.int32)-1023
    return int(np.max(1075-e-trailing, where=e != 0, initial=0))


def _sqrt_units(value, depth, bits):
    """Ceiling of 2^bits * sqrt(value / (1-depth*u)), by exact integers."""
    p, q = float(value).as_integer_ratio()
    if not p:
        return 0
    return 1+isqrt(((p << (2*bits+53))-1)//(q*((1 << 53)-depth)))


def _norms(vt, bt, bexp):
    """Upper bounds for ||V||_F and the sum of column norms of B."""
    # Two uses of one rounded tick, one square and a balanced reduction.
    total = _tree(np.multiply(vt, vt).ravel())
    vf = Q(_sqrt_units(total, 3+(vt.size-1).bit_length(), 80), 1 << 80)
    # Prevent underflow when squaring even the smallest permitted B entry.
    shift = max(0, bexp-511)
    tmp = np.multiply(bt, 2.**shift)
    np.multiply(tmp, tmp, out=tmp)
    sums = _tree(tmp.T)
    depth = 1+(bt.shape[1]-1).bit_length()
    bits = bexp+64-shift
    mass = sum(_sqrt_units(x, depth, bits) for x in sums)
    return vf, Q(mass, 1 << (bexp+64))


def from_arrays(ticks, beta, t, B, ell, denom, bnlo, base=0):
    """Prepare an assembly plan from validated data.

    ticks is N by m int64, V=ticks/2^58. t is length k and B is m by k,
    both binary64. The supplied physical denominator must guarantee
    ||f(A)b|| >= denom*bnlo*f(ell) for every alpha,q. base is the prior
    relative error through exact evaluation of beta V B f(t).
    """
    ticks = np.asarray(ticks)
    _require(ticks.dtype == np.int64 and ticks.ndim == 2, "need N by m int64 ticks")
    bt = _binary_array(B, 2, "B").T.copy(order="C")
    sites = _binary_array(t, 1, "t").copy()
    beta, ell, denom, bnlo, base = map(_q, (beta, ell, denom, bnlo, base))
    n, m = ticks.shape
    k = len(sites)
    _require(n > 0 and 0 < m <= 2**24 and 0 < k <= 2**24 and bt.shape == (k, m),
             "invalid dimensions")
    _require(beta > 0 and beta <= 2**100 and _q(float(beta)) == beta,
             "need positive, exactly binary64 beta <= 2^100")
    _require(ell > 0 and 0 < denom <= 1 and bnlo > 0 and base >= 0,
             "invalid spectral scale, denominator, input norm or base bound")
    _require(np.min(sites) >= 1 and np.max(sites) <= 2**20, "need sites in [1,2^20]")
    _require(np.max(np.abs(bt)) <= 2.**100, "B exceeds certified magnitude range")
    bexp = _grid_exp(bt)
    grid_exp = bexp+beta.denominator.bit_length()-1+73+58
    _require(grid_exp <= 1022, "assembly grid is too fine for the normal-range proof")
    # Signed high word and unsigned low word both convert exactly.
    high = (ticks.T >> 32).astype(np.float64, order="C")
    low = (ticks.T & ((1 << 32)-1)).astype(np.float64, order="C")
    np.multiply(high, 2.**-26, out=high)
    np.multiply(low, 2.**-58, out=low)
    np.add(high, low, out=high)
    del low
    vf, mass = _norms(high, bt, bexp)
    roots = _root_table(sites)
    for a in (bt, sites, high, roots):
        a.setflags(write=False)
    # A conservative path length. See ACTION.md for the scalar reciprocal.
    steps = 395+6+(m-1).bit_length()+(k-1).bit_length()
    rounding = steps*U/(1-steps*U)
    transfer = beta*vf/(denom*bnlo)
    amplification = max(Q(1), ell/_q(sites.min()))
    extra = transfer*mass*amplification*rounding
    return NS(vt=high, bt=bt, sites=sites, roots=roots, beta=float(beta), n=n, m=m, k=k,
              vf=vf, mass=mass, transfer=transfer, steps=steps, rounding=rounding,
              amplification=amplification, extra=extra, base=base, total=base+extra,
              grid_exp=grid_exp, denom=denom, bnlo=bnlo, ell=ell)


def prepare(data, ell=17):
    """Copy the exact C54 snapshot and replace its scalar+assembly allowance."""
    if isinstance(data.v, np.ndarray):
        values = data.v  # from_arrays checks its dtype and shape
    else:
        m = len(data.v)
        _require(m > 0 and all(len(col) == len(data.v[0]) for col in data.v),
                 "invalid C54 V snapshot")
        n = len(data.v[0])
        values = np.fromiter(map(index, chain.from_iterable(data.v)), dtype=np.int64,
                             count=m*n).reshape(m, n)
    scale = index(data.S)
    _require(scale > 0 and (scale & (scale-1)) == 0, "B scale is not dyadic")
    if scale <= 1 << 891:
        # Comparing Python floats to Python ints checks exact equality.
        packed = [list(map(index, col)) for col in data.B]
        bt = np.asarray(packed, dtype=np.float64)
        _require(bt.tolist() == packed, "B entry does not round-trip exactly")
        B = np.multiply(bt, 1./float(scale)).T
    else:
        # Permit nonminimal denominators even larger than binary64's range.
        def unpack(x):
            val = index(x)
            z = val/scale
            p, d = z.as_integer_ratio()
            _require(p*scale == d*val, "B entry does not round-trip exactly")
            return z
        B = np.array([[unpack(x) for x in col] for col in data.B], dtype=np.float64).T
    return from_arrays(values.T, data.beta, data.t, B, ell, data.denom, data.bnlo,
                       base=data.outer+data.reduced)


def action(plan, alpha, q, *, normalized=False):
    """The exact scale times the binary64 vector represents the returned action.

    With normalized=True the scale is always 1/(1+q). Otherwise apply that
    scale in binary64 when its binary grid is safe, and retain it exactly
    as a rational multiplier for extremely large shifts.
    """
    alpha, q = _q(alpha), _q(q)
    _require(0 <= alpha <= 1 and q >= 0, "need 0 <= alpha <= 1 and q >= 0")
    with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
        w = _weights(plan, alpha, q)
        z = _pairwise(plan.bt, w)
        y = _pairwise(plan.vt, z)
        np.multiply(y, plan.beta, out=y)
        scale = Q(q.denominator, q.numerator+q.denominator)
        e = scale.denominator.bit_length()-scale.numerator.bit_length()+1
        if not normalized and q and plan.grid_exp+52+e <= 1022:
            np.multiply(y, _binary(scale.numerator, scale.denominator), out=y)
            scale = Q(1)
    return NS(values=y, scale=scale, bound=plan.total, extra=plan.extra)


def checks():
    """Exercise exact scalar powers, integer storage and both output modes."""
    from unittest.mock import patch

    def reject(fn, *args):
        try:
            fn(*args)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return
        raise AssertionError("bad argument accepted")

    ticks = np.array([[VS+1, -VS//2+1, -1], [-VS, VS-3, 13],
                      [-(1 << 63), 1, (1 << 63)-1]], np.int64)
    # Check the exact constants for the accepted root table and reciprocal.
    g = lambda j: j*U/(1-j*U)
    _require((1+4*U)/(1-U) <= 1+g(5) and (1-4*U)/(1+U) >= 1-g(5),
             "root budget exceeded")
    _require((U+g(389))/(1-g(389)) <= g(395), "reciprocal budget exceeded")
    limits = np.array([1., 1.+2.**-52, 1.5, 2.**20-2.**-33, 2.**20])
    table = _root_table(limits)
    for prev, row in zip(np.vstack((limits, table[:-1])), table):
        for p, r in zip(prev, row):
            ratio = _q(r)**2/_q(p)
            _require(1-g(5) <= ratio <= 1+g(5), "root ratio outside budget")
    # All 64 bits set. The exact limiting reference here uses alpha=1.
    near = Q((1 << EXP_BITS)-1, 1 << EXP_BITS)
    w = _weights(NS(k=len(limits), roots=table), near, Q(0))
    _require(all(abs(_q(r)*_q(t)-1) <= g(395) for r, t in zip(w, limits)),
             "full power table failed")
    with patch.object(np, "sqrt", lambda x, out: out.fill(1.)):
        recovered = _root_table(limits)
    _require(np.array_equal(recovered, _integer_roots(limits)), "bad root fallback")

    # Common-grid detection and positive norm bounds at both magnitude caps.
    exact_v2 = Q(sum(int(x)**2 for x in ticks.flat), VS**2)
    for col in ([0., -0., 0.], [3., -1., 2.**-511], [2.**100, -2.**-512, 0.],
                [2.**-891, -2.**-891, 2.**-891], [2.**100, 2.**-891, 1.]):
        candidate = from_arrays(ticks, 1, np.ones(1), np.array(col)[:, None], 1, 1, 1)
        exact_b2 = sum(_q(x)**2 for x in col)
        bexp = max(_q(x).denominator.bit_length()-1 for x in col)
        _require(candidate.grid_exp == 131+bexp and candidate.vf**2 >= exact_v2 and
                 candidate.mass**2 >= exact_b2 and candidate.mass**2 <= (1+g(20))*exact_b2,
                 "wrong grid or norm")
    for tiny in (2.**-892, 2.**-1074):
        reject(from_arrays, ticks, 1, np.ones(1), np.array([[tiny], [0.], [1.]]), 1, 1, 1)
    B = np.array([[1., .125, -1., 1., -1.],
                  [.5, .25, -.5, 1.+2.**-50, -1.],
                  [2.**-40, 0., .25, -20., 20.]])
    n, m = ticks.shape
    beta = Q(63, 2)
    count = 0
    for den in (3, 4, 8):
        roots = (5, 3, 2, 1, 1)
        sites = np.array([v**den for v in roots], dtype=np.float64)
        if den == 8:
            _require(sites[0] < 2**20, "test escaped site range")
        plan = from_arrays(ticks, beta, sites, B, 1, 1, 1)
        pack = 1 << 50
        data = NS(v=ticks.T.tolist(), beta=beta, S=pack, t=tuple(sites),
                  B=[[int(x*pack) for x in row] for row in B.T],
                  denom=Q(1), bnlo=Q(1), outer=Q(1, 100), reduced=Q(1, 1000))
        copy = prepare(data, 1)
        _require(copy.extra == plan.extra and copy.total == plan.extra+Q(11, 1000),
                 "bad bound transfer")
        for num in range(den+1):
            for q in (Q(0), Q(2, 7), Q(1, 10**400), Q(10**100), Q(10**400)):
                w = [1/(q+x**num) for x in roots]
                a = Q(num, den)
                floats = _weights(plan, a, q)
                for exact, rounded in zip(w, floats):
                    err = abs(_q(rounded)/(exact*(1+q))-1)
                    _require(err <= 395*U/(1-395*U), "scalar budget exceeded")
                z = [sum(_q(b)*c for b, c in zip(row, w)) for row in B]
                target = [beta*sum(int(x)*v for x, v in zip(row, z))/VS for row in ticks]
                for normalized in (True, False):
                    result = action(plan, a, q, normalized=normalized)
                    expected = Q(1)/(1+q) if normalized or q >= 10**400 else Q(1)
                    _require(result.scale == expected and result.values.shape == (n,),
                             "wrong output scale or shape")
                    diff = sum((result.scale*_q(x)-y)**2 for x, y in zip(result.values, target))
                    _require(diff <= (plan.extra/(1+q))**2, "assembly budget exceeded")
                    count += 1
    large = NS(**vars(data))
    large.S <<= 1200
    large.B = [[x << 1200 for x in row] for row in data.B]
    _require(prepare(large, 1).extra == plan.extra, "nonminimal B grid lost")
    data.v[0][0] = 0.5
    reject(prepare, data, 1)
    data.v[0][0] = 0
    data.B[0][0] = 2**54+1
    reject(prepare, data, 1)
    data.B[0][0] = 0
    B[0, 0] = 2.
    ticks[0, 0] = 0
    u = action(copy, Q(1, 3), 7).values
    _require(np.array_equal(u, action(plan, Q(1, 3), 7).values), "snapshot changed")
    for a, q in ((-1, 0), (2, 0), (0, -1)):
        reject(action, plan, a, q)
    reject(from_arrays, ticks.astype(float), 1., sites, B, 1, 1, 1)
    reject(from_arrays, ticks, 1., sites, B, 1, 0, 1)
    reject(from_arrays, ticks, 1., sites, [[2**54+1, 1.]], 1, 1, 1)
    bad = B.copy()
    bad[0, 0] = float.fromhex("0x1p-1000")
    reject(from_arrays, ticks, 1., sites, bad, 1, 1, 1)
    for z in (0., .5, 2.**21, np.nan):
        bad = sites.copy()
        bad[0] = z
        reject(from_arrays, ticks, 1., bad, B, 1, 1, 1)
    print("PASS.", count, "exact-action cases, roots, norms, storage, rescaling and invalid inputs.")


def benchmark(path, queries=31):
    """Assembly-only timings for the archived 63 rough energy arrays."""
    from statistics import median
    from time import perf_counter_ns
    with np.load(path, allow_pickle=False) as file:
        sites, B = file["energy_t"], file["energy_B"]
        ticks = file["plain_ticks"][:, :len(sites)]
        beta = file["plain_beta"].item()
    _require(ticks.shape == (3969, 200) and beta == 63, "expected 63 rough energy archive")
    setups = []
    for _ in range(5):
        start = perf_counter_ns()
        plan = from_arrays(ticks, beta, sites, B, 17, Q(8, 1000), 63)
        setups.append(perf_counter_ns()-start)
    _require(plan.extra <= Q(2, 10**8), "assembly target missed")
    action(plan, Q(2, 3), 1)
    durations = []
    for i in range(queries):
        alpha, q = Q(2*i+1, 2*queries+1), Q(i+1, 63)
        start = perf_counter_ns()
        result = action(plan, alpha, q)
        durations.append(perf_counter_ns()-start)
        _require(result.scale == 1 and result.bound == plan.extra, "bad benchmark result")
    print("assembly only, D=0.008",
          f"extra={float(plan.extra):.12g}", f"setup_ms={median(setups)/1e6:.3f}",
          f"setup_runs={len(setups)}", f"first_setup_ms={setups[0]/1e6:.3f}",
          f"queries={queries}", f"median_ms={median(durations)/1e6:.3f}",
          f"mean_ms={sum(durations)/queries/1e6:.3f}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    default = Path(__file__).resolve().parent.parent/"FracProject"/"results"/"63_rough.npz"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--archive", type=Path, default=default)
    options = parser.parse_args()
    checks()
    if options.bench:
        benchmark(options.archive)

"""Half-order Caputo L1 on t_j=(j/N)^gamma. See HALF.md for the prefix proof."""
import ctypes
import functools
import operator
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

U = 2.**-53


@functools.lru_cache(maxsize=1)
def prepare():
    """Compile once per process before timing."""
    src = Path(__file__).resolve().with_suffix('.c')
    with tempfile.TemporaryDirectory(prefix='wide78-') as tmp:
        target = str(Path(tmp) / 'wide78.so')
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc', '-std=c11', '-O3', '-fno-fast-math',
                        '-ffp-contract=off', '-fPIC', link, str(src),
                        '-o', target, '-lm'], check=True)
        lib = ctypes.CDLL(target)
    I, D = ctypes.c_int, ctypes.c_double
    arg = np.ctypeslib.ndpointer
    vec = arg(np.float64, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))
    out = arg(np.float64, ndim=2, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
    lib.make78.argtypes = [I, vec, vec, vec, vec, vec]
    lib.eval78.argtypes = [I, I, vec, vec, vec, vec, out, out]
    lib.norm78.argtypes = [I, vec, vec, vec, D]
    lib.norm78.restype = D
    lib.make78.restype = lib.eval78.restype = I
    return lib


def _checked(r):
    if r == -1:
        raise ArithmeticError('require nearest-even with gradual underflow')
    if r == -2:
        raise ValueError('require 1..2048 steps and 1..80 sites')
    if r == -3:
        raise ValueError('require p in [1,2^28]')
    if r == -4:
        raise ValueError('require c zero or 2^-780 <= |c| <= 1')
    if r < 0:
        raise ArithmeticError('unknown scalar kernel failure')
    return r


def _vector(x):
    v = np.asarray(x)
    if v.dtype != np.float64 or v.ndim != 1:
        raise ValueError('expected a 1D binary64 vector')
    return np.require(v, requirements=['C', 'A'])


class grid:
    """Precompute the half-order L1 matrix. nbytes counts retained numeric arrays."""

    __slots__ = ('N', 'gamma', '_q', '_d', '_T', 'nbytes')

    def __init__(self, N, gamma):
        N, gamma = operator.index(N), operator.index(gamma)
        if not (1 <= N <= 2048 and 1 <= gamma <= 14):
            raise ValueError('require 1..2048 steps and integer grading in 1..14')
        self.N, self.gamma = N, gamma
        powers = [j**gamma for j in range(N+1)]
        hi = np.array([float(j) for j in powers])
        lo = np.array([float(j-int(h)) for j, h in zip(powers, hi)])
        self._q = np.empty(N*(N-1)//2)
        self._d = np.empty(N)
        self._T = np.empty(N)
        _checked(prepare().make78(N, hi, lo, self._q, self._d, self._T))
        self.nbytes = self._q.nbytes + self._d.nbytes + self._T.nbytes
        for a in (self._q, self._d, self._T):
            a.flags.writeable = False

    def norm_bound(self, pmin=1.):
        """Weighted prefix norm bound for (I-B)^-1, simultaneously at p>=pmin."""
        if not isinstance(pmin, (float, int, np.float64, np.integer)) or not 1 <= pmin <= 2**28:
            raise ValueError('require a binary64 pmin in [1,2^28]')
        return _checked(prepare().norm78(self.N, self._q, self._d, self._T, float(pmin)))

    def bound(self, pmin=1.):
        """Relative physical weighted prefix error at supplied p>=pmin.

        Includes nearest source rounding. Excludes error in p and all other maps.
        Infinity means the certificate is unavailable.
        """
        M = self.norm_bound(pmin)
        return 64*U*M if M <= 2.**38 else float('inf')

    def evaluate(self, p, c):
        """Solve all supplied shifts, returning a C-contiguous float64 (k,N) array."""
        p, c = _vector(p), _vector(c)
        if not (1 <= len(p) <= 80 and len(c) == self.N):
            raise ValueError('require 1..80 shifts and N source values')
        y = np.empty((len(p), self.N))
        tmp = np.empty((self.N, 16))
        _checked(prepare().eval78(self.N, len(p), self._q, self._d, p, c, y, tmp))
        return y

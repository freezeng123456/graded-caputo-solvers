"""Uniform absolute error bounds for fractional filter weights, see ONLINE.md."""
import ctypes as ct
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def compile_helper():
    """Call before timing, just like refine59.prepare()."""
    source = Path(__file__).resolve().with_suffix('.c')
    with tempfile.TemporaryDirectory(prefix='online67-') as directory:
        path = Path(directory) / 'online67.so'
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc', '-std=c11', '-O3', '-fno-fast-math', '-ffp-contract=off',
                        '-fPIC', link, str(source), '-o', str(path), '-lm'], check=True)
        lib = ct.CDLL(str(path))
    integer, ptr = ct.c_int, ct.c_void_p
    lib.roots.argtypes = (integer, integer, ptr, ptr, ptr)
    lib.action.argtypes = (integer, integer, ptr, ct.c_uint64, integer, ct.c_double, ptr)
    lib.roots.restype = lib.action.restype = integer
    return lib


@dataclass(frozen=True, eq=False)
class Plan:
    m: int
    d: int
    err: float
    base_err: float
    nbytes: int
    _table: np.ndarray


def prepare(lam, theta):
    """Treat the supplied sites as their exact stored binary64 values."""
    x, t = (np.require(v, dtype=np.float64, requirements=['C', 'A', 'E']) for v in (lam, theta))
    if x.ndim != 1 or t.ndim != 1 or not (1 <= x.size <= 120 and t.size <= 5):
        raise ValueError('require 1..120 sites and 0..5 correction nodes')
    if not all(np.all((v >= 2.**-10) & (v <= 2.**28)) for v in (x, t)):
        raise ValueError('sites and correction nodes must be in [2^-10,2^28]')
    m, d = len(x), len(t)
    table = np.zeros((65, d+1, m+d))
    if compile_helper().roots(m, d, x.ctypes.data, t.ctypes.data, table.ctypes.data):
        raise ArithmeticError('require round-to-nearest binary64 and gradual underflow')
    if not np.isfinite(table).all():
        raise ArithmeticError('root construction failed')
    table.flags.writeable = False
    # Integral ceilings in units of u = 2^-53, including truncation and solve.
    radii = (210, 1800, 8000, 22000, 56000, 120000)
    return Plan(m, d, radii[d]*2.**-53, radii[0]*2.**-53, table.nbytes, table)


def _ratio(x):
    if isinstance(x, Fraction):
        return int(x.numerator), int(x.denominator)
    if isinstance(x, (int, np.integer)):
        return int(x), 1
    if isinstance(x, (float, np.floating)):
        return x.as_integer_ratio()
    raise TypeError('require Fraction, integer or binary floating-point input')


def weights(plan, alpha, p):
    """Return (m,d+1) weights without normalization or a separate output scale."""
    a, b = _ratio(alpha)
    s, t = _ratio(p)
    if not (0 <= a <= b and 0 <= s <= (t << 60)):
        raise ValueError('require 0 <= alpha <= 1 and 0 <= p <= 2^60')
    mask = (a << 64) // b if a < b else 0
    m, d = plan.m, plan.d
    table = plan._table
    if not (1 <= m <= 120 and 0 <= d <= 5 and table.shape == (65, d+1, m+d)
            and table.dtype == np.float64 and table.flags.c_contiguous
            and table.flags.aligned and not table.flags.writeable):
        raise ValueError('invalid plan')
    y = np.empty((m, d+1))
    if compile_helper().action(m, d, table.ctypes.data, mask, int(a == b), s/t, y.ctypes.data):
        raise ArithmeticError('unsupported rounding or range')
    return y

"""Checked scalar recurrences for C76. See SCALAR.md for the proof.

Assume |c-(hi+lo)|<=4u²|c| in each real component, with zero exact and
the first nonzero |c|>=2^-320. The C validation cannot check the original c.
All stated errors are relative in weighted prefix l2, at the supplied p.
"""
import ctypes
import functools
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

U = 2.**-53
DD_BOUND = 2*U


@functools.lru_cache(maxsize=1)
def prepare():
    """Compile once per process, load and unlink the temporary library."""
    src = Path(__file__).resolve().with_suffix('.c')
    with tempfile.TemporaryDirectory(prefix='step76-') as tmp:
        target = str(Path(tmp) / 'step76.so')
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc', '-std=c11', '-O3', '-fno-fast-math',
                        '-ffp-contract=off', '-fPIC', link, str(src),
                        '-o', target, '-lm'], check=True)
        lib = ctypes.CDLL(target)
    I, D = ctypes.c_int, ctypes.c_double
    arg = np.ctypeslib.ndpointer
    val = arg(np.float64, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))
    out = arg(np.float64, ndim=2, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
    lib.step76.argtypes = [I, I, I, val, val, val, val, out]
    lib.ldlt76.argtypes = [I, val, D, D]
    lib.exponent76.argtypes = [I, val, D]
    lib.step76.restype = lib.ldlt76.restype = lib.exponent76.restype = I
    return lib


def _vec(x):
    a = np.asarray(x)
    if a.dtype != np.float64 or a.ndim != 1 or not 0 < len(a) < 2**31-4:
        raise ValueError('expected nonempty 1D binary64 vector')
    return np.require(a, requirements=['C', 'A'])


def _checked(result):
    if result == -1:
        raise ArithmeticError('require nearest rounding and gradual underflow')
    if result == -2:
        raise ValueError('require 1..8192 power-of-two steps in [2^-40,2^10]')
    if result == -3:
        raise ValueError('require p in [1,2^28], M in [1,2^38]')
    if result == -4:
        raise ValueError('require |lo|<=2u|hi| and |hi| zero or in [2^-321,1]')
    if result < 0:
        raise ArithmeticError('unknown scalar kernel error')
    return result


def _eval(p, tau, hi, lo, dd):
    p, tau, hi, lo = map(_vec, (p, tau, hi, lo))
    n, k = len(tau), len(p)
    if len(hi) != n or len(lo) != n or n > 8192:
        raise ValueError('time vector lengths differ or exceed 8192')
    out = np.empty((k, n), dtype=np.float64)
    _checked(prepare().step76(k, n, dd, p, tau, hi, lo, out))
    return out


def evaluate(p, tau, hi, lo):
    """k by N result with relative prefix error <= DD_BOUND."""
    return _eval(p, tau, hi, lo, 1)


def evaluate_fast(p, tau, hi, lo):
    """k by N direct FMA result. Charge fast_bound(tau, min(p)) or 8uM."""
    return _eval(p, tau, hi, lo, 0)


def ldlt(tau, M, pmin=1.):
    """True certifies ||K||_tau < M at all supplied shifts >= pmin."""
    tau = _vec(tau)
    return bool(_checked(prepare().ldlt76(len(tau), tau, pmin, M)))


def fast_bound(tau, pmin=1.):
    """Upper relative error 8uM for evaluate_fast, for every p >= pmin."""
    tau = _vec(tau)
    exponent = _checked(prepare().exponent76(len(tau), tau, pmin))
    return (8*U)*2.**exponent

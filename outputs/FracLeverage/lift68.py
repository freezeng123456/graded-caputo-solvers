"""Packed binary32 storage, exact widening and two simultaneous binary64 lifts.

Relative to unpack(plan), each dot has m fused roundings. Under gradual
underflow a componentwise bound is gamma_m (abs(P) @ abs(C)) + m*2**-1074,
gamma_m = m*u/(1-m*u), u = 2**-53. Quantization of P is separate.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

_ROWS = 16


@lru_cache(maxsize=1)
def compile_helper():
    """Compile outside timed calls."""
    source = Path(__file__).resolve().with_suffix('.c')
    with tempfile.TemporaryDirectory(prefix='lift68-') as directory:
        path = Path(directory) / 'lift68.so'
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc', '-std=c11', '-O3', '-fno-fast-math', '-ffp-contract=off',
                        '-fPIC', f'-DROWS={_ROWS}', link, str(source), '-o', str(path),
                        '-lm'], check=True)
        lib = ct.CDLL(str(path))
    lib.lift68_model.argtypes = ()
    lib.lift68_model.restype = ct.c_int
    lib.lift68.argtypes = (ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_void_p)
    lib.lift68.restype = ct.c_int
    return lib


@dataclass(frozen=True, eq=False)
class Packed:
    n: int
    m: int
    _data: np.ndarray

    @property
    def nbytes(self):
        return self._data.nbytes


def pack(matrix):
    """Store only the rounded matrix, including any final zero padding."""
    a = np.asarray(matrix)
    if a.ndim != 2 or a.dtype.kind != 'f' or a.dtype.itemsize != 8:
        raise TypeError('require a binary64 matrix')
    n, m = a.shape
    if not (n > 0 and 1 <= m <= 2**32):
        raise ValueError('invalid lift dimensions')
    if not compile_helper().lift68_model():
        raise ArithmeticError('require round-to-nearest and gradual underflow')
    data = np.zeros(((n+_ROWS-1)//_ROWS, m, _ROWS), dtype=np.float32)
    rows = data.transpose(0, 2, 1)
    q, r = divmod(n, _ROWS)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        rows[:q] = a[:q*_ROWS].reshape(q, _ROWS, m)
        if r:
            rows[q, :r] = a[q*_ROWS:]
    if not np.isfinite(data).all():
        raise ArithmeticError('nonfinite or out-of-range matrix')
    data.flags.writeable = False
    return Packed(n, m, data)


def unpack(build):
    """Return the actual stored matrix widened exactly to binary64."""
    if not compile_helper().lift68_model():
        raise ArithmeticError('require round-to-nearest and gradual underflow')
    a = np.array(build._data.transpose(0, 2, 1), dtype=np.float64, order='C')
    return a.reshape(-1, build.m)[:build.n]


def apply(build, coeff):
    """Include conversion to contiguous binary64 coefficients in query cost."""
    n, m, data = build.n, build.m, build._data
    c = np.asarray(coeff, dtype=np.float64, order='C')
    if c.shape != (m, 2):
        raise ValueError('expected m by 2 coefficients')
    if not c.flags.aligned:
        c = c.copy()
    blocks = (n+_ROWS-1)//_ROWS
    if not (n > 0 and 1 <= m <= 2**32 and data.shape == (blocks, m, _ROWS)
            and data.dtype == np.float32 and data.flags.c_contiguous
            and data.flags.aligned and not data.flags.writeable):
        raise ValueError('invalid packed lift')
    out = np.empty((blocks*_ROWS, 2), dtype=np.float64)
    if compile_helper().lift68(blocks, m, data.ctypes.data, c.ctypes.data, out.ctypes.data):
        raise ArithmeticError('unsupported rounding or coefficient range')
    return out[:n]

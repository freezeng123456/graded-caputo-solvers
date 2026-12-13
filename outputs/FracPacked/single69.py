"""Single-column counterpart of FracLeverage/lift68 using its frozen packer.

For P = unpack(build), m binary64 FMAs per row give the componentwise bound
gamma_m * (abs(P) @ abs(c)) + m * 2**-1074 with gamma_m = m*u/(1-m*u),
u = 2**-53. Charge storage quantization and coefficient errors separately.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

_C68 = str(Path(__file__).resolve().parents[1] / 'FracLeverage')
if _C68 not in sys.path:
    sys.path.insert(0, _C68)
from lift68 import Packed, pack, unpack, _ROWS


@lru_cache(maxsize=1)
def compile_helper():
    """Compile the single-column kernel outside timed calls."""
    source = Path(__file__).resolve().with_suffix('.c')
    with tempfile.TemporaryDirectory(prefix='single69-') as directory:
        path = Path(directory) / 'single69.so'
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc', '-std=c11', '-O3', '-fno-fast-math', '-ffp-contract=off',
                        '-fPIC', f'-DROWS={_ROWS}', link, str(source), '-o', str(path),
                        '-lm'], check=True)
        lib = ct.CDLL(str(path))
    lib.single69.argtypes = (ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_void_p)
    lib.single69.restype = ct.c_int
    return lib


def apply(build: Packed, coeff):
    """Return an n-vector given an unmodified pack() result and m coefficients."""
    n, m, data = build.n, build.m, build._data
    c = np.asarray(coeff, dtype=np.float64, order='C')
    if c.shape != (m,):
        raise ValueError('expected a length-m coefficient vector')
    if not c.flags.aligned:
        c = c.copy()
    blocks = (n+_ROWS-1)//_ROWS
    if not (n > 0 and 1 <= m <= 2**32 and data.shape == (blocks, m, _ROWS)
            and data.dtype == np.float32 and data.flags.c_contiguous
            and data.flags.aligned and not data.flags.writeable):
        raise ValueError('invalid packed lift')
    out = np.empty(blocks*_ROWS, dtype=np.float64)
    if compile_helper().single69(blocks, m, data.ctypes.data, c.ctypes.data, out.ctypes.data):
        raise ArithmeticError('unsupported rounding or coefficient range')
    return out[:n]

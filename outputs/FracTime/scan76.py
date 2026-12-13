"""Weighted inclusive scan for real affine temporal maps."""
import ctypes as ct
import functools
from pathlib import Path
import subprocess,tempfile
import numpy as np

@functools.lru_cache(None)
def prepare():
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'scan.so'
        subprocess.run(['cc','-O3','-std=c11','-fno-fast-math','-ffp-contract=off','-shared','-fPIC',
                        str(Path(__file__).with_suffix('.c')),'-lm','-o',str(target)],check=True)
        dll=ct.CDLL(str(target))
    fn=dll.scan76
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
    fn.restype=ct.c_int
    return fn


def evaluate(p,t,hi,lo,wide=False):
    p,t,hi,lo=[np.require(a,requirements=['C','A']) for a in (p,t,hi,lo)]
    if not all(a.ndim==1 and a.dtype==np.float64 for a in (p,t,hi,lo)):
        raise ValueError('binary64 vectors')
    n,k=len(t),len(p)
    if not (n==len(hi)==len(lo) and 1<=n<=8192 and 1<=k<=80):
        raise ValueError('invalid scan size')
    Y=np.empty((k,n))
    w=np.empty((n,4))
    info=prepare()(k,n,int(bool(wide)),*(a.ctypes.data for a in (p,t,hi,lo,Y,w)))
    if info:raise ArithmeticError('scan domain',info)
    return Y


def doubled(p,t,hi,lo):
    return evaluate(p,t,hi,lo,True)


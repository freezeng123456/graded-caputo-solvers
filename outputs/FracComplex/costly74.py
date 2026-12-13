import ctypes as ct
from pathlib import Path
import subprocess,tempfile
from functools import lru_cache
import numpy as np
from fractions import Fraction as F


@lru_cache(None)
def prepare():
    with tempfile.TemporaryDirectory() as root:
        so=Path(root)/'verify.so'
        subprocess.run(['cc','-O3','-fno-fast-math','-ffp-contract=off','-fPIC','-shared',
                        str(Path(__file__).with_name('check74.c')),'-o',str(so),'-lm'],check=True)
        fn=ct.CDLL(str(so)).compensated74
        fn.restype=None
        fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
        return fn

def residual(W,Y,R,l,x):
    n,k=W.shape
    if n>2**19 or k>80 or Y.shape!=W.shape or R.shape!=(k,k):raise ValueError('shape')
    if not max(np.max(abs(W)),np.max(abs(Y)))<2**76:raise ArithmeticError('scale')
    w,y,r=map(np.asfortranarray,[W,Y,R])
    q=np.empty_like(r,order='F')
    nodes=list(map(F,x))
    l=F(l)
    for j,s in enumerate(nodes):
        for i,t in enumerate(nodes):
            q[i,j]=float((l+s)/(s+t)-F(R[i,j]))
    X=np.empty_like(y,order='F')
    if not all(a.dtype==np.float64 and a.flags.aligned for a in (w,y,r,q,X)):raise ValueError('layout')
    if not np.all(abs(q)<=8.*2.**-53*r):raise ArithmeticError('coeff')
    prepare()(n,k,*(a.ctypes.data for a in (w,y,r,q,X)))
    return X


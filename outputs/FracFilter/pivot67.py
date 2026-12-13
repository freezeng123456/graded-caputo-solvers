"""Recovery for near cancellation. Change integers exactly, then recheck."""
import numpy as np
from fractions import Fraction
from math import gcd
from functools import reduce


def change(raw):
    if raw.dtype!=np.int64 or raw.ndim!=2 or raw.shape[1]!=2:
        raise ValueError('two integer loads required')
    rows=raw.tolist()
    a,b=max(rows,key=lambda v:max(abs(v[0]),abs(v[1])))
    c,d=max(rows,key=lambda v:abs(a*v[1]-b*v[0]))
    det=a*d-b*c
    if not det:raise ArithmeticError('dependent loads')
    X=[d*i-c*j for i,j in rows]
    Y=[a*j-b*i for i,j in rows]
    gx=reduce(gcd,X)
    gy=reduce(gcd,Y)
    X=[v//gx for v in X]
    Y=[v//gy for v in Y]
    if max(max(map(abs,X)),max(map(abs,Y)))>=2**53:
        raise ArithmeticError('pivot coordinates outside integer interface')
    back=np.array([[Fraction(v*j,det) for j in w] for v,w in [(gx,[a,b]),(gy,[c,d])]],dtype=object)
    return np.column_stack([X,Y]).astype(np.int64),back


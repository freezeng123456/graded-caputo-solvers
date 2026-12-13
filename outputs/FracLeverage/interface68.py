"""Public checked API, preserving the exact frozen experiments separately."""
from fractions import Fraction
from dataclasses import dataclass
import numpy as np
import adapt68
import online67


def rational(v):
    """Use Python integers even when a Fraction retained NumPy scalar fields."""
    a,b=online67._ratio(v)
    return Fraction(int(a),int(b))


@dataclass(frozen=True)
class Model:
    _fit: object
    bound: float
    mode: str
    back: tuple

    def query(self,alpha,p):
        a,q=rational(alpha),rational(p)
        if a<0 or a>1 or q<0:raise ValueError("expected order 0..1 and nonnegative shift")
        y,s=adapt68.dispatch(self._fit,a,q)
        return y,s


def wrap(z):
    """record.total includes storage and assembly even when compression passed."""
    if not 0<=z.record.total<=1.e-6:raise ArithmeticError("uncertified")
    return Model(z,z.record.total,z.mode,tuple(tuple(rational(x) for x in row) for row in z.back))


def fit(A,raw,upper,depth=5,packed=True):
    """C59 integer data. Caller supplies the valid bounds 17 I <= A <= upper I.

    Interpret output as the tuple (Y, scale), with columns of Y in independent
    source coordinates. A requested direction c has represented answer
    scale*Y*(model.back*c) in exact arithmetic.
    """
    if type(A.data) is not np.ndarray or type(raw) is not np.ndarray:
        raise TypeError("require ordinary arrays")
    if depth not in (0,4,5,None) or type(upper) not in (int,np.int32,np.int64):
        raise ValueError("require depth 0,4,5 or None, and an integer upper bound")
    adapt68.initialize()
    return wrap(adapt68.solve(A,raw.copy(),17,int(upper),depth,packed=packed))


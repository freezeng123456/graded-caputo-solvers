"""Public interface. Guard the scalar budget independently of all site proposals."""
from direction74 import query,action,separate,individual,apply,require,TOL
import complex74


def fit(A,raw,l,h,method='adi',rotate=True):
    p=complex74.fit(A,raw,l,h,method=method,rotate=rotate)
    return admit(p)

def admit(p):
    require(0.<p.stats['scalar']<=p.total<=TOL,'invalid scalar envelope')
    return p


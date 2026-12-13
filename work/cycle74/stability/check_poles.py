"""Independent checks of certified sign and bound results by Arb phase intervals."""
import numpy as np
from flint import arb, acb, ctx
from clark import poles


def audit(x,l):
    ans=poles(x,l)
    L=arb(float(min(l,min(x))))
    X=[arb(float(z)) for z in x]
    assert len(ans.y)*2==len(X)
    def phase(y):
        return sum((y/z).atan() for z in X)
    def slope(y):
        return sum(z/(z*z+y*y) for z in X)
    roots=[]
    for j,(y,d,amp) in enumerate(zip(ans.y,ans.dy,ans.amp)):
        y,d,A=map(lambda x:arb(float(x)),(y,d,amp))
        target=(2*j+1)*arb.pi()/2
        if d==0:
            assert len(X)==2 and y*y==X[0]*X[1]
            exact=y
        else:
            assert phase(y-d)<target<phase(y+d)
            # A single interval Newton step via the mean-value theorem.
            exact=y-(phase(y)-target)/slope(arb(y,d))
            assert abs(exact-y)<d
        assert 1+2/(slope(exact)*(L*L+exact*exact).sqrt())<=A
        roots.append(exact)
    # At representative real, imaginary, and complex parameters use the
    # certified interval roots directly. These are regression checks only.
    def B(t):
        v=acb(1)
        for z in X:
            v*=(z-t)/(z+t)
        return v
    worst=0.
    for t in [acb(0),acb(23),acb(0,7),acb(0,-31),acb(11,1000)]:
        D=1+B(t)
        for z in [arb(l),arb(500),arb(2**28)]:
            if z<l: continue
            hr=acb(0)
            for j,y in enumerate(roots):
                for s in [acb(0,y),acb(0,-y)]:
                    c=D/(2*slope(y)*(t-s))
                    term=c/(z+s)
                    hr+=term
                    ratio=abs((z+t)*term)/float(ans.amp[j])
                    assert ratio<1
                    worst=max(worst,float(ratio))
            rem=1-(z+t)*hr-B(z)*D/(1+B(z))
            assert rem.contains(0) and abs(rem)<1e-19
    return len(x),max(ans.dy/ans.y),max(ans.amp),worst


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    ctx.prec=240
    print('case,k,max_relative_radius,max_amp,max_sample_ratio')
    for case,x,l in [
            ('exact',[1.,4.],1),
            ('sparse',[17.,2.**28],17),
            ('permuted',[20.,1.,4.,2.],17),
            ('near',1+np.arange(20)*2.**-52,1),
            ('log',np.geomspace(17.,2**28,62),17),
            ('reverse',np.geomspace(2**28,17.,70),17),
            ('cluster',np.sort(np.r_[np.geomspace(17,34,23),
                                      np.geomspace(2**23,2**28,31)]),17)]:
        print(case,*audit(x,l),sep=',')
    for x in [[],[1],[1,1],[1,-1],[1,float('inf')],[1,float('nan')]]:
        try: poles(x)
        except ValueError: continue
        raise AssertionError('invalid input accepted')

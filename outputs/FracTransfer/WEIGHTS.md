# Certified online weights for fractional actions

For distinct nonnegative shifts $s_i$ and distinct positive sites $x_j$, let

$$
G_{ji}=\frac{\ell+s_i}{x_j+s_i},\qquad
F_j=\frac{q+\ell^\alpha}{q+x_j^\alpha},\qquad
\lambda=G^{-1}F,\qquad \gamma=\frac1{q+\ell^\alpha}.
$$

With snapshots $Y_i=(\ell+s_i)(A+s_i I)^{-1}B$, the interpolated action is
$\gamma\sum_i\lambda_iY_i$. The following errors cover the scalar coefficients only. Interpolation error, snapshot errors and the final matrix arithmetic require separate bounds.

## Interface and limits

* `prepare(s,x,ell=17)` treats the nonempty equal-length lists and $\ell>0$ as their finite binary64 conversions. The plan is read-only by convention. Its `.internal` bounds every normalized weight error **before** the final binary64 conversion by $2^{-80}$. Its `.error` includes that conversion using a crude inverse row norm. Use the controls in [CONTROLS.md](CONTROLS.md) to sharpen the latter bound when available.
* `z = weights(plan,alpha,q)` accepts fractions, integer pairs as tuples, integers or exact binary64 values with $0\le\alpha\le1$ and $0\le q\le 2^{60}$. It guarantees $\|z.\mathrm{w}-\lambda\|_\infty\le z.\mathrm{error}$ and $|z.\mathrm{scale}/\gamma-1|\le z.\mathrm{scale\_error}$. Exact integer arithmetic, correctly rounded CPython integer true division, round-to-nearest binary64 and gradual underflow are assumed. An unrepresentable quotient that overflows raises an exception. Required precision and cost grow with ill-conditioning. A large $|\lambda_i|$ can force absolute errors above $10^{-15}$ in binary64.
* `.nbytes` estimates persistent reachable storage with `sys.getsizeof`, counting shared objects once. It excludes interned field names, temporary integers, allocator overhead and imports. Online workspace is linear in the number $k$ of sites at the chosen precision. The table stores $k^2$ integers plus $O(k)$ power data. No order or shift cache is assumed.

## Inverse and grid selection

Scale $s,x,\ell$ by the largest dyadic denominator $D$ to integers $S,X,E$. Lagrange interpolation of $\prod_i(z+S_i)$ times the rational interpolant, followed by residues at $-S_i$, gives

$$
H_{ij}=(G^{-1})_{ij}=\frac{a_i b_j}{S_i+X_j},\qquad
a_i=\frac{\prod_h(S_i+X_h)}{(S_i+E)\prod_{h\ne i}(S_i-S_h)},\qquad
b_j=\frac{\prod_h(X_j+S_h)}{\prod_{h\ne j}(X_j-X_h)} .
$$

Choose $m\ge0$ minimal with $2^m\ge E/\min X$. Then $F_j\le2^m$ even for sites below $\ell$. Put $B=81+m+\lceil\log_2 k\rceil$. Compute the factors as integer products and retain a dyadic approximation $\widehat H$ with entry error below $2^{-B}$.

For clarity, if $h$ is the difference of bit lengths of an exact numerator and denominator in magnitude, that factor lies strictly between $2^{h-1}$ and $2^{h+1}$ in magnitude. Write $A,C$ for the respective maxima of $h$ for the two factor lists and $z=\lfloor\log_2\min_{ij}(S_i+X_j)\rfloor$. With $J=\max(1,B+A+C-z+5)$, truncate each magnitude after multiplying by $2^{J+1-h}$ and restore its scale and sign. Each relative loss is below $2^{-J}$. The resulting entry error is bounded by $2^{1-J}2^{A+C+2-z}\le 2^{-B-2}$. Flooring the entry onto the $2^{-B-1}$ grid costs less than $2^{-B-1}$ more.

Choose $u\ge0$ minimal with $\|\widehat H\|_\infty\le2^u$ and set $f=82+u$, $d=\max(110,f+m+3)$. The powers below are lower approximations with relative errors at most $\delta=2^{-d}$. Adding exact $q\ge0$ preserves that bound. Dividing two such approximations perturbs each $F_j$ by at most $2^m\delta/(1-\delta)\le 2^{-f-1}$. Floor the result onto the $2^{-f}$ grid. Exact integer dot products then give

$$
\|\widehat H\widehat F-HF\|_\infty
\le k2^{m-B} + 2^u(2^{-f-1}+2^{-f}) < 2^{-80}.
$$

The query adds a half upper-binade spacing for the largest rounded magnitude, with minimum radius $2^{-1074}$, and rounds the sum upward. The plan can use $2^{u+m-52}$ for conversion since $\widehat F$ has magnitude below $2^{m+1}$. The plan reports infinity for very large exponents.

For $2^{-1022}\le\ell\le2^{1020}$, the scale quotient is normal and its relative error is at most $(2^{-53}+\delta)/(1-\delta)$, below the successor of $2^{-53}$. Else the plan uses infinity and the query bounds conversion error by comparing the returned dyadic with the pre-conversion integer ratio. The latter differs relatively from $\gamma$ by at most $\delta/(1-\delta)$. Adding $2^{-108}$ to the outward conversion radius covers this and the cross term, since conversion incurs relative error at most one.

## Directed powers for any rational order

Let $r=\lfloor\sqrt d\rfloor+2$, $P=d+r+3$, $\epsilon=2^{-P}$. Choose the smallest $l\ge0$ such that all sites and $\ell$ are at least $2^{-l}$. Return the lower powers on the grid $2^{-p}$ with $p=P+l$.

For orders with denominator dividing 16, store the input and four successive square roots using integer floors on the final grid. All exact intermediate powers are at least $2^{-l}$, so each floor costs at most $\epsilon$ relative to the exact target. A square root cannot enlarge a relative loss. Products add the losses of their factors at worst. Each stored root costs at most $5\epsilon$ and at most four factors and three multiplies suffice, giving less than $24\epsilon\le\delta$.

For other orders, split each input as $y=2^h a$ with $1\le a<2$. Precompute lower approximations to $\log a$ and $\log 2$ on the $\epsilon$ grid. For $1\le a\le2$, use $t=(a-1)/(a+1)\le1/3$ and

$$
\log a=2t\sum_{j\ge0}\frac{(t^2)^j}{2j+1}.
$$

Keep $M=\lceil P/3\rceil$ terms. The omitted log tail is at most $3^{-2M}\le\epsilon$. Floor $t$, its square, the coefficients and Horner products. The square loses at most $2\epsilon$, each exact partial polynomial is below 2, and the error obeys $e_{j}\le6\epsilon+e_{j+1}/9$, hence $e_j\le7\epsilon$. Including the outer multiplication and tail gives a log loss below $12\epsilon$.

With $n=\lfloor h\alpha\rfloor$, write $y^\alpha=2^n\exp(w)$ where
$w=(h\alpha-n)\log 2+\alpha\log a\in[0,2)$. The lower grid argument $v$ for $w/2^r$ loses at most $\epsilon+24\epsilon/2^r$. Evaluate the exponential series through degree $N=\lfloor(P+1)/(r-1)\rfloor$ by the descending recurrence $u\gets1+\lfloor uv/j\rfloor_\epsilon$, starting at 1. Since $(N+1)(r-1)\ge P+2$ and $v<2^{1-r}$, the tail is below $\epsilon$. The recurrence adds less than $2\epsilon$ by geometric contraction. Each of the next $r$ floor squarings at most doubles relative error and adds $\epsilon$ since the exact targets exceed or equal one. Including argument loss, the final relative shortfall is at most $(5\cdot2^r+24)\epsilon\le\delta$. The remaining $2^n$ scaling is an exact integer shift since $n\ge-l$.

## Standalone checks

Run `OPENBLAS_NUM_THREADS=1 ../../work/venv/bin/python -B weights59.py` from this directory. Exact Gaussian elimination and rational powers test both pre-conversion and returned radii on six clustered cube sites where the binary64 matrix has numerical rank four. Other checks include adjacent shifts and a subnormal scale. Integer powers clear the rational-order exponents to test directed enclosures down to subnormal inputs and on 32 geometric sites at 20 orders.

On the local CPython 3.9 environment, 32 geometric shifts from 1 through $10^9$, 32 geometric sites from 17 through $10^8$, and $\ell=17$ required 65,304 persistent bytes. Seven warm batches gave median CPU 2.97 ms for preparation, 0.143 ms for order $1/2$ and 0.255 ms for $1/3$ with $q=3$. Median elapsed times were 2.98, 0.143 and 0.256 ms respectively. These synthetic timings exclude imports, independent tests and applying the weights to any snapshots.

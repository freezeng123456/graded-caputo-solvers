# Prefix guarantees for variable-step scalar transfer

The kernel solves $(v_j-v_{j-1})/\tau_j+p v_j=c_j$ from $v_0=0$.
Every bound below holds at every prefix in
$\|v\|_W^2=\sum_j\tau_j |v_j|^2$. It combines over real and imaginary
parts and over scalar columns by summing squared bounds. A subsequent
spatial combination needs its own amplification charge.

## Contract and use

Take $u=2^{-53}$, $\eta=2^{-1074}$. Use IEEE binary64 nearest-even,
gradual underflow, correctly rounded FMA, no reassociation, no extra
precision. The supplied $p$ belongs to $[1,2^{28}]$. At most 8192
steps are allowed, each a power of two between $2^{-40}$ and $2^{10}$.
Even the full ratio $2^{50}$ works for the two-word method.

For each real source, let $\tilde c=\mathtt{hi}+\mathtt{lo}$ in exact
arithmetic. The caller ensures $|\tilde c-c|\le4u^2|c|$, exact zeros,
and $|c|\ge2^{-320}$ for the first nonzero. The code checks that
$|\mathtt{lo}|\le2u|\mathtt{hi}|$ and that each nonzero
$|\mathtt{hi}|$ lies in $[2^{-321},1]$. A split obtained by rounding
the exact source, subtracting that represented number exactly and
rounding the residual suffices on the stated normalized domain.

* `evaluate(p,tau,hi,lo)` returns the high word with relative bound
  `DD_BOUND = 2*u` at each supplied site.
* `evaluate_fast(p,tau,hi,lo)` returns the direct FMA recurrence on
  `hi`. Charge $8uM$ when `ldlt(tau,M,pmin)` passes, with
  $1\le p_{\min}\le\min_i p_i$, $1\le M\le2^{38}$. Otherwise use
  the two-word kernel or charge `fast_bound(tau,pmin)`, which finds
  a passing dyadic threshold by binary search, with a universal upper
  bound as the last resort. One grid test covers all the sites and
  directions. To test a budget directly, use a represented $M$ such
  that the exact $8uM$ fits.
* Both expect 1D binary64 arrays, one channel at a time, returning
  $k\times N$ binary64 arrays. `prepare()` builds and loads the C code
  once per process. All-zero prefixes return zero exactly.
* If $p$ was itself rounded from $p_*$ with error at most
  $\epsilon p_*$, multiply the exact-$p$ relative error factor
  $1+\delta$ by $1/(1-\epsilon)$. The total relative error bound is
  $(\delta+\epsilon)/(1-\epsilon)$. For $\epsilon=386u$ this gives
  less than $389u$ for the two-word kernel.

## Recurrence and sharp grid test

Write $D v=(v_j-v_{j-1})/\tau_j$ and $W=\operatorname{diag}(\tau)$.
Then $2\Re\langle v,Dv\rangle_W=|v_N|^2+\sum|v_j-v_{j-1}|^2$,
so $\|(D+pI)^{-1}\|_W\le1/p$. The resolvent identity gives the
preceding charge for perturbing $p$ with no step ratio cost.

At the supplied $p$, set $d_j=1+\tau_jp$, $b_j=1/d_j$,
$(Bv)_j=b_j v_{j-1}$, and $K=(I-B)^{-1}$. All entries of $K$ are
nonnegative. In particular $KB=K-I\le K$ and
$K(I+B)=2K-I\le2K$ entrywise. Every exact solution obeys
$\tau b |c|\le(I+B)|v|$ entrywise. Thus a componentwise source
perturbation bounded by $\zeta |c|$ gives a relative error at most
$2\zeta\|K\|_W$, independently of pointwise cancellation.

A universal bound is $\|K\|_W\le N\sqrt{\tau_{\max}/\tau_{\min}}
\le2^{38}$ by the Frobenius norm. The following sharper test costs
one scalar pass. Let $L=W^{1/2}(I-B)W^{-1/2}$. In exact arithmetic
$\|K\|_W<M$ iff $LL^T-M^{-2}I$ is positive definite. The LDL pivots
are $1-y_j$, where
$$
y_1=M^{-2},\qquad
y_j=M^{-2}+\frac{\tau_j}{\tau_{j-1}}\frac{y_{j-1}}{(1-y_{j-1})d_j^2}.
$$
Every leading submatrix is the corresponding prefix matrix. The same
test at a lower supplied $p$ suffices by positivity and monotonicity.

In `below`, the computed $h=(1+8u)/(M M)$ bounds $M^{-2}$ above even
including both roundings. The step ratio and $\tau p$ are exact.
For a fixed represented $0<y<1$ the computed nonnegative quotient
is at least its exact value times $(1-u)^2/(1+u)^5$, accounting for
the numerator, division, rounded $d$ twice, $d^2$, subtraction and
denominator product. The final addition and multiplication each cost
at most one more factor $1-u$. Multiplication by $1+32u$ therefore
makes the result an upper bound. The map is increasing before the
first failed pivot. All these intermediates are normal and finite
from the parameter ranges and $1-y\ge2^{-53}$ on passing iterations.
A computed failure is inconclusive.

## Direct FMA

The update uses one FMA for $h_{j-1}+\tau_j\mathtt{hi}_j$, a
rounded denominator, and one division. The denominator product
$\tau p$ is exact. With $g=3u/(1-3u)$,
$$
|h-Bh-\tau b\mathtt{hi}|\le g |h|+4\eta .
$$
Indeed the relative multiplier relating the exact update to the
computed value is $(1+\delta_d)/[(1+\delta_1)(1+\delta_2)]$
with $|\delta_i|\le u$, plus at most $4\eta$ from the numerator
and division floors. This remains valid for severe cancellation.
From the split, $|\mathtt{hi}-c|\le\zeta |c|$ with
$\zeta=(2u+4u^2)/(1-2u)$. Each nonzero prefix has
$\|v\|_W\ge2^{-381}$ from its first nonzero alone, using
$\tau/(1+\tau p)>2^{-41}$. Also $\|\mathbf1\|_W\le2^{12}$.
Hence, for $\|K\|_W\le M\le2^{38}$,
$$
\frac{\|h-v\|_W}{\|v\|_W}
\le\frac{(g+2\zeta)M+2^{-600}}{1-gM}<8uM .
$$

## Two-word update

The two-word state $w=h+l$ is the exact sum after a general TwoSum,
including when the lower correction is larger in magnitude than the
uncorrected first word. Thus $|l|\le u|w|+\eta$. Standard TwoSum
is exact under gradual underflow and the stated arithmetic. The
denominator expansion $d=d_h+d_l$ is also exact. The code computes
$\rho=\mathrm{fl}(1/d_h)$, then one step as follows. Each individual
arithmetic operation is rounded, except the named error-free sums.
The notation $h,l$ on the right refers to the preceding state.
$$
\begin{aligned}
(s,e)&=\mathrm{TwoSum}(h,\tau\mathtt{hi}),&
a&=(l+\tau\mathtt{lo})+e,\\
q&=s\rho,&
r&=\mathrm{fma}(-d_l,q,\mathrm{fma}(-d_h,q,s)),\\
R&=r+a,& z&=R\rho,\\
(h_{\rm new},l_{\rm new})&=\mathrm{TwoSum}(q,z).
\end{aligned}
$$
Set $S=|w_{\rm prev}|+\tau|\tilde c|$. A conservative local result is
$$
|w_{\rm new}-b(w_{\rm prev}+\tau\tilde c)|
\le256u^2 b S+2^{-1000}.\tag{1}
$$
Here are the details. Use $|\mathrm{fl}(x)-x|\le u|x|+\eta$,
and only an additive $\eta$ for multiplication by a power of two.
The split gives $|\mathtt{lo}|\le3u|\tilde c|$. The first sum gives
$|s|\le2S+4\eta$ and $|e|\le2uS+2\eta$. Consequently
$|a|\le7uS+8\eta$ and
$|s+a-(w_{\rm prev}+\tau\tilde c)|\le10u^2S+10\eta$.
Since $d_h\le2^{39}$, the reciprocal and first multiply give
$|s-d_hq|\le6uS+2^{40}\eta$ and $|d_lq|\le4uS+\eta$.
The inner FMA has error at most $6u^2S+2\eta$ and magnitude
at most $7uS+2^{41}\eta$. The outer FMA then has error at most
$12u^2S+2\eta$ and magnitude at most $12uS+2^{42}\eta$.
Adding $a$ gives
$$
|R|\le20u S+2^{43}\eta,\qquad
|R-(w_{\rm prev}+\tau\tilde c-dq)|\le50u^2S+20\eta .
$$
Finally $|dz-R|\le4u|R|+d\eta$, accounting for $d/d_h$,
the reciprocal and the product. The last TwoSum introduces no
error in $w_{\rm new}=q+z$, which proves (1). No overflow occurs.
Inductively (1) bounds all states by $2^{25}$ using
$|\tilde c|\le2$, $\tau\le2^{10}$ and $N\le8192$. All products
and sums used for a step starting from that range are finite.
The same induction applies to direct FMA.

With $E=w-v$ and $\kappa=256u^2$ the local result yields
$$
|E|\le K\left[\kappa B|E|+\kappa B|v|
+(\kappa(1+4u^2)+4u^2)(I+B)|v|+2^{-1000}\mathbf1\right].
$$
Using the positive matrix comparisons and the first nonzero
lower bound gives
$$
\frac{\|E\|_W}{\|v\|_W}
\le\frac{777u^2 M+2^{-569}}{1-256u^2M}<0.024u,
\qquad M=2^{38}.
$$
Returning only $h$ adds at most $u\|w\|_W+\eta\|\mathbf1\|_W$,
so $2u$ covers the entire computation. For ratio $2^{20}$ the
same derivation permits $M=2^{23}$.

## Two failures within the domain

Let $n=4096$, $t=2^{-40}$ and take $n$ steps of length $t$ followed
by $n$ steps of length $T=2^{-20}$. Use zero sources on the tail.

1. Set $p=1+2^{-13}$, $c_1=(1+t)/2$, $c_{2:n-1}=t/2$,
   $c_n=-1/2$. All inputs are exact binary64. On the short steps,
   $1+tp=1+t+u$ rounds to $1+t$. Direct FMA returns $h_j=t/2$
   through $n-1$ and zero thereafter. The exact difference $v-h$
   accumulates a same-sign forcing $-u t/2$ before division at
   each of those $n-1$ steps. On the tail its magnitude is at least
   $(n-1)u(t/2)(1-ntp)(1-nTp)$ by Bernoulli's inequality. The
   tail alone gives $\|v-h\|_W/\|h\|_W>4.6\,10^{-10}$ with
   enough slack that the same strict inequality holds after
   changing the denominator to $\|v\|_W$ by the triangle inequality.
2. Set $p=1$, $a=3/8$, and take high words $(1+t)a$,
   $(-1)^{j+1}(2+t)a$ for $2\le j<n$, then $-a$. The exact
   high-only trajectory alternates $\pm ta$ and then vanishes.
   Add the same low word $+u/2$ at each interior short step, or
   $-u/2$ at each. Both exact sources round to identical high words
   by ties to even. The trajectories are $h\pm e$, where on the
   tail $|e|\ge(n-2)t(u/2)(1-nt)(1-nT)$. Thus
   $r=\|e\|_W/\|h\|_W>6.1\,10^{-10}$. Any algorithm given
   just the high words has relative error at least $r/(1+r)$ on
   one of the two inputs by the triangle inequality. Retaining the
   source residual resolves this information loss.

Both checks are reproduced in [check76.py](check76.py) with
120-decimal-digit all-prefix references. [check76.log](check76.log)
also records short independent dense norm checks and local kernel
timings. The numerical references are diagnostics. The guarantees
above are deterministic arithmetic bounds.

# Checked real L1 substitution

Call `separate78.prepare()` once before timing. Form
`p = separate78.fit(A,B,l,h,N,g,cache=False)` and `q = p.evaluate(c)`.
A finite `q.bound` bounds the relative error of the **unscaled**
$n\times N$ array `q.Y` on **every nonzero prefix of this query**
and is at most $10^{-6}$. Exact zero prefixes return zeros. Failure
of a prefix check returns infinity and a NaN suffix. Exceptions in
setup, input validation or SuperLU also give no certificate.

For $t_i=(i/N)^g$ and $\tau_i=t_i-t_{i-1}$, the discrete target and
physical norm are
$$
 (A+d_i I)y_i=F_i+\sum_{k<i}q_{ik}y_k,\qquad F_i=Bc_i,\qquad
 \|y\|_{\tau,m}^2=\sum_{i\le m}\tau_i\|y_i\|_2^2.
$$
Here $d_i=D_{ii}$ and $q_{ik}=-D_{ik}>0$ use the
[exact half-order L1 matrix](../../cycle77/fractional/L1.md) with
zero initial data. No time truncation error is included.

## Conditions

Use the [C59](../../../outputs/FracTransfer/REFINE.md) symmetric
binary64 integer CSR contract. The caller supplies a spectral floor
$1\le\ell\le2^{28}$, $A\succeq\ell I$. The endpoint $h\ge\ell$ is
for interface compatibility. The code checks symmetry, at most five
stored entries per row and $L=\|A\|_\infty\le2^{28}$, so
$\||A|\|_2\le L$. Require $1\le n\le8192$, integer $1\le N\le128$,
integer $1\le g\le14$, signed int64 $B$ of shape $(n,2)$, and
binary64 integer-valued $c$ of shape $(N,2)$ with $|c_{ij}|\le1024$.
Use C59 IEEE arithmetic, CPython nearest-even integer conversion,
compiler support for signed 128-bit integers and no concurrent edits.
The C integer conversion may select either bracketing double.

Write $u=2^{-53}$ and $w=2^{-1022}$. [HALF.md](../half/HALF.md)
gives relative errors at most $7u,19u,2.01u$ respectively for the
stored shift $s_i$, weights $\widehat q_{ik}$ and unnormalized
steps $\widehat T_i$ representing $d_i,q_{ik},T_i=N^g\tau_i$.
All are positive. The positive row sums of $D$ give
$\sum_{k<i}q_{ik}<d_i$. Here $1<d_i<2^{50}$ and the stored
shift and row sum also stay below $2^{50}$.

## Load and history

Compute each entry of $F_i$ exactly in signed 128-bit arithmetic.
Its magnitude is at most $2^{74}$. If all entries of $B$ have
magnitude below $2^{52}$, signed 64-bit arithmetic suffices since
the sum of absolute products is at most $2^{63}-2048$.
Conversion after summation gives $|f_i-F_i|\le3u|f_i|$,
including cancellation down to one. The sum of squares of $f_i$
vanishes exactly when $F_i=0$. Such rows are skipped only while
all previous states were exactly zero.

Let $X_k$ denote returned states, $x_k=\|X_k\|_2$, and $e_k$
prior absolute error bounds. Use $j=i-1$, and abbreviate
$X=\sum_{k<i}\widehat q_{ik}x_k$,
$E=\sum_{k<i}\widehat q_{ik}e_k$.
The code accumulates history with $j$ FMAs per entry, then adds
$f_i$ to get $b_i$. Thus
$$
 \left\|b_i-F_i-\sum_{k<i}q_{ik}X_k\right\|
 \le (j+24)uX+3u\|f_i\|+2u\|b_i\|+2^{16}w.
$$
Indeed the coefficient error is at most $20u$ relative to each
stored weight, the FMA chain costs at most $(j+1)u$ per term,
and the final addition is read backwards from $b_i$. The absolute
floor covers $j+1$ additive underflow errors per coordinate.
Also $\sum q_{ik}e_k\le(1+20u)E$ and
$|d_i-s_i|\le 8u s_i$.

## Spatial defect and retry

The first attempt uses one SuperLU solve with the factor from
[Factor](../../cycle75/real/REAL.md). The proposal may be arbitrary.
With $s=s_i$, $x=x_i$, $b=b_i$, compute
$r\approx b-(A+sI)X_i$ using at most six FMAs per row against
the copied unshifted CSR. The shift is applied separately.
A numerator bound for the local solve error, leaving aside
$2^{12}w$ for underflow, is
$$
 J=\|r\|+8u[(L+s)x+\|b\|].
$$
In particular $\|X_i-(A+sI)^{-1}b\|\le(J+2^{12}w)/(\ell+s)$.

If that proposal fails the prefix test or the state range check,
retry the same row with the [checked C59 correction](../../../outputs/FracTransfer/REFINE.md).
Set $a=2^{104}$ and send $b'=\mathrm{fl}(b/a)$ to `Factor.solve`.
Accepted states have $\|X_k\|_\infty\le2^{86}$, so the history bound
gives $\|b\|_\infty<2^{137}$ and $\|b'\|_\infty\le2^{33}$.
Power-of-two scaling is exact except for possible underflow, giving
$\|b-ab'\|\le2^{111}w$. C59 returns a column $Z$ with error $z$
for $(\ell+s)(A+sI)^{-1}b'$. Form
$X_i=\mathrm{fl}(a Z/\mathrm{fl}(\ell+s))$. Upscaling is exact.
Reading the division back from $X_i$ gives
$$
 J=(\ell+s)(az+4ux),\qquad
 \|X_i-(A+sI)^{-1}b\|\le J/(\ell+s)+2^{113}w.
$$

In both cases apply $(A+sI)^{-1}$ to the exact equation for $y_i$.
Charge the shift error by
$|d_i-s|\|y_i\|\le8us(x+\|X_i-y_i\|)$ and absorb the error
term on the left. The exact denominator is then at least
$\ell+s-8us$. This step avoids converting the retry's solution
error into a residual with an extra condition number.

## Floating-point scalar margins

With $P=1+2^{-24}$ the actual recurrence using computed norms is
$$
 e_i=P\frac{E+(j+24)uX+3u\|f_i\|+2u\|b\|+8usx+J+2^{-360}}{\ell+s}.
$$
Each $n$-term FMA square sum lies between $(1-u)^n$ and
$(1+u)^n$ times the exact sum with additive error at most $2nw$.
After taking roots, either norm is at most $1+2^{-38}$ times
the other plus $2^{-500}$. The two positive history sums have
at most 127 further FMA roundings. Their underflow allowances,
the norm floors multiplied by coefficients below $2^{52}$,
the retry's $2^{113}w$ times $\ell+s<2^{51}$ and scalar
underflows fit inside $2^{-360}$. For example even $2^{13}$
underflows amplified by $2^{160}$ contribute below $2^{-840}$.
Fewer than 64 additional roundings per term, the $20u$ on
$E$, and absorption of $8us$ in the denominator together with
these norm comparisons cost less than the factor $P$.

Accumulate $S=\sum\widehat T_i e_i^2$ and
$R=\sum\widehat T_i x_i^2$ in binary64. Relative to exact sums
using $T_i$, each term sees at most $n+2N+16$ rounding factors
including weight error. The additive error in either sum is
below $2^{-890}$ since $\widehat T_i\le 2^{99}$.
Either root is bounded by $1+2^{-38}$ times its counterpart plus
$2^{-440}$. Require $R\ge2^{-600}$ beyond the zero prefix. Then
$$
 \delta=P(\sqrt S+2^{-360})/\sqrt R
$$
covers the absolute error divided by the computed trajectory norm.
The reverse triangle inequality gives the reported
$P\delta/(1-\delta)$ for $\delta<1/2$, maximized over prefixes.
The factors $P$ cover rounding the scalar tests and final divisions.
The omitted common scale $N^{-g}$ cancels.

No overflow is needed on accepted checks. Squared residual and
load norms are below $2^{300}$. C59 caps both proposed and
correction entries at $2^{64}$, so its formula here gives
$z<2^{130}$ even with the crude divisor lower bound one. From
the positive row sum property, the recurrence increases the
previous maximum error by at most a factor $1+2^{-23}$ plus
$2^{236}$ each step. Thus $e_i<2^{245}$, $S<2^{600}$ and
the cutoff keeps ratios representable. Nonfinite and oversized
proposals cannot pass.

## Cost and checks

Uniform time steps always reuse one LU. Other grids stream one
factor at a time unless `cache=True` requests a factor for each
distinct stored shift. The residual check requires one sparse pass.
A retry adds two triangular solve pairs and two sparse passes. Each
query directly accumulates $nN(N-1)/2$ history FMAs.

CPU seconds in `p.stats['setup']` include `lu`. Query `cpu` splits into
`lu` (including streamed release), `loads`, `solves` and `checks`
(including dispatch and remaining overhead). `correction` is the
second C59 solve within `solves`. A C59 arithmetic exception is
counted as an attempted refinement and charged entirely to checks.
Its incomplete internal passes are absent from the substitution
and pass counts. Use an outer timer to charge exceptions and plan
release. `factors` and `factor_nnz` count setup or query factors.

`retained_bytes` includes the plan CSR, $B$, grid and cached factor
estimates. Each factor includes its private CSR, 12 bytes per SuperLU
stored entry and $16n+8$ bytes for pointers and permutations. Query
`work_bytes` estimates dense scratch plus `stream_bytes` for the
largest live streamed factor. `output_bytes` is separate. Estimates
exclude Python objects, allocator overhead, internal supernodes and LU
workspaces, so use process peak memory for comparisons.

From this directory run
`PYTHONPATH=../../cycle63/deps ../../venv/bin/python -B test_separate78.py`.
[Development checks](test.log) compared 704 prefixes to independent
320-bit Arb direct square-root differences and dense solves,
including 29 forced retries. Damaging both proposals caused refusal.
The larger $n=576$ timings are small synthetic medians only.
[Source digests](frozen.sha256) include the numerical dependencies.

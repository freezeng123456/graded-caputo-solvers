# Checked half-order Caputo L1 filter

Use `half78.prepare()` before timing. For `g=half78.grid(N,gamma)`,
`g.evaluate(p,c)` returns the real binary64 $k\times N$ solution, and
`g.bound(pmin)` bounds the relative error in
$\|v\|_{\tau,m}^2=\sum_{i\le m}\tau_i |v_i|^2$ **at every nonzero
prefix**, simultaneously at all supplied shifts $p_i\ge p_{\min}$.
Zero prefixes are exact. An infinite bound refuses certification.
The target is $(D+pI)v=c_*$ with $v_0=0$, $D$ the
[exact L1 matrix](../../cycle77/fractional/L1.md) at order $1/2$ and
$t_i=(i/N)^\gamma$, $\tau_i=t_i-t_{i-1}$. Charge perturbation of
$p$, spatial combination and discretization error separately.

Assume integer $1\le N\le2048$, $1\le\gamma\le14$, real binary64
vectors of $1\le k\le80$ shifts in $[1,2^{28}]$ and $N$ source
values, each zero or of magnitude in $[2^{-320},1]$. The caller
supplies $c$ rounded once to nearest from the exact source $c_*$,
with exact zeros and $|c-c_*|\le u|c_*|$, $u=2^{-53}$. This last
condition excludes nonzero values rounded to zero. Use CPython
nearest-even integer conversion and binary64 nearest-even arithmetic,
gradual underflow, correctly rounded FMA and square root, no extra
precision or reassociation, and unmodified inputs and plan.

## Stable weights

Write $P_i=i^\gamma$, $T_i=P_i-P_{i-1}$ and
$C=\sqrt{P_N}/\Gamma(3/2)$. In row $i$ let $r_j=\sqrt{P_i-P_j}$.
Then $d_i=D_{ii}=C/r_{i-1}$, and for $1\le j<i$,
$$
 q_{ij}=-D_{ij}=\frac{C(P_{j+1}-P_{j-1})}
 {(r_{j-1}+r_j)(r_j+r_{j+1})(r_{j-1}+r_{j+1})}.
$$
This is the rationalized difference of two adjacent L1 weights.
The literal `0x1.c5bf891b4ef6bp-1` rounds $\sqrt\pi/2$ correctly.
[check78.py](check78.py) verifies the rounding cell by exact fractions
using $\pi=16\arctan(1/5)-4\arctan(1/239)$ and alternating series bounds.

Store $h_i=\mathrm{fl}(P_i)$ and $l_i=\mathrm{fl}(P_i-h_i)$ using
exact integer subtraction. In a gap $G=P_i-P_j>0$,
$P_i/G\le i\le2048$. Thus $|l_i|+|l_j|\le4096u(1+u)G$ and the
exact split discrepancy is at most $4096u^2G$. Two subtractions
and the final addition in `gap` cost at most
$[(1+u)^2-1](1+4096u^2+8192u(1+u))G$ additionally.
Consequent relative error coefficients in units of $u$ are
$$
\begin{array}{c|rrrrrrr}
 &G&r_j\ne0&C& C(P_{j+1}-P_{j-1})&\text{triple product}&q_{ij}&d_i\\
\hline
 &2.01&2.01&3.51&6.53&11.07&19&7
\end{array}
$$
Indeed each square root halves its input coefficient to first order
and adds one rounding. For $C$ the input to the square root is $h_N$,
so the full upper multiplier is
$\sqrt{1+u}(1+u)^2/(1-u)$. The triple product costs at most
$(1+2.01u)^3(1+u)^5$, with corresponding lower products using minus
signs. No gap arithmetic underflows. Positive gaps are at least one,
$P_N\le2^{154}$, all nonzero high and low parts are integers, and
$2^{-157}<q_{ij}\le d_i<2^{78}$ by the formula and positive row sums.

## One positive norm test

Let $B_{ij}=q_{ij}/(d_i+p)$ below the diagonal, zero elsewhere,
$K=(I-B)^{-1}$ and $H=T^{1/2}KT^{-1/2}$ using diagonal $T$.
Rows of $B$ sum to less than one. All entries of $K$ lie in $[0,1]$
by forward substitution, and decrease weakly with $p$. Prefix
restrictions are leading submatrices. Hence one upper bound $M$ for
$\|H(p_{\min})\|_2$ bounds the physical weighted norm of $K$ for
every shift and prefix. For any $x>0$,
$$
 M^2\ \text{can be taken as}\ \max_i (H^THx)_i/x_i
$$
by diagonal similarity and the maximum row sum. The first application
chooses $x\approx H^TH\mathbf1$. Only positivity of that computed
vector is needed. The second application is checked as follows.

Each `apply` computes $y=KT^{-1/2}x$ and $z=T^{-1/2}K^T T y$ by
positive forward and transposed substitution. Expand the result
into nonnegative paths. On each triangular half a path passes through
at most $N$ rows, each with at most $N$ rounded multiply-adds,
a division, and an addition. Per transition the stored $q$ costs
$19u$ and $d+p$ less than $8.01u$. Each lower and upper path ratio,
including the $T$ scalings, lies between
$(1-u)^L$ and $(1-u)^{-L}$ for $L=2N(N+40)+32$. For example,
$1-19u\ge(1-u)^{20}$, $1-8.01u\ge(1-u)^9$ and each square root
of stored $T$ costs less than $2.01u$. There is no underflow or
overflow. With $1\le T_i\le2^{154}$ and $K_{ij}\le1$, exact
first-pass outputs lie in $[1,2^{176}]$. The second starts between
$1/2$ and $2^{177}$, and all intermediates stay below $2^{360}$.
For the lower end, the forward diagonal contribution is at least
$2^{-78}$ before rounding. Nonzero dot terms are at least
$2^{-237}$ and the divisions and transpose updates stay above
$2^{-330}$ when nonzero. These bounds have slack for the path
factors and also hold inductively for partial sums.

Since $Lu<10^{-9}$, the code's multiplier $1+2^{-28}$ on the square
root covers the lower path error, ratio, square root and final
rounding. Thus `g.norm_bound(pmin)` returns a rigorous $M$.
`g.bound(pmin)` runs the test itself and returns $64uM$ if
$M\le2^{38}$, otherwise infinity.

## Rounding the signed recurrence

Let $h$ be the computed trajectory at one supplied $p$, $v$ the
target, and $a_i=(d_i+p)^{-1}$. Each row accumulates the signed
history by chains of at most 16 FMAs, then at most seven pairwise
adds per term. The resulting dot product differs from $\sum q_{ij}h_j$
by at most
$$
 43u\sum q_{ij}|h_j|+2^{13}\eta,\qquad \eta=2^{-1074}.
$$
Indeed $(1+19u)(1+u)^{23}<1+43u$, and fewer than 4096 operations
contribute additive underflow floors. The final addition of $c_i$
and division by the rounded denominator, read backwards from $h_i$,
cost less than $11u|h_i|+4\eta$ after scaling by $a_i$.
The multiplier on $h_i$ is between
$(1-8.01u)/(1+u)^2$ and $(1+8.01u)/(1-u)^2$.
There is no overflow. Starting with outputs of magnitude at most
$2^{13}$, dot intermediates stay below $2^{93}$. By the same local
bounds and $B\mathbf1\le\mathbf1$, each new magnitude is at most
$(1+60u)$ times the previous running maximum plus two. Iterating
keeps all rows below $2^{13}$.

Thus, with $E=h-v$,
$$
 |E|\le K\left[(11I+43B)u(|E|+|v|)+u(I+B)|v|+
 2^{-1040}\mathbf1\right].
$$
Here $a|c_*|\le(I+B)|v|$ charges source rounding without any
pointwise cancellation assumption. Since $KB=K-I\le K$ entrywise,
the weighted norm of the RHS is bounded by
$54uM\|E\|+56uM\|v\|+2^{-1040}M$.
Every nonzero prefix has $\|v\|\ge2^{-477}$ by the first nonzero
alone, using $|c_*|\ge2^{-321}$ there, $d_i+p\le2^{79}$ and
$\tau_i\ge2^{-154}$. It follows that
$$
 \|E\|/\|v\|\le (56u+2^{-563})M/(1-54uM)\le64uM .
$$

## Cost and checks

Setup retains $8[N(N-1)/2+2N]$ bytes of numeric arrays (`g.nbytes`).
The scalar certificate takes four triangular substitutions and
$4N$ doubles of C vector storage. A query costs one forward solve
per shift, with shifts padded to multiples of 16. Besides the
$8kN$ output bytes, scratch consists of $16N$ doubles, 128 blocks
of 16 doubles and two 16-double arrays, excluding input copies for
noncontiguous vectors, stack metadata and compiler temporaries.
Run `../../venv/bin/python -B check78.py` in this directory for
[short regressions](check78.log) against 170-digit decimal direct
differences and dense norm diagnostics. These numerical comparisons
are separate from the guarantee.

# Independent check of the C76 affine scan

I reviewed [scan76.c](../../../outputs/FracTime/scan76.c) under the
[scalar contract](../scalar/SCALAR.md), including exact input zeros,
$|c|\ge2^{-320}$ for the first nonzero, and $|\tilde c-c|\le4u^2|c|$
where $\tilde c=\mathrm{hi}+\mathrm{lo}$ in exact arithmetic. The caller
must establish these conditions. The code checks the complementary word,
shift, grid and runtime conditions. The compile flags in scan76.py matter.

For $d=\lceil\log_2N\rceil$, $M\ge\|K\|_W$, $1\le M\le2^{38}$,
the scan has the following relative bounds at every nonzero prefix, in
the step-weighted 2-norm at the supplied $p$.

| Code path | Bound |
|---|---|
| Ordinary FMA | $(6d+40)uM$ |
| Two-word, returning high only | $2u$ |

All-zero prefixes give exact zeros. Shared $M$ at the smallest admitted
shift works by scalar positivity. Apply the scalar shift perturbation
bound separately if the desired shift differs from the supplied one.
These statements concern individual real temporal channels. Arbitrary
cancellation in later spatial recombination needs a separate bound.

## Arithmetic model and a necessary qualification

Use $u=2^{-53}$, $\eta=2^{-1074}$, $\kappa=64u^2$ and $\theta=2^{40}\eta$.
Let $f_i=\tau_i b_i c_i$, $b_i=(1+\tau_i p)^{-1}$. Denote a node's
slope and forcing by $\beta,\alpha$ (C fields a,b, in that order).
Each leaf computes $b_i(1+\delta_B)$ and $f_i(1+\delta_A)$, up to
additive floors. A node on successive intervals $L,R$ gives

$$
\begin{aligned}
\beta &= \beta_R\beta_L(1+\delta_P)+e_\beta,\\
\alpha &= \beta_R\alpha_L(1+\delta_L)+\alpha_R(1+\delta_R)+e_\alpha .
\end{aligned}
$$

The following uniform bounds suffice, including leaves.

| path | $\lvert\delta_A\rvert$ | $\lvert\delta_B\rvert$ | $\lvert\delta_P\rvert$ | $\max(\lvert\delta_L\rvert,\lvert\delta_R\rvert)$ | each floor |
|---|---:|---:|---:|---:|---:|
| ordinary | $6u$ | $3u$ | $u$ | $u$ | $5\theta$ |
| two-word | $3\kappa$ | $\kappa$ | $\kappa$ | $3\kappa$ | $5\theta$ |

Freeze the realized relative factors and form a real-arithmetic
**shadow tree** by setting all $e$ to zero. Adjacent coefficient
comparisons apply to this tree. They can fail for literal machine
slope products. At $N=64$, all $\tau=2^{10}$ and $p=2^{28}$, the
slope for leaves 33 through 64 rounds to zero, annihilating the
coefficient of leaf 32. Leaf 33 sees positive slopes on disjoint
blocks of lengths 16,8,4,2,1. Their exact product differs from
$b^{31}$ by a tiny relative amount. A multiplicative comparison of
the two coefficients cannot account for this failure. The additive
floors below cover it.

## Local constants

Use $|\mathrm{fl}(x)-x|\le u|x|+\eta$ and general TwoSum, exact under
the prescribed arithmetic. Power-of-two scaling of a high input is
exact. Scaling a low word costs at most $\eta$. For ordinary leaves
the reciprocal of the rounded denominator costs at most $2u/(1-u)$
relative. The high source alone costs at most
$(2u+4u^2)/(1-2u)$ relative, by the word conditions. One further
product gives $6u$ overall. The ordinary FMA has a single shared
relative error and an additive floor.

For two-word code let an operand denote its exact sum $a=a_h+a_l$.
The returned TwoSum low word has $|a_l|\le u|a|+\eta$.
The possibly unnormalized scaled source satisfies the looser
$|a_l|\le3u|a|+2\eta$, sufficient throughout. Use operand magnitudes
below $2^{27}$, justified inductively below.

* In mul, write $X=|ab|$. Then $|a_hb_h|\le(1+7u)X+2^{31}\eta$,
  each cross term is at most $4uX+2^{31}\eta$, and
  $|a_lb_l|\le10u^2X+2^{31}\eta$. The exact residual after the
  high product has magnitude at most $2uX+2\eta$. Rounding its FMA,
  rounding the two cross products, adding those and then adding the
  residual cost at most $(2+8+9+12)u^2X+16\eta$ together.
  The omitted low product and these errors fit $\kappa X+\theta$.
* In add use $X=|a|+|b|$. The high TwoSum residual is at most
  $2uX+2\eta$. The two plain low-word additions cost at most
  $(3+6)u^2X+6\eta$. The final TwoSum is exact. Split this error
  into a floor and relative perturbations of each operand. For
  remaining error $e$ with $|e|\le\kappa X$, choose
  $\delta_a=\mathrm{sgn}(a)e/X$, $\delta_b=\mathrm{sgn}(b)e/X$
  when $X>0$, both zero otherwise. This remains valid for arbitrary
  cancellation between $a$ and $b$.
* In reciprocal, $D=D_h+D_l=1+\tau p$ is exact with $D\le2^{39}$ and
  $h=\mathrm{fl}(1/D_h)$. Then $|1-D_hh|\le u$, $|D_lh|\le2u$,
  $|1-Dh|\le3u$. The two FMAs give $|r-(1-Dh)|\le5u^2+3\eta$,
  $|r|\le4u$. For $z=\mathrm{fl}(hr)$,
  $|Dz-r|\le 5u|r|+2^{39}\eta$, whence $|D(h+z)-1|<\kappa$.

Combining the source split, reciprocal and product gives relative
leaf forcing at most $(1+4u^2)(1+\kappa)^2-1<3\kappa$. A product
followed by add costs at most $(1+\kappa)^2-1<3\kappa$ for the left
branch and $\kappa$ on the right. Local floors fit $5\theta$.

## Adjoining leaves

Each upsweep stage at distance $s=2^r$ joins complete adjacent blocks
of length $s$ at endpoints $2s,4s,\ldots$ in one-based indexing.
The downsweep joins each complete prefix ending at $2s,4s,\ldots$
to its next block of length $s$ when available. After a stage all
multiples of $s$ have complete prefixes. Induction from the largest
distance proves that even truncated lengths have an ordered binary
tree per prefix. No node uses overlapping input segments. There are
$d$ up stages and $\max(d-1,0)$ down stages, so tree depth $H\le2d$.

Write $\alpha_j^*=\sum_{i\le j} w_{ji}f_i$ for the shadow prefix,
$K_{ji}=\prod_{k=i+1}^j b_k$. A coefficient is $K_{ji}$ times the
leaf forcing factor, every forcing branch factor on its path and
the slope factors in all right-sibling subtrees when traversing a
left edge. Such sibling subtrees are disjoint.

Compare inputs $i,i+1$ at their lowest common ancestor. Above this
node all factors agree. Below it $i$ is the rightmost leaf of $L$,
and $i+1$ the leftmost of $R$. The slope of $R$ on the path from
$i$ contains every right-sibling slope used on the path from $i+1$.
They cancel from the difference after factoring them out. The only
extra slope factors are at leaf $i+1$ and at internal products on the
leftmost path of $R$. Thus for the table bounds $A,B,P,E$ on forcing,
slope, product and branch, the sum of unmatched error magnitudes is
at most $2A+B+H(2E+P)$. The diagonal uses only $A+HE$.

Bounding a difference of products by telescoping, all other factors
cost at most $(1+6u)^{2(2N+H+1)}<1+2^{-33}$, since each path sees at
most $2N$ slope factors, $H$ branch factors and one forcing factor.
This proves, for $i<j$,

$$
|w_{ji}-b_{i+1}w_{j,i+1}|\le C K_{ji},\qquad |w_{jj}-1|\le C,
$$

with $C=(6d+16)u$ for ordinary and
$C=190\kappa$ for two-word ($7+7H\le189$ before inflation).
Substitute $f_i=v_i-b_i v_{i-1}$, $v_0=0$. Then
$|\alpha^*-v|\le C K|v|$ entrywise on every prefix.
This step avoids a factor proportional to $N$, even for the two-word
scan with severe cancellation.

For comparison, an absolute-value expansion of the two-word path also
works with a more conservative constant. At most $2(N-1)$ primitive
slope factors, $2H$ branch operations, two leaf forcing operations
and the source split suffice per coefficient. Use $r=2N+2H+1$
and $|f|\le(I+B)|v|$ to get the shadow bound
$2M[(1+\kappa)^r-1]$. This is below $65u$ for the given domain,
using $(1+\kappa)^r-1\le r\kappa/(1-r\kappa)$. A count of $2N-1$
alone would need another argument because a forcing branch can
include both a multiplication and an addition.

## Floors, size and final rounding

With $q=1+8u$, induction on a subtree of $m$ leaves gives
$|\beta|\le q^{2m-1}$ and
$|\alpha|\le m2^{11}q^{2m-1}$. The leaf has $|f_i|\le2^{11}$ by
the split and normalization. At an internal node each product of
child bounds carries $q^{2m-2}$ before the local factor. The slack
up to $q$ covers all local floors. This also bounds intermediate
two-word products by $2^{25}$, justifying the operand limits and
excluding overflow. The same bounds apply with any floors dropped.

A change at one child amplifies by at most four in
$|\Delta\beta|+2^{-25}|\Delta\alpha|$ per ancestor, by the node
equations and $|\beta|\le2$, $|\alpha|\le2^{25}$. Removing one floor
at a time thus changes any prefix forcing by at most
$4N\cdot5\theta\cdot4^{26}2^{25}$ in total. On a nonzero prefix,
$\|v\|_W\ge2^{-381}$ from the first nonzero and
$\|\mathbf 1\|_W\le2^{12}$. Relative floor cost is below $2^{-540}$.

Thus ordinary fits $(6d+40)uM$ including floors. Two-word relative
error is at most $190\kappa M+2^{-540}$ before returning the high
word, with $190\kappa 2^{38}=0.37109375u$. The high word adds at most
$u\|\alpha\|_W+\eta\|\mathbf1\|_W$ absolute, so $2u$ suffices.

[check.py](check.py) and [check.log](check.log) give independent
120-digit prefix diagnostics for the actual C implementation, including
one heavy time step following alternating short-step sources and a
non-power-of-two tree with repeated slope underflow. They are checks
of the derivation and implementation, not a substitute for the proof.

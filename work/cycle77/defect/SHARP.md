# Sharp pole growth threshold for the power-grid lift

This addresses the universal rational class in [POLES](../skeptic/POLES.md), which bounds the [analytic spatial lift](../../cycle76/nonnormal/LIFT.md). A lower bound for this class need not be attained by a particular spatial error or its data. The statements concern exact arithmetic.

## Prefix subtraction

Suppose a lower triangular time matrix $D$ with positive diagonal is accretive in $G=H\operatorname{diag}(q)$, where $H$ is positive diagonal and $q_1\ge\cdots\ge q_N=1$. Put $\Delta_i=q_{i+1}^{-1}-q_i^{-1}$ and let $P_i$ keep the first $i$ time coordinates. If $F$ is proper rational of right half-plane norm at most one and poles among the listed $-p_j<0$ with the listed multiplicity bounds, the [completion](../skeptic/POLES.md) gives a tall isometric-on-the-boundary extension $U$ with
$$
 \|F(D)x\|_H^2\le \|U(D)x\|_H^2
 =\|U(D)x\|_G^2-\sum_{i<N}\Delta_i\|P_i U(D)x\|_G^2.
$$
Causality makes the $i$th prefix exactly the evaluation on $D_i$ acting on $P_i x$. Each factor of the completion is an orthogonal spatial split between the identity and the Cayley transform of $D_i$. The latter is a $G_i$ contraction, so its least singular value in that metric is at least its absolute determinant. Thus
$$
 \|P_i U(D)x\|_G\ge s_i\|P_ix\|_G,\qquad
 s_i=\prod_{b\le i,j}\left|\frac{D_{bb}-p_j}{D_{bb}+p_j}\right|.
$$
The full product contracts in $G$. Subtract the analogous identity for $x$ and use $\|P_i x\|_G^2\le q_1\|x\|_H^2$. This proves
$$
 \|F(D)\|_H^2-1\le q_1\sum_{i<N}\Delta_i(1-s_i^2).
$$
The prefix lower bound applies to the completion before the output projection. It generally fails for $F$ itself. For a stronger inexpensive upper bound on a fixed defect prefix set $W=G-H=\sum_i\Delta_i P_i^*G P_i$. The complementary product reverses the order and interchanges identity and Cayley on each split, finally applying the constant isometry's adjoint. It is a contraction on each prefix in $G$, hence also in the seminorm $W$. Applied after $U(D)$ it gives $B(D)\otimes I$ in time-first ordering, where $B$ is the scalar product of the Cayley factors. Hence the excess is at most
$$
 \lambda_{\max}\left(H^{-1/2}[W-B(D)^* W B(D)]H^{-1/2}\right).
$$
Only the leading time block supporting $W$ is required.

## Matching lower bound with a growing list

Fix $\gamma\ge1$, $0<\beta<1$, $T>0$ and the [L1 grid](../fractional/L1.md) $t_n=T(n/N)^\gamma$. Define
$$
 Z=(N^\gamma/T)^\beta,\qquad
 L=\sum_j r_j,\qquad r_j=\min\{p_j/Z,Z/p_j\}.
$$
Let $\mathcal E$ be the supremum of $\|F(D)\|_H^2-1$ over the universal class. This includes constants and allows unused poles. On the unscaled grid $t_n=n^\gamma$, either all prefixes are $H$-accretive and $\mathcal E=0$, or one fixed prefix fails. In the latter case, for all $N$ containing that prefix,
$$
 c\min(1,L)\le \mathcal E\le C\min(1,L),
$$
where $c,C>0$ depend on $\gamma,\beta$ and the witness prefix, independently of all pole counts and values.

For the upper bound $D_{bb}=Z d_b$ with $d_b>0$ independent of $N$. The [repair](../fractional/L1.md) uses bounded $q_1$ and has $\Delta_i=0$ beyond fixed $m$. Expand $1-s_i^2$ by the union bound. Each summand is
$$
 \frac{4d_b(p_j/Z)}{(d_b+p_j/Z)^2}\le 4\max(d_b,1/d_b)r_j .
$$
Also $1-s_i^2\le1$. These constants can be bounded uniformly for all $\beta\in[0,1]$ at fixed $\gamma$.

For the lower bound let $A$ be the unscaled witness prefix expressed in an orthonormal basis for its physical norm. A unit $v$ has $\Re\langle v,Av\rangle<0$. The same holds for $A^{-1}$ on $Av/\|Av\|$. Split the list at $p_j=Z$, taking the side with at least $L/2$ in total weight. Up to scalar signs the Cayley factors on this prefix are
$$
 R_j=(I-r_j M)(I+r_j M)^{-1},
$$
with the same $M=A^{-1}$ for small poles or $M=A$ for large poles. Write $w$ for its unit witness. Fix $a>0$ with $\Re\langle w,Mw\rangle\le-a$ on both sides and $b=\max(\|A\|,\|A^{-1}\|)\ge1$. Put $\eta=a/(64b^2)$.

* If any selected $r_j\ge\eta/2$, use the single factor on $(I+r_jM)w$. Its squared norm excess is at least $2a\eta/(1+b)^2$.
* Otherwise take all factors on that side if their sum is below $\eta/2$, or stop when first reaching $\eta/2$. Their sum $S$ lies between $\min(L,\eta)/2$ and $\eta$. Starting at $w$, each intermediate $x$ differs from $w$ by at most $e^{4bS}-1$, by expanding the product and using $\|R_j-I\|\le4br_j$. Thus $y=(I+r_j M)^{-1}x$ differs from $w$ by at most $(e^{4bS}-1+bS)/(1-bS)\le10bS$. Consequently $\Re\langle y,My\rangle\le-a+b(10bS)(2+10bS)\le-a/2$. Every update gains $\|R_j x\|^2-\|x\|^2=-4r_j\Re\langle y,My\rangle\ge2ar_j$. The squared excess is at least $2a S$.

These scalar subproducts are admissible. Extend the input by zero beyond the witness prefix. Causality retains the gain in that prefix and the remaining output energy is nonnegative. This proves sharp order of the excess without asserting the exact sharp constant is scalar.

## Spatial refinement

If $p_j=x_j^\alpha$ with $x_j\ge1$ and $0\le\alpha\le1$, take the supremum in $\alpha$. For $Z>1$, if any $x_j\ge Z$, one order matches that site to $Z$. Otherwise the sum $L$ is maximal at $\alpha=1$. The worst excess in the nonaccretive case is therefore
$$
 \Theta\left(\min\left\{1,\frac{\sum_j x_j}{Z}\right\}\right).
$$
Use the distinct spatial sites for the simple-pole class. At order zero coalescence does not change the result because all lower bounds use a positive order. For one prescribed spatial order a very large pole can be harmless, as measured by $L$ above. A nonvanishing excess means a necessary budget inflation for the universal class. It alone does not imply failure at any specific target.

# Independent check of the group design theorem

The [theorem](../design/DESIGN.md) is valid for fixed consecutive group sizes and upper partial-product domination in sorted order. Its class is strictly smaller than the class allowed by the exact half-plane condition for $1<m<k$. The proof does not assert optimality under rounding, a width cap, or a prescribed discrete site menu.

## Short alternation argument

At the GM poles, order the interlacing sites and peaks as $y_0<x_1<y_1<\cdots<x_k<y_k$. The derivative matrix of the peak log magnitudes with respect to the log sites, transposed, is $M-C$ for
$$
 C_{ij}=y_j/(y_j-x_i),\qquad M_{ij}=y_j/(y_j+s_i).
$$
Indeed each of the identical denominator factors in the group has the same derivative weighted by the reciprocal group size. Extend both arrays by a row of ones at index 0 and a row of zeros at index $k+1$. Put $L_i=C_i-C_{i+1}$ and $N_i=M_i-M_{i+1}$ for $0\le i\le k$. For $i\ne j$ one has $L_{ij}<0$. This follows from strict increase of $y_j/(y_j-x)$ on each side of $x=y_j$ and remains true in both outer rows. Also $N_{ij}\ge0$ since the poles are sorted. Consequently $L-N$ has zero column sums and strictly negative off-diagonal entries. Deleting any matching row and column gives a strictly column diagonally dominant square matrix, hence an invertible one. Since $L-N$ is a row transformation of $C-M$, any $k$ columns of the latter must be independent. With at most $k$ active peaks one can prescribe a strictly negative first variation at them, a contradiction.

The remaining steps also check. At a tied site split the two extreme indices of its run in opposite log directions. Each log numerator decreases by strict concavity at all peaks. The denominator either stays fixed or increases by convexity of the increasing sequence of group logs under this outward transfer. Endpoint runs move inward. The fixed-pole alternant is normalized at infinity since each cosine factor limits to $-\cosh\eta_i$ and its sine to $\pm i\sinh\eta_i$, with common sign of the imaginary factors. Here $\cosh\eta_i=(h+\ell+2s_i)/(h-\ell)$. The derivative of each of the phase maps $B$ with respect to log pole and log site with respect to $A$ attains its maximum at $\sqrt{h\ell}$, giving the stated squared contraction factor.

## Pair-only test

For an outward transfer of log mass preserving the product in two groups, require at least one nonsingleton for the pair-level slack argument. At GM poles all internal coefficients of the pair's polynomial difference are then strictly positive by AM–GM on that nonsingleton. In contrast two singletons at $a<b$, transferred to $a/c,bc$ with $c>1$, keep the product fixed and increase the sum of squares. Their difference polynomial in $q=\omega^2$ becomes strictly negative for every $q>0$. Other groups may supply slack at the full-polynomial level. That alone gives no prefix guarantee.

An exact integer example has sites $(64,1024,1125)$ in groups of sizes $(2,1)$, GM poles $(256,256,1125)$ and new poles $(240,240,1280)$. The largest pole now exceeds the largest site. Yet
$$
 \prod_i(q+x_i^2)-\prod_i(q+s_i^2)=564697q^2+1144521527296q.
$$
The new denominator exceeds the GM denominator by $123t^2+30464t$ at every $t>0$. Ordering the sites as $(1024,64,1125)$ gives contraction for every prefix. The first two prefixes use the GM inequality, and the polynomial above handles the last one. Every proper suffix has all its sites smaller than their poles, so $R_i=1$ suffices for local errors. This exhibits both strict enlargement of the design class and strict improvement at these fixed sites using exactly represented data. The general optimality gap follows from the perturbation argument in the design note.

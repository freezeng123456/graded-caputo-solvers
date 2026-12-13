# Sharp time amplification from a finite pole list

This refines the [C76 lift](../../cycle76/nonnormal/LIFT.md). It assumes only a proper rational matrix $F$ with poles among $-p_j$, $p_j>0$, multiplicities at most those listed, and $\sup_{\Re z\ge0}\|F(z)\|_2\le1$. The result is sharp for this information. A specific spatial error, its range of accessible inputs, and constraints shared across fractional orders can give a smaller answer. For example, an exact paired order-one remainder uses one scalar product of factors, which can be measured directly.

Take $G\succ0$ on an $n$-dimensional time space. Define
$$
 C_j=(K+p_jM)^{-1}(K-p_jM).
$$
Require the displayed solves nonsingular. For $K=D,M=I$ this is ordinary evaluation at $D$. In general evaluate $(z+p)^{-1}$ as $R_p=(K+pM)^{-1}M$, including powers by multiplication. This is a rational algebra homomorphism even for singular $M$, since $R_p=(I+(p-p_1)R_{p_1})^{-1}R_{p_1}$ corresponds to the scalar change of variable $u=(z+p_1)^{-1}$. In particular $(z-p_j)/(z+p_j)$ evaluates to $C_j$.

## Exact upper and lower tests

The largest possible **squared** operator norm in the spatial Euclidean and temporal $G$ norm, allowing arbitrary spatial size, equals
$$
 \min t,\qquad H_0=tG,\quad H_k=G,\qquad
 H_{j-1}\succeq H_j,\quad H_{j-1}\succeq C_j^*H_j C_j.
 \tag{1}
$$
Its matching maximization is
$$
 \max \operatorname{tr}(GX_k),\qquad
 \operatorname{tr}(GX_0)=1,\quad X_{j-1}=B_j+Z_j,\quad
 X_j=B_j+C_jZ_jC_j^*,\quad B_j,Z_j\succeq0 .
 \tag{2}
$$
An empty list has factor one. The order of the list is arbitrary. Use $\sqrt{t}$ once for the C76 relative-error matrix divided by its scalar budget. A separate row estimate with an additional pole needs its own applicable list. Repeated poles are appropriate only to the allowed multiplicity. In particular the coincident sites $x_i^0=1$ in a sum of simple fractions give one simple pole at order zero, and some transfers are then constant.

To verify weak duality, telescope $\operatorname{tr}(H_jX_j)$. The difference at each step is the sum of traces of the two slacks in (1) against $B_j,Z_j$ respectively. The Lagrange multipliers for the consecutive equalities in (2) give exactly (1). Both sides have strict feasibility, by increasing the scalar multiples of $G$ backwards in (1), and by splitting a positive definite initial covariance in halves at each stage of (2). Thus finite-dimensional SDP duality gives attainment and equality.

The link to rational functions has three steps.

1. Complete $F$ vertically to a rectangular rational $W$ with $W(it)^*W(it)=I$ and the same allowed denominator. An elementary proof appears below.
2. Write $b_p(z)=(z-p)/(z+p)$. Peel poles in reverse order. If $-p$ is a pole of order $m$, let $Q$ project orthogonally onto the range of its leading Laurent coefficient $R$. The rational identity $W(-\bar z)^*W(z)=I$ implies $R^*W(p)=0$. Left multiplication by $I-Q+b_p^{-1}Q$ removes one order at $-p$ without introducing a pole at $p$. It preserves the boundary isometry. Use $Q=0$ for an unused pole. After all steps the remaining proper pole-free matrix is a constant isometry. Hence $W$ is an isometry followed by factors $I-Q_j+b_{p_j}Q_j$, applied in list order. Conversely, every such product has norm at most one on the right half-plane.
3. On a spatial-time vector, each factor applies the identity on the spatial complement of $Q_j$ and $C_j$ on its range. In an orthonormal spatial basis, let $X=\sum_i v_i v_i^*$ for time slices $v_i$. Its squared norm is $\operatorname{tr}(GX)$. The two orthogonal pieces have covariances $B_j,Z_j$, giving exactly (2). Conversely, any such split can be realized in spatial dimension $2n$. Factor $B_j$ and $Z_j$ into at most $n$ columns each, then concatenate. The current list of time slices and this concatenation have identical left Gram matrix $X_{j-1}$, so differ by a unitary mixing of columns. Choose the projection in that spatial basis onto the second block. Inductively the product realizes every feasible path. More precisely a path needs at most $\max_j(\operatorname{rank}B_j+\operatorname{rank}Z_j)$ dimensions for this construction.

**Size and realness.** Compress a maximizing product on the right to the spatial support of its maximizing input vector, and on the left to the spatial support of the resulting output vector. Each is spanned by at most $n$ spatial slices in a time basis. The two constant isometries can be chosen independently. This preserves the achieved ratio and contractivity, so a square $n\times n$ transfer suffices after zero padding. If $G,K,M$ are real, entrywise conjugate averaging gives real optimal SDP variables. The construction, including compression, then uses real matrices throughout. One pole only needs a scalar and gives $\max(1,\|C_1\|_G)$. With two poles, two spatial dimensions suffice independently of $n$. Indeed two orthogonal projections $P,Q$ split simultaneously into blocks of dimension at most two. Diagonalize $PQP$ on $\operatorname{ran}P$. For each eigenvector $u$, $\operatorname{span}(u,Qu)$ is invariant under both, distinct such spans are orthogonal, and on the remaining complement $P=0$. A product norm is the largest block norm. The example below shows two dimensions are sometimes necessary.

## Completion without a spectral-factor assumption

Set $z=(1+w)/(1-w)$, $q(w)=\prod_j(1+p_j+(1-p_j)w)$ and $P(w)=q(w)F(z)$. Then $P$ is a polynomial of degree at most $k$ and $S=|q|^2I-P^*P$ is positive semidefinite on the circle, of Laurent degree at most $k$. We show $S=L^*L$ there for a possibly tall polynomial $L$ of degree at most $k$.

The cone of sums $\sum_{i,j=0}^k w^{j-i}A_{ij}$ with block matrix $A\succeq0$ is closed, since the trace of the constant coefficient controls $\operatorname{tr}A$. If a separating real functional on Hermitian Laurent polynomials were nonnegative on this cone and negative on $S$, extend it complex-linearly to $\Lambda$. Row-vector polynomials of degree at most $k$ acquire the semidefinite inner product $\Lambda(a^*b)$. Quotient out null vectors. Multiplication by $w$ on degree at most $k-1$ is isometric onto its image, so extends to a unitary on the finite quotient. Its spectral projections $\Pi_\zeta$ give
$$
 \Lambda(w^{j-i}a^*b)=\sum_\zeta\zeta^{j-i}
 \langle\Pi_\zeta a,\Pi_\zeta b\rangle
$$
for constant rows $a,b$ and $0\le i,j\le k$. Thus $\Lambda(S)$ is a sum of positive functionals applied to $S(\zeta)$, a contradiction. Factor the resulting block Gram matrix to obtain $L$. Stacking $P$ and $L$ over $q$ gives the required completion after changing back to $z$.

## A two-step obstruction to scalar tests

Let
$$
 G=I,\quad D=\begin{pmatrix}4&16\\0&8\end{pmatrix},\quad
 (p_1,p_2)=(1,2),\quad
 C_1=\begin{pmatrix}3/5&32/45\\0&7/9\end{pmatrix},\quad
 C_2=\begin{pmatrix}1/3&16/15\\0&3/5\end{pmatrix}.
$$
Take $t=41/25$, $H_1=\operatorname{diag}(1,t)$. The two active slacks in (1) equal $(32/25)(1,-1/3)^T(1,-1/3)$ and $(8/9)(1,-2/5)^T(1,-2/5)$. For $w=(1/3,1)^T$, $x=(2/5,1)^T$, use
$$
 Z_1=ww^T,\quad B_1=(7/6)e_2e_2^T,\qquad
 Z_2=(287/162)xx^T,\quad B_2=(41/75)e_1e_1^T .
$$
These satisfy both covariance updates and saturate every slack. Divide by $\operatorname{tr}(B_1+Z_1)=41/18$ to normalize. Thus the sharp norm is $\sqrt{41}/5$.

An explicit maximizing transfer is
$$
 F(z)=\operatorname{diag}(b_2(z),1)
 \frac1{\sqrt{41}}\begin{pmatrix}\sqrt{14}&\sqrt{27}\\ \sqrt{27}&-\sqrt{14}\end{pmatrix}
 \operatorname{diag}(b_1(z),1).
$$
Apply it to the two time slices $w,\sqrt{7/6}\,e_2$. After the first factor and the orthogonal mixing, the slices are $\sqrt{287/162}\,x,\sqrt{41/75}\,e_1$.

Every scalar bounded rational transfer in this class has strictly smaller norm, including complex ones. Otherwise its isometric completion would attain the same optimum with rank-one initial covariance. The first idle and active kernels are the distinct lines $e_2,w$, so only one piece can be nonzero. The next covariance is supported on $e_2$ or $C_1w=(41/45,7/9)^T$. Neither coincides with $e_1$ or $x$, the only permissible second lines. This contradicts equality. The scalar unit ball is compact in its finite-dimensional function space. Hence taking even the best scalar rational transfer, beyond merely testing subsets of poles, leaves a strict gap.

## Verifying a candidate on order intervals

For a pencil, set $R_j=tH_j^{-1}$ in (1), with $R_0=G^{-1},R_k=tG^{-1}$. Here $R_j$ denotes a metric, distinct from the resolvent $R_p$ above. The inequalities become $R_j\succeq R_{j-1}$ and $R_j\succeq C_jR_{j-1} C_j^*$. The latter follows by comparing the two singular-value tests for $H_j^{1/2} C_j H_{j-1}^{-1/2}$. Write $\Delta=R_j-R_{j-1}$, $\Sigma=R_j+R_{j-1}$. Congruence by $K+pM$ and division by $p$ gives
$$
 p^{-1}K\Delta K^*+p M\Delta M^*+K\Sigma M^*+M\Sigma K^*\succeq0 .
$$
For $p\in[l,u]$ use $1/u,l$ as lower coefficients of the two positive terms. This permits rigorous rational or outward-rounded interval checks for $p=x_j^a$ on any order subinterval. Verify pencil invertibility independently. A common candidate suffices per subinterval. For the more permissive class retaining all listed multiplicities, arbitrarily close upper bounds on the worst norm over a compact interval follow by subdivision. For any fixed target strictly above the supremum of squared optima, each point has a strictly feasible candidate by convex mixing with a loose strict solution. Continuity gives an open neighborhood on which the endpoint check succeeds, and compactness gives a finite covering. This argument requires a fixed pole count and pencils nonsingular throughout. It makes no claim on computational cost or on floating-point evaluation of time solves.

If all sites $x_j$ are distinct, the class with multiplicity $k$ at $a=0$ does not inflate the worst-case supremum over $0<a\le1$. Indeed freeze an optimal product of projections at zero and let its factors vary continuously with $a$ from the right. The lifted product norms converge to the same value. This concerns the universal class. A given fractional solver can have much smaller errors near zero.

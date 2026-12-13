# From shifted data to all orders and directions

For any $0<\ell I\preceq A\preceq u I$ let $K_t(x)=(\ell+t)/(x+t)$ with $K_\infty=1$. Every nonzero Stieltjes mixture $f$ finite at $\ell$ becomes a probability average of $K_t$ after division by $f(\ell)$. This covers $f(x)=(q+x^\alpha)^{-1}$ including $\alpha=0,1$ and $q=0$. See [the density](../FracBank/INEXACT.md) and [Duan and Yang, equation 1.8](https://arxiv.org/pdf/2304.05848#page=3). We denote a normalized exact response by $Y_f=f(A)B/f(\ell)$. All inequalities are homogeneous in the normalization.

## 1. What one interpolation can test

Choose $k$ positive shifts $s_i$ and sites $x_i\in[\ell,u]$. Let $G_{ji}=K_{s_i}(x_j)$ and $L(t)=G^{-1}(K_t(x_j))_j$. With $I K_t=\sum_i L_i(t)K_{s_i}$, Cauchy interpolation gives
$$
 1-\frac{I K_t(\lambda)}{K_t(\lambda)}
 =\prod_i\frac{\lambda-x_i}{\lambda+s_i}
  \prod_i\frac{t-s_i}{t+x_i}.
$$
To see the sign, clear the spectral denominator and note the $k$ zeros at the sites. Evaluating the numerator at $-t$ fixes the multiplier. The product of the two suprema in absolute value gives the relative spectral bound $\rho$, including a constant at infinity. [Massei and Robol](https://arxiv.org/pdf/1908.02032#page=6) use this separation. Positive integration transfers the bound to every target on the same spectrum.

The code uses elliptic functions only to propose sites and shifts. For each product the logarithmic derivative with respect to log argument is a sum of $z/(z-a_i)-z/(z+b_i)$ with $a_i,b_i>0$. Each term decreases strictly between roots. There is one stationary point in each interior gap. The exterior extrema are at the outside endpoints, including infinity. [The scalar checker](nodes59.py) brackets each stationary point, testing derivative signs after an allowance of $10^{-12}$ times the unsigned term sum, then uses exact dyadic endpoint ratios over the bracket. The sign allowance dominates the standard binary64 relative path bound of fewer than 160 operations at $k\le70$. Under the grid and scale caps the rational terms are normal. For the second product the numerator and denominator node lists are interchanged.

For a lifted trial $Z_f=V f(\Theta) C/f(\ell)$ with $\Theta$ a diagonal matrix in $[\ell,u]$, let $K$ bound the condition number of $V$ on its coefficient space. Then $\|(Z_f-I Z_f)c\|\le \rho K\|Z_fc\|$. The exact response obeys the corresponding inequality with $K=1$. If $\|(IY_f-IZ_f)c\|\le\delta\|Y_fc\|$ for all $f,c$, the reverse triangle inequality yields
$$
 \frac{\|(Y_f-Z_f)c\|}{\|Y_fc\|}
 \le\frac{\rho(1+K)+\delta}{1-\rho K}.
$$
Reject if $\rho K\ge1$. The bound needs no accuracy hypothesis on the eigensolver. For the direct interpolant only the exact-response interpolation charge and the errors of its snapshots and evaluation enter. The two projections can be computed with any subspace selection strategy. The check only uses their stored data.

## 2. Transporting measured defects

At shift $s_i$, compute a bounded normalized solve $\widehat Y_i$ by [two residual passes](REFINE.md). To compare with a projected candidate measure the difference $D_i=\widehat Y_i-\widehat Z_i$, charging the snapshot uncertainty and the rounding of $\widehat Z_i$ separately. For the direct interpolant use zero measured difference and charge the solve errors alone, plus the online term below.

[Positive controls](CONTROLS.md) provide $L_i(t)=\sum_j p_j(t)L_{ij}$ and $K_t(u)=\sum_j p_j(t)w_j$ with common nonnegative weights of sum one. Use denominator $(t+u)\prod_i(t+x_i)$. For each input index $l$ bound the norm of $\sum_i D_i e_l L_{ij}$ and add the sum of its local error radii times $|L_{ij}|$. Call the resulting upper bound $E_{lj}$. Summing signed differences before taking norms matters.

Let $d_{0l},d_{\infty l}$ satisfy $\|\ell A^{-1}Bc\|\ge d_{0l}|c_l|$ and $\|Bc\|\ge d_{\infty l}|c_l|$. The first uses the smallest shift $s_1$ since $\ell/\lambda\ge \ell K_{s_1}(\lambda)/(\ell+s_1)$. For a matrix $H$ with two columns these distances are the column norms times the sine of the mutual angle. If each nominal distance is $a_l$ and column uncertainty $\epsilon_l$, a lower bound for the exact distance is $a_l(1-\sum_i\epsilon_i/a_i)$ by the triangle inequality. A nonpositive bound is rejected.

Every normalized response dominates the unshifted normalized inverse in norm by scalar comparison. It also has norm at least $\|Bc\|$ times the averaged $K_t(u)$. Consequently a valid $\delta$ is
$$
 \sum_l\min_{\nu\in[0,1]}\max_j
 \frac{E_{lj}}{(1-\nu)d_{0l}+\nu d_{\infty l}w_j}.
$$
Any finite nonempty set of choices for $\nu$ remains valid, here $0,1/64,\ldots,1$. The same convex weights transport both numerator and denominator even after integration. Uniformity therefore costs finitely many small controls. A residual comparison based only on the inverse would be invalid by [the block example](../FracBlock/ENDPOINT.md).

## 3. The two-source angle

Separate spectral bases need no lower singular value bound on their concatenation. Put $M_t=Y_t^\top Y_t$. If $M_t\succeq h\,\mathrm{diag}(M_t)$ at every shift, the same inequality holds for $Y_f^\top Y_f$. Indeed,
$$
 \frac1{(\lambda+t)(\lambda+s)}
 =\int_0^1\frac{dv}{[\lambda+vt+(1-v)s]^2}.
$$
Thus products of two normalized kernels are positive averages of squares of normalized kernels. The normalization is seen by evaluating at $\ell$. Limits cover a constant. Integrating twice proves the cone inequality. In particular $\sum_l |c_l|\|Y_fe_l\|\le\sqrt{2/h}\|Y_fc\|$.

For two columns the best $h$ is one minus the absolute cosine. At verified sample shifts take lower bounds on $h$. Choose the nearest available shift in $\log K_t(u)$. If its squared spectral distortion is at most $R$, the new floor is at least $2h/[R(2-h)+h]$. To prove the formula use the minimum of $\|a-vb\|^2/\|a+vb\|^2$ over real $v$, equal to $h/(2-h)$. The common transformation from one shift to another lowers this ratio by at most its squared condition number, given by the squared ratio of the larger and smaller $K_t(u)$ values. For interior nearest shifts $R$ is bounded by the adjacent ratio. At exterior gaps use its square.

The split-space arm uses this factor only on the interpolation error of $Z$ and online assembly. With $d=\rho+\delta$, $a=\rho\max_l K_l$ and $a<1$, each projected column has norm at most $(1+d)/(1-a)$ times its exact counterpart. The split projection bound is $d+a(1+d)\sqrt{2/h}/(1-a)$. The fully independent arm proves per-column bounds $\eta_l$ first, then uses $\sqrt{\sum_l\eta_l^2/h}$. For that arm, cross products use a small cross Gram of the two stored spaces and an auxiliary log-spaced grid with maximum step about 0.08. Increasing the absolute cosine by $2(\eta_1+\eta_2)$ covers normalization of each imperfect column. The measured self Gram and rounding guards appear in [separate59.py](separate59.py).

## 4. Numerical contract

This is a conditional binary64 analysis. Use assertions and the documented input ranges. Python integers and rational comparisons are exact. Assume round-to-nearest binary64, gradual underflow, no reduced precision, no overflows, correctly rounded basic operations, and dot products bounded by the ordinary sum-of-absolute-products model with at most one product and the corresponding addition path per entry. Fused multiply-add is allowed with that same bound. The [C helper](REFINE.md) has the stricter stated model. The factorization, SVD, Gram eigensolver, special-function library and screening metrics only propose data.

Use $u_f=2^{-53}$. With $N\le2^{18}$, small dense dimension at most 140 and the input limits, the distance test inflates the measured absolute correlation by $5\times10^{-10}$ plus relative padding. The floor routine uses the same guard. The near-isometry test bounds the infinity norm of $V^\top V-I$ by its measured value plus $(N+5)u_f$ times the outer product of column norms, with padding. A value exceeding 0.01 is rejected. The condition number is bounded by the square root of the resulting upper and lower spectral ratio. For the two independent spaces the $5\times10^{-9}$ self and $10^{-8}$ cross guards cover at most 70 entries with a per-entry error below $4\times10^{-11}$ and the short coefficient products. Final positive sums and computed norms are padded by $1+10^{-8}$. The prototypes target ordinary finite arrays in the stated scale range. They are not general interval arithmetic libraries.

[paired59.py](paired59.py) charges $(r+8)u_f$ times the sum of absolute projected column contributions at each training shift, plus $3u_f$ times the measured difference norm. The additional dot product with the cardinal coefficients costs $(k+3)u_f$ times the absolute sum and their supplied coefficient radii. [The bank](WEIGHTS.md) uses an integer-weight error below $2^{-80}$ before conversion. It charges $(k+6)u_f$ times the absolute cardinal sum and $2^{-79}$ per term, covering coefficient, scale and assembly rounding.

The spectral query uses [64 verified root levels](../FracFast/ACTION.md). The upper site limit is now $2^{28}$. The omitted binary exponent contributes at most $28\log(2)2^{-64}<u_f$ in the exponent and rounding the shift mixture adds below $2^{28}2^{-97}<u_f$. The root proposal check is unchanged. A path allowance $(r+500)u_f$ with padding covers the scalar evaluation and final dot products. Multiplication by $\sqrt r K$ bounds the absolute column sum relative to a projected column by Cauchy–Schwarz. The angle test then covers arbitrary combinations. Tiny additive allowances cover negligible underflow terms at the benchmark scales. For $q>2^{60}$ return $B/(1+q)$ in exact scaled form. Its relative error is at most $(u-1)/(1+q)<2^{-32}$.

The columns and a common exact rational scale represent the numerical answer. For the lattice-reduced input basis $B'=BP$, retain $P^{-1}$ exactly and interpret a query on the original $Bc$ as the stored output applied to $P^{-1}c$. A separate ordinary floating-point back transformation or an arbitrary rounded dot product with $c$ can lose this guarantee.

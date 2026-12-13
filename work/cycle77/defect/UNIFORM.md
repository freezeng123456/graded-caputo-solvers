# Uniform temporal orders at the pole growth boundary

Fix $\gamma\ge1$ and $T>0$ throughout. Write
$$
 U=\{\beta\in(0,1):\text{some finite L1 prefix on }t_n=n^\gamma\text{ fails physical accretivity}\}.
$$
This is open by continuity. If empty, the physical transfer incurs zero excess at all orders. Otherwise put $\beta_*=\inf U$, which lies in $(0,1)$ by [SMALL](SMALL.md). Then for nonempty lists of distinct sites $x_{j,N}\ge1$, the squared amplification excess of the [universal class](SHARP.md) tends to zero uniformly over temporal and spatial orders $\beta,\alpha\in[0,1]$, $p_j=x_{j,N}^\alpha$, **if and only if**
$$
 \limsup_{N\to\infty}\frac{\log\sum_j x_{j,N}}{\log N}\le\gamma\beta_* .
$$
In particular, equality suffices here. In contrast, at a fixed order strictly inside $U$, convergence requires the little-oh condition in [SHARP](SHARP.md).

Necessity follows by choosing a fixed $\beta\in U$ whose exponent lies below the limsup and applying the lower bound on a subsequence. For sufficiency, any subsequence with excess bounded below must have $\beta_N\in U$ and, on a further subsequence, $\beta_N\to b\ge\beta_*$. If $b>\beta_*$ the uniform upper bound from [SHARP](SHARP.md) tends to zero. At $b=\beta_*$ every finite prefix is accretive by openness of $U$. The following stability result then bounds the excess by arbitrary $\epsilon>0$ for all sufficiently large $N$, independently of the poles. The endpoints $\beta=0,1$ are already accretive.

## Stability at any interior order with accretive prefixes

Use the notation and unscaled grid of [SMALL](SMALL.md), with $Q_\beta(x)=x^*(B+B^*)x$, $V_\beta(x)=\sum_n W_n|x_n|^2$, $V_\beta^K$ the same sum through $K$, and all vectors finitely supported. Work on a compact order interval $J\subset(0,1)$ containing $b$ in its interior. Assume $Q_b\ge0$. For any $\epsilon>0$, all sufficiently nearby $\beta$ are accretive in $G=H\operatorname{diag}(q)$ with $q_n=1+\epsilon$ through $K$, $q_n=1$ thereafter.

First, every fixed finite prefix at $b$ is positive definite. A null vector, if any, may be made entrywise nonnegative by taking absolute values, since the off-diagonals are negative and the matrix is positive semidefinite. Its extension by zero to the next prefix would be a null vector there too, contradicting the strictly negative entry in the new row of the matrix-vector product. Hence for some $d>0$ and all nearby orders,
$$
 Q_\beta(P_Kx)\ge d V_\beta^K(x).
$$
Here $P_K$ keeps the first $K$ entries. The row slack argument of [SMALL](SMALL.md) also gives constants $a,C>0$ uniform on $J$ with
$$
 Q_\beta(x)\ge a V_\beta(x)-C V_\beta^K(x).
$$
Indeed the slack on the tail is at least $pW_n/4$, and the finitely many early row deficits are uniformly bounded relative to $W_n$ by the L1 column bound. This uses $2|x_n x_j|\le|x_n|^2+|x_j|^2$.

It remains to show that for any $\delta>0$, all sufficiently nearby orders satisfy $Q_\beta(x)\ge-\delta V_\beta(x)$ uniformly in the support size. Take the logarithmic cutoff
$$
 \theta_n=\min\{\pi/2,\eta\max(0,\log(t_n/t_K))\},\quad
 y_n=x_n\cos\theta_n,\qquad z_n=x_n\sin\theta_n .
$$
The vector $y$ is supported on a fixed finite prefix for fixed $\eta>0$, and $P_K z=0$. Direct expansion using $1-\cos u\le u^2/2$ and the moment bound below gives
$$
 Q_\beta(x)\ge Q_\beta(y)+Q_\beta(z)-C_1\eta^2 V_\beta(x).
$$
Choose $C_1\eta^2<\delta/2$. The tail term is nonnegative and the finite prefix term is at least $-(\delta/2)V_\beta(y)$ for nearby $\beta$ by continuity. This proves the assertion. Now take a convex combination, using weight $0<\lambda<1$ on the row slack estimate with $\lambda C\le\epsilon d$, and $1-\lambda$ on the estimate with $\delta<\lambda a$. Adding $\epsilon Q_\beta(P_Kx)$ gives a nonnegative form. This sum is exactly the reweighted symmetric part, by causality. Norm equivalence therefore costs at most $1+\epsilon$ in squared norm.

## Uniform moment bound

For each $n$, uniformly on $J$,
$$
 \sum_{j<n} b_{nj}\log^2(t_n/t_j)+\sum_{k>n} b_{kn}\log^2(t_k/t_n)\le C_2 W_n .
$$
Constants may depend on $J,\gamma$. Both consecutive time ratios and step ratios are bounded by a fixed $R$. The following estimates use the identities and derivative bound from [SMALL](SMALL.md).

* For $t_{j+1}>t_n/2$, $t_j/t_n\ge 1/(2R)$ and $\log^2(t_n/t_j)\le C(1-t_j/t_n)$. Sum using the telescoping moment identity in [SMALL](SMALL.md). For $t_{j+1}\le t_n/2$ use $b_{nj}\le 2\beta W_n(\tau_j+\tau_{j+1})/t_n$ and $\log^2(t_n/t_j)\le C(t_n/t_{j+1})^{1/2}$. The sum is bounded by the integral of $t^{-1/2}$ from zero to $t_n$, times $C W_n/\sqrt{t_n}$.
* For $k=n+1$, the term is at most $\tau_{n+1}^p(\tau_{n+1}/t_n)^2\le C W_n$. When $k\ge n+2$ and $t_k\le2t_{n+1}$, put $s=t_k-t_{n+1}$. Nondecreasing steps give $t_k-t_n\le2s$. Hence $b_{kn}\log^2(t_k/t_n)\le C\tau_n\tau_k s^{1-\beta}/t_n^2\le C\tau_n\tau_k t_n^{-1-\beta}$. Summing these $\tau_k$ costs at most $2Rt_n$.
* For $t_k>2t_{n+1}$, the derivative estimate gives $b_{kn}\le C\tau_n\tau_k t_k^{-1-\beta}$. Use $\log^2(t_k/t_n)\le C(t_k/t_n)^{\beta/2}$ uniformly since $\inf J>0$. The sum is bounded by $C\tau_n t_n^{-\beta/2}\int_{t_n}^\infty t^{-1-\beta/2}\,dt\le C' W_n$.

These bounds are uniform over all truncations and justify the decomposition without exchanging limits of infinite matrices.

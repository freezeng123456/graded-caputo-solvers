# A finite repair with an infinite-tail error bar

This uses [the L1 notation and column bound](../fractional/L1.md), with $S=HD+D^*H$ (no factor $1/2$). Statements here are exact-arithmetic implications on the discrete time equations. Take a power mesh $t_i=c i^\gamma$, $\gamma\ge1$, $0<\beta<1$, and write $p=1-\beta$. The construction also works on any nondecreasing-step mesh with the required column bounds. For a finite grid one may append steps satisfying the hypotheses or use the finite sums directly.

## Grounding the omitted rows

Let $r$ be at least the last index with $\delta_i>s_i$ in the L1 bound, so every row $n>r$ has nonnegative slack even counting all its earlier neighbors. Let $m\ge r$. Write
$$
 f_i(t)=a_{i+1}(t)-a_i(t),\qquad c_{ni}=\tau_n f_i(t_n)=-S_{ni}\quad(n>i),
$$
where $a_i(t)$ is the average of $(t-s)^{-\beta}/\Gamma(p)$ over step $i$, $t\ge t_i$. The difference $f_i$ is positive and decreasing: pair points at the same relative position on the two steps, then integrate the kernel's positive $s$ derivative between them. At $t=t_{i+1}$ use the continuous extension of the averages.

Choose upper bounds $b_i$ on $\sum_{n>m}c_{ni}$ for each $i\le m$, for example the minimum of
$$
 (1+\delta_i)d_i-\sum_{i<n\le m}c_{ni},\qquad
 c_{m+1,i}+I_i(t_{m+1}),\quad
 I_i(T)=\frac{\operatorname{avg}_i(T-s)^p-\operatorname{avg}_{i+1}(T-s)^p}{\Gamma(1+p)} .
$$
Here $d_i=\tau_i^p/\Gamma(1+p)$. The second bound charges the first omitted step explicitly, then bounds the rest by a decreasing right-endpoint sum's integral. The integral is $I_i(T)$ since the difference of the averages at infinity vanishes. This works even for $i=m$ and $T=t_{m+1}$. For a known last point $t_N$ subtract $I_i(t_N)$ when $N>m$, and take $b_i=0$ when $N=m$.

Set $K_m=S_m-\operatorname{diag}(b)$. Then for all $N\ge m$,
$$
 S_N\succeq K_m\oplus0 .
$$
Indeed each cross edge contributes $c_{ni}|v_n-v_i|^2$ after assigning its weight to both diagonals. The remaining tail matrix is diagonally dominant with nonnegative diagonal, and any overcharge in $b$ adds nonnegative diagonal slack on the prefix. The bound also restricts to shorter prefixes. For fixed $i$ on the unscaled grid the infinite sum is asymptotic to $\ell_i t_m^{-\beta}/\Gamma(p)$, $\ell_i=(\tau_i+\tau_{i+1})/2$. This follows from $f_i(t)\sim\beta\ell_i t^{-1-\beta}/\Gamma(p)$ and the two-sided integral comparison below. The first-plus-integral rule has relative error $O(m^{-1})$ there. Uniformly in $i\le m$, $b_i/\tau_i=O(\tau_m^{-\beta})$: for $i\ge m/2$ use the column cap and for $i<m/2$ use the derivative bound in the convergence proof below. The latter rate is in the unscaled physical norm. A change of time scale multiplies $S,K$ by $c^p$, $H$ by $c$, and $D$ by $c^{-\beta}$.

## A smaller repair and a computable gap

Denote by $\mathcal S_r(A)$ the Schur complement keeping the first $r$ coordinates. Use
$$
 L=\mathcal S_r(K_m),\qquad U=\mathcal S_r(S_m).
$$
With the column cap included, all eliminated principal blocks have positive row sums and nonpositive off-diagonal entries: in addition to nonnegative full slack they retain the diagonal weights of the connections to $1,\ldots,r$. They are positive definite with nonnegative inverses by the minimum principle. Assume $r\ge1$ here. If there are no row deficits one may just use $H$.

Minimizing the quadratic form over the eliminated variables gives
$$
 S_N\succeq L\oplus0,\qquad L\preceq \mathcal S_r(S_N)\preceq U\qquad(N\ge m).
$$
The upper bound follows by setting all components beyond $m$ to zero. Thus $\|U-L\|_2$ bounds the error in the core matrix needed to test **any** repair supported through $r$. A negative direction of $U$ disproves physical accretivity, while $L\succeq0$ certifies it for all prefixes, independently of $N$. The gap is for the accretivity constraint and does not directly bound the error of a separately optimized transfer factor.

## Two ways to use the core

Let $E=D_r$. For $R\succeq0$, $L+R\succeq0$, solve
$$
 E^*W+WE=R .
$$
The solution is positive semidefinite by integrating $e^{-tE^*}R e^{-tE}$ from zero to infinity. The diagonal of $E$ is positive. Lower triangularity gives $D^*\widehat W+\widehat W D=\widehat R$, with hats indicating zero padding. Thus $G=H+\widehat W$ is a positive definite accretivity metric, and the Cayley transforms also contract in the seminorm of $\widehat W$ itself. This proves the needed premise of the [complementary product argument](../defect/SHARP.md) without diagonal $W$.

More generally, let $z_j>0$ be the pole parameters in the [finite-pole transfer bound](../skeptic/POLES.md), $T_j=(E+z_j I)^{-1}$ and $C_j=I-2z_jT_j$. Compute backward from $X_k=0$ using
$$
 X_{j-1}\succeq X_j,\qquad X_{j-1}\succeq C_j^*X_jC_j-2z_jT_j^*LT_j .
$$
Then the squared physical transfer factor is at most
$$
 1+\lambda_{\max}(H_r^{-1/2}X_0 H_r^{-1/2}).
$$
In fact $H_j=H+\widehat X_j$ decreases with $j$. Congruence of the full Cayley inequality by $D+z_jI$ gives $2z_j S_N$ plus a correction supported through $r$, and the displayed condition is precisely the resulting test after replacing $S_N$ by $L\oplus0$. Bound $H_0$ by the stated scalar times $H$ to start the chain.

A feasible greedy update adds the positive spectral part of the second right-hand side minus $X_j$ in $H_r$-orthonormal coordinates, transformed back by congruence. No optimality is implied. The Lyapunov construction is another feasible chain: set $B_j=\prod_{\ell>j}C_\ell$, $X_j=W-B_j^*WB_j$. The factors commute and $W-C_j^*WC_j=2z_jT_j^*RT_j\succeq0$. Hence $X_{j-1}-X_j=B_j^*(W-C_j^*WC_j)B_j\succeq0$ and $X_{j-1}-C_j^*X_jC_j=W-C_j^*WC_j$. This recovers the complementary bound. Optimizing the small chain can only improve it. Reducing $m$ rows to $r$ costs $O(m^3)$ once and $O(m^2)$ storage in dense arithmetic. The greedy chain or the Lyapunov product uses $O(kr^3)$ further work and $O(r^2)$ working storage. A numerical candidate still needs validation of the inequalities with outward error allowances.

## Why the core gap closes

Fix $r,\gamma,\beta$ and use $c=1$. With both caps above, for every $0<\eta<p$,
$$
 \|U-L\|_2=O(t_m^{-\min(\beta,\eta)}).
$$
The same result holds with any sharper valid caps. This is a bound on the actual Schur bracket, including the effect of charging cross edges on the diagonal. It does not assume that $S_N$ is positive definite.

Let $A=(S_m)_{r+1:m,r+1:m}$, $A_0=A-\operatorname{diag}(b_{r+1:m})$, and let $-C$ denote the coupling from the core to these rows. Put $u=A^{-1}C\mathbf1$, $v=A_0^{-1}C\mathbf1$. Both are between zero and one componentwise. By the resolvent identity all entries of $U-L$ are nonnegative, with total
$$
 \mathbf1^*(U-L)\mathbf1=\sum_{i\le r} b_i+\sum_{r<i\le m}b_i u_i v_i .
$$
This total bounds the norm. Write $w_n=\tau_n t_n^{-\beta}/\Gamma(p)$. The full slack of row $n>r$ in $K_m$ is at least $\tau_n a_{n1}-\delta_n d_n\ge (1-o(1))w_n$ as $n\to\infty$, uniformly in $m\ge n$, since $\delta_n=O(1/n)$ and $\tau_n/t_n\sim\gamma/n$. Summing $Au=C\mathbf1$ therefore gives
$$
 \sum_{r<i\le m}(b_i+w_i)u_i=O(1).
$$
Indeed $\sum C_{ij}$ is bounded by the fixed core column bounds, and finitely many early $w_i$ cost a constant.

We next show $v_n=O(t_n^{-\eta})$ independent of $m$. The barrier $y_i=t_i^{-\eta}$ satisfies $(K_m y)_n\ge0$ for sufficiently large $n\le m$: weighted later neighbors only help relative to row slack, and
$$
 \frac1{w_n}\sum_{j<n} c_{nj}[(t_n/t_j)^\eta-1]
 \longrightarrow \beta\int_0^1(1-x)^{-1-\beta}(x^{-\eta}-1)\,dx
 =1-(p-\eta)\operatorname{B}(1-\eta,p)<1 .
$$
For the identity, split $x^{-\eta}-1=x^{1-\eta}-1+(1-x)x^{-\eta}$ and integrate the first term by parts. For convergence put $x_j=t_j/t_n$. On compact subintervals of $(0,1)$, $c_{nj}/w_n$ is the difference of adjacent averages of $(1-x)^{-\beta}$ and yields the ordinary Riemann limit. The positive measures with masses $(1-x_j)c_{nj}/w_n$ have total tending to $1/p-1$ by summation by parts (the full kernel average minus its first-step average). This equals the mass of the interior limiting density $\beta(1-x)^{-\beta}$, so there is no lost endpoint mass. The multiplier $(x^{-\eta}-1)/(1-x)$ is bounded near one. Near zero, $c_{nj}/w_n\le C(x_{j+1}-x_{j-1})$ for $x_{j+1}\le1/2$. Since $x_{j+1}/x_j\le2^\gamma$, the contribution from $x_j<d$ is $O(d^{1-\eta})$. This proves the limit. Extend $v$ by ones on the core, multiply $y$ by a fixed constant to dominate $v$ on the finitely many exceptional early rows, and apply the minimum principle to the remaining rows of $K_m$.

For $i\le m/2$, pairing the two neighboring steps gives
$$
 f_i(t)\le\frac{\beta\ell_i}{\Gamma(p)}(t-t_{i+1})^{-1-\beta}.
$$
Consequently $b_i\le C\tau_i t_m^{-\beta}$ and $b_i/w_i\le C(t_i/t_m)^\beta$ there. On these indices $b_i v_i/w_i=O(t_m^{-\min(\beta,\eta)})$. On $i>m/2$ simply use $v_i=O(t_m^{-\eta})$. Apply the summed bound on $(b_i+w_i)u_i$ and charge $\sum_{i\le r}b_i=O(t_m^{-\beta})$ to conclude. When $\beta<1/2$ the rate $t_m^{-\beta}$ is attained by this bracket because each fixed core column already costs that much.

## Optional sharper tail sum on power meshes

A simple lower comparison is $(1+1/m)^{1-\gamma} I_i(t_{m+1})\le\sum_{n>m}c_{ni}$. Bound the integral by the left-endpoint sum and use $\tau_{n+1}/\tau_n\le(1+1/m)^{\gamma-1}$.

For a sharper upper comparison keep $c_{m+1,i}$ exactly. Let $a=m+3/2\ge(\gamma+1)/2$ and $T=c a^\gamma$. An upper bound on the sum from $n=m+2$ onward is
$$
 I_i(T)\left[1-\frac{\gamma-1}{2a}\min\{1,(1-1/a)^{\gamma-2}\}
 \frac{\gamma\beta}{1+\gamma\beta}\right].
$$
Indeed $f_i(t)$ is a positive power series in terms $t^{-\beta-k}$, $k\ge1$, for $t>t_{i+1}$, by binomial expansion under the two averages. Thus $F(x)=(t(x)-t(x-1))f_i(t(x))$ is a positive sum of terms proportional to $x^{-\gamma(\beta+k-1)}[1-(1-1/x)^\gamma]$. Both factors are positive, decreasing and convex for $x\ge a$ (the bracket's second derivative has the sign of $2x-\gamma-1$). Midpoint quadrature gives $\sum_{n\ge m+2} F(n)\le\int_a^\infty F(x)\,dx$. Taylor's formula bounds the step by $t'(x)[1-(\gamma-1)\min\{1,(1-1/a)^{\gamma-2}\}/(2x)]$. For each series term the integral with the extra $1/x$ divided by the integral without it is $\gamma(\beta+k-1)/[a(1+\gamma(\beta+k-1))]$, minimized at $k=1$.

For fixed $i$ this upper comparison has relative error $O(m^{-2})$. The midpoint error is $O(a^{-2-\gamma\beta})$ by $F''(x)=O(x^{-3-\gamma\beta})$. The step approximation loses a relative $O(a^{-2})$, and terms $k\ge2$ are only a relative $O(a^{-\gamma})$ in the integral and lose another factor $O(a^{-1})$ in the correction. This fixed-column estimate is separate from the Schur gap result.

## Integer-verified one-entry repair

[check.py](check.py) uses $\beta=1/2$, $t_n=n^\gamma$ with integer $\gamma$ and works with $\Gamma(3/2)S$ so only square roots, rational operations and comparisons are required. Every value is enclosed on a $10^{-60}$ lattice with directed integer division and integer square root. We use $r=2\gamma$ (sufficient by the L1 bound) and the first-plus-integral and column caps. Taking only the linear branch of $\delta_i$ in the arithmetic upper bound is conservative for the minimum. Each Schur update subtracts a product of nonpositive entries divided by a positive pivot. Directed entrywise lower bounds for $K_m$ and upper bounds for $S_m$ therefore propagate by monotonicity. Every pivot through index two has a verified positive lower bound, so we can reduce further to index one. The [results](check.txt) give the resulting lower and upper pivots scaled by $10^8$, and an upper bound on $\Gamma(3/2)\|H_r^{-1/2}(U-L)H_r^{-1/2}\|_2$ scaled by $10^{12}$ via its trace.

* At $\gamma=6$, $m=24$ gives a final lower pivot $0.49793966>0$, proving physical accretivity on **every** prefix.
* At $\gamma=7$, $m=96$ brackets the final scalar for every $N\ge96$ by $[-0.34001952,-0.33998017]$. Weighting just the first row by $q_1$ adds $2(q_1-1)$ to this pivot. Thus $q_1=1.17000976$ suffices for every prefix (including shorter ones by restriction), and any such one-entry repair covering all prefixes requires $q_1\ge1.169990085$. The squared pole-dependent upper bound becomes $1+0.17000976(1-|\prod_j(D_{11}-z_j)/(D_{11}+z_j)|^2)$. Near-optimality here concerns the one-entry accretivity repair, not the sharp rational transfer factor.

These verdicts on accretivity and $q$ are unchanged by any common time scaling. In the last pole formula use the actual scaled $D_{11}$.

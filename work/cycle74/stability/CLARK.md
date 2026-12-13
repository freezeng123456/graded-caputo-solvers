# Boundary poles from positive sites

For an even number $k$ of distinct positive real sites $x_j$, define
$$
 Q(w)=\prod_j(w+x_j),\qquad B(w)=Q(-w)/Q(w),\qquad D(w)=1+B(w).
$$
For $\Re w\ge0$, $|B(w)|\le1$. The zeros of $Q(w)+Q(-w)$ are exactly $s_i=\pm i y_i$, where $y_i>0$ solve
$$
 \sum_j\arctan(y_i/x_j)=(i-1/2)\pi,\qquad 1\le i\le k/2.
$$
Indeed the sum is strictly increasing from zero to $k\pi/2$. The equation is equivalent to $\Re Q(iy_i)=0$, and conjugate pairs exhaust degree $k$. In formulas summing over poles, both members are included. The positive real derivative at either boundary pole is
$$
 T_i=D'(s_i)=\sum_j\frac{2x_j}{x_j^2+y_i^2}.
$$

## Error and conditioning

Write $h_t(\lambda)=1/(\lambda+t)$, $\Re t\ge0$. The interpolant in the span of $h_{s_i}$ at the real sites satisfies
$$
 I h_t(\lambda)=h_t(\lambda)\left(1-\frac{B(\lambda)D(t)}{D(\lambda)}\right)
 =\sum_i\frac{c_i(t)}{\lambda+s_i},\qquad
 c_i(t)=\frac{D(t)}{T_i(t-s_i)}.
$$
The first formula interpolates, decays at infinity and cancels the apparent pole at $-t$ by $B(-t)B(t)=1$. The second comes from taking residues at $-s_i$ where $D'(-s_i)=T_i$. Exceptional parameters follow by continuity. At $t=s_i$ the coefficient vector is a coordinate vector. For the constant function take the limit of $t h_t$, obtaining $c_i(1_{\rm const})=2/T_i$. Distinct sites give uniqueness by counting numerator roots.

Let $\rho\ge\sup_{[\ell,u]}|B|$ be strictly below one. Then the relative interpolation error is bounded by $2\rho/(1-\rho)$. A uniform bound on each coefficient against its own snapshot is
$$
 \boxed{\quad |c_i(t)|\,\frac{|\lambda+t|}{|\lambda+s_i|}
 \le M_i=1+\frac4{T_i r_i},\qquad
 r_i=\sqrt{\ell_*^2+y_i^2},\quad
 \ell_*=\min(\ell,\min_j x_j),\quad \lambda\ge\ell .\quad}
$$
To prove it, put $a=2/(2+T_i r_i)$. For $|t-s_i|\le a r_i$, telescope the factors of $B(t)-B(s_i)$, each bounded by one on the closed right half-plane. The $j$th factor difference has modulus $2x_j|t-s_i|/(|t+x_j||s_i+x_j|)$. Since $|t+x_j|\ge(1-a)|s_i+x_j|$, this gives $|c_i(t)|\le1/(1-a)$. Farther away $|D(t)|\le2$ gives $|c_i(t)|\le2/(a r_i T_i)=1/(1-a)$. Finally $|\lambda+t|\le|\lambda+s_i|+|t-s_i|$ gives the stated bound. It covers $\lambda=\ell$ and the constant by scaling and a limit.

If $q$ is the maximum adjacent ratio after sorting the sites, $M_i\le1+2(\sqrt q+1/\sqrt q)$. In fact $T_i y_i=\sum_j\sin(2\arctan(y_i/x_j))$. Inside the range the nearest site in log scale supplies at least $2\sqrt q/(1+q)$. Below the range use $\sin b\ge2b/\pi$ for $0\le b\le\pi/2$ and the phase sum to get at least two. Above the range use the reflected angles and even $k$. Thus bounded log spacing avoids the [independent-defect obstruction for positive solves](OBSTRUCTION.md).

## All orders without a variation penalty

For $f(\lambda)=(\lambda^\alpha+z)^{-1}$, $0\le\alpha\le1$, $\Re z\ge0$, the [real Schur flow](../skeptic/SCHUR.md) removes the extra factor in the rotated measure estimate. First let $I_R$ denote interpolation at the same sites with poles $-x_j$. Then $I f=(I_R f)/D$, since $D(x_j)=1$ and division changes the denominator from $Q$ to $Q(w)+Q(-w)$ without changing the numerator. The paired real-site theorem gives
$$
 \frac{|f-I f|}{|f|}\le
 \frac{|B|+|1-I_R f/f|}{|1+B|}
 \le\frac{2\rho}{1-\rho}.
$$

For the coefficient bound we need the following generalization of that flow. Suppose $m(t)=m_\infty-\sum_j b_j/(t+x_j)$ with arbitrary real coefficients. For fixed $\lambda>0$ put $q(x)=x^\alpha$. The function
$$
 H_m(z)=m_\infty-\sum_j b_j
 \frac{q(\lambda)-q(x_j)}{\lambda-x_j}\frac{1}{q(x_j)+z}
$$
has supremum on the closed right half-plane at most the supremum of $|m|$ there. Indeed at $\alpha=1$ this is $m$. The derivative identity in the [flow proof](../skeptic/SCHUR.md) holds term by term with the same $Q=q(\lambda)$, and its scaling term vanishes on the constant. Tangency and the Schur-kernel sign proof need only real symmetry, analyticity and the boundary maximum. Infinity stays constant. If the maximum is zero, every time derivative of $|H_m|^2$ at that instant is zero. Coincident sites $\lambda=x_j$ follow by continuity using the derivative of $q$. Order zero follows by a limit. Complex coefficients can be used inside a real-symmetric combination, since the flow acts linearly with the real coefficients of that combination.

For one pair $s=iy$ and $-s$, write $c_s(t)=\sum_j a_j/(t+x_j)$ by partial fractions. This is proper since $D(t)$ cancels $t-s$ in the denominator and $D$ is bounded at infinity. Then $c_s(f)=\sum_j a_j f(x_j)$ by uniqueness of the linear map from the interpolated values. The opposite pole uses $\bar a_j$. At fixed $\lambda$ form
$$
 m_{\pm}(t)=\frac{(\lambda+t)c_{\pm s}(t)}{|\lambda+s|},\qquad
 m_\theta(t)=\tfrac12(e^{i\theta}m_+(t)+e^{-i\theta}m_-(t)).
$$
Each $m_\theta$ has real constant and real partial-fraction coefficients. Its supremum is at most $M_i$ by the kernel estimate. Substituting $(\lambda+t)/(t+x_j)=1+(\lambda-x_j)/(t+x_j)$ into the generalized flow gives
$$
 H_{m_\theta}(z)=
 \frac{e^{i\theta}c_s(f)+e^{-i\theta}c_{-s}(f)}
 {2|\lambda+s| f(\lambda)} .
$$
Maximizing over the phase aligns the two output scalars and proves
$$
 \boxed{\quad |c_s(f)|+|c_{-s}(f)|\le
 2M_i |\lambda+s|\,|f(\lambda)| .\quad}
$$
This is a sum bound on a conjugate pole pair. The two coefficients themselves need not be conjugates for complex $z$. For Hermitian $A$, $\|h_s(A)Bc\|=\|h_{-s}(A)Bc\|$ for every direction $c$. The spectral theorem therefore gives
$$
 \sum_{v\in\{s,-s\}}|c_v(f)|\,\|h_v(A)Bc\|
 \le2M_i\|f(A)Bc\|.
$$

As an independent, looser check, the [rotated integral bound](../theory/HALF_PLANE.md) gives a factor two on the scalar and pair estimates by integrating the kernel inequality in absolute value.

## Directional checks

For any fixed nonzero scales $a_i$ set $Y_i=a_i h_{s_i}(A)B$, $G_{ji}=a_i/(x_j+s_i)$. The proposed real residue blocks $W_j$ can be fitted to the real and imaginary parts of the $k/2$ upper-half-plane equations $Y_i\simeq\sum_j W_jG_{ji}$. For real inputs and real blocks, conjugation supplies the other equations. If
$$
 \|(Y_i-\sum_j W_j G_{ji})c\|\le e_i\|Y_i c\|
$$
for all complex source directions $c$, then the proposed action $\sum_j W_j f(x_j)$ has a relative error at most
$$
 \frac{2\rho}{1-\rho}+2\sum_{i=1}^{k/2}M_i e_i
$$
before query arithmetic. This follows by substitution of the exact coefficients $c_i(f)/a_i$. The conjugate equations have the same bounds, since the directions include $\bar c$. For online assembly, $|f(x_j)|/|f(\lambda)|\le\max(1,\lambda/x_j)$ by monotonicity of $|x^\alpha+z|$ and of $x/|x^\alpha+z|$. Thus comparison with snapshot $i$ costs at most $|a_i|\max(1/\sqrt{\ell^2+y_i^2},u/(x_j\sqrt{u^2+y_i^2}))$ in the ratio $|f(x_j)|\,\|Y_i c\|/\|f(A)Bc\|$ for sites in the spectral range.

## Verified pole interface

Call [poles(s,l=17)](clark.py) with a binary64 vector of positive sites. It returns arrays of length $k/2$ in increasing root order. The stored value `y` differs from the exact positive root by at most `dy` in absolute value. Each `amp` is an upper bound for $M_i$ for one member of the corresponding pair.

The floating-point phase iteration and local Newton step only propose roots. Multiply the dyadic factors $x_j+i t$ in integer arithmetic after clearing their common power-of-two denominator. A root is accepted only for exact zero real part or opposite signs at adjacent finite positive binary64 endpoints. Disjoint ordered intervals prove completeness by the degree count. For a common denominator $d$, write the bracket as $[a,b]/d$, the sites as $X_j/d$ and the lower endpoint as $L/d$. With $R=\lfloor 2^g\sqrt{L^2+a^2}\rfloor$, the integer
$$
 n=\sum_j \left\lfloor 2X_jR/(X_j^2+b^2)\right\rfloor
$$
gives $T_i r_i\ge n/2^g$. Integer comparison verifies upward conversion of $(b-a)/d$ and $1+4\cdot2^g/n$. The code refuses unresolved signs, zero lower bounds and nonfinite outputs. Its work is quadratic in the number of sites at a fixed number of phase iterations, plus the bit cost of multiplying the exact factors.

Use the same computational scale $a_i$ for the proposed and exact resolvents, even if chosen from $\hat y_i$. For any $x\ge\ell$,
$$
 \frac{|a_i/(x+i y_i)-a_i/(x+i\hat y_i)|}{|a_i/(x+i\hat y_i)|}
 \le \frac{\mathrm{dy}_i}{\sqrt{\ell^2+\max(0,\hat y_i-\mathrm{dy}_i)^2}} .
$$
The same comparison holds in norm against the exact response at the proposed shift. Apply it both to the shifted solve and to the dense system coefficients, with downward rounding of the lower denominator. For sites below $\ell$ use $\ell_*$ in this last estimate. The pole routine does not check the sparse equations, fitted residues, source basis or query arithmetic.

At even $k$, the dictionary costs $k/2$ complex factorizations with the two real loads, compared with $k$ real factorizations for a sequential real filter construction. The degree requirement differs because of the factor $2/(1-\rho)$. Complex arithmetic, verification and dense fitting require separate timing to determine which setup wins.

[Independent phase checks](check_poles.py) used 240-bit Arb arithmetic on seven site sets, including near-coincident sites and large internal gaps. [All 107 positive roots](arb.csv) passed the phase bracket and amplification checks. The scalar sample ratios are diagnostics. Their proof is the uniform estimate above.

A separate [380-bit partial-fraction check](check_pair.py) evaluated the fractional coefficients directly from the residues of $c_s(t)$ at $-x_j$. Across six orders, five shifts, three spectral points and two grids, all 2,970 paired checks passed. The [largest sampled ratio](pair.csv) was below 0.468 for the pair estimate. The scalar test used the pointwise denominator $|1+B(\lambda)|$, with equality attained for the inverse at zero shift and the constant at infinity. Its regression threshold admits $10^{-65}$ excess for interval width.

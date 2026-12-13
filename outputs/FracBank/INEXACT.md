# Certifying inexact shifted solves for a family of fractional resolvents

Let $A$ be real symmetric positive definite with spectrum in $[\ell,u]\subset(0,\infty)$, let $b\ne0$ and let
$$
 f(x)=f_{\alpha,q}(x)=\frac1{q+x^\alpha},\qquad 0\le\alpha\le1,\quad q\ge0 .
$$
Use the Euclidean norm. A single residual calculation can certify all orders and all $q$.

* **Already have the independent solves?** For $v_j\approx(A+s_j I)^{-1}b$, compute the Gram matrix of the actual residuals once. Equations (2) and (9) give a uniform certificate. Section 5 gives sharper per-query bounds that also use only small matrices.
* **Free to change the right sides?** The recurrence (1) uses one solve per pole and the same interpolation rule. Its error is controlled by the sum of local defects with factors at most two. The right sides depend on previous solves, so the shifts become sequential. Every computed spatial vector is still shared across the entire parameter family.
* **Which relative error?** The dimensionless weighted error and the Euclidean relative error differ. Section 4 gives a computable denominator for the latter. Section 6 separates coefficient and assembly errors.

## 1. A recurrence and its uniform certificate

Take distinct $s_j>0$, $1\le j\le n$, in any order. Write
$$
 \beta_j(x)=\frac{x-s_j}{x+s_j},\quad
 B_{a:b}(x)=\prod_{i=a}^b\beta_i(x),\quad
 \rho_j=\max_{\ell\le x\le u}|B_{j:n}(x)|,\quad \rho=\rho_1 .
$$
Empty products are one. Use any certified upper bounds on the maxima. For $j>1$ the trivial bound $\rho_j\le1$ suffices. Put
$$
 \phi_j(x)=\frac{B_{1:j-1}(x)}{x+s_j},\qquad
 r(x)=\sum_{j=1}^n a_j\phi_j(x),\qquad r(s_i)=f(s_i).
$$
The interpolation matrix is lower triangular with nonzero diagonal. The functions span the rational functions with denominator $\prod_i(x+s_i)$ and numerator degree at most $n-1$.

Given any stored vectors $w_j$, define the actual defects by
$$
 \begin{aligned}
 d_1&=b-(A+s_1 I)w_1,\\
 d_j&=(A-s_{j-1}I)w_{j-1}-(A+s_j I)w_j,\qquad j\ge2 .               \tag{1}
 \end{aligned}
$$
The sequential algorithm approximately zeros these defects by solving one shifted system at a time. With exact solves $w_j=\phi_j(A)b$. In finite precision recompute (1) from the stored vectors, including any error in forming each right side. The forward factor $(A-s_j I)(A+s_j I)^{-1}$ has norm at most one. For instance $\|(A-s_j I)w_j\|\le\|b\|+\sum_{k\le j}\|d_k\|$, by induction. If the solver updates its next right side by subtracting $2s_j w_j$ from the previous right side, (1) still applies, including the discrepancy in that update.

**Theorem.** Put $y=f(A)b$, $\widetilde y=\sum a_jw_j$ with exact scalar coefficients and exact assembly, and
$$
 \eta=\sum_{j=1}^n(1+\rho_j)\|d_j\| .
$$
Then simultaneously for every $\alpha,q$,
$$
 \boxed{\quad
 \frac{\|f(A)^{-1}(y-\widetilde y)\|}{\|b\|}
 \ \le\ \rho+\frac{\eta}{\|b\|},
 \qquad
 \|y-\widetilde y\|
 \ \le\ \rho\|y\|+\sum_{j=1}^n(1+\rho_j)\|f(A)d_j\|
 \ \le\ \rho\|y\|+f(\ell)\eta .
 \quad}                                                              \tag{2}
$$
For a weighted target $\tau>\rho$ it suffices to keep each actual defect below $(\tau-\rho)\|b\|/(2n)$. Unequal budgets with the same weighted sum work as well. This criterion has no dependence on the separation of neighboring poles.

## 2. Transfer of a local defect

It suffices to prove the identities on $k_t(x)=1/(x+t)$ for $t\ge0$ and on the constant function. For $0<\alpha<1$ the positive Stieltjes representation is
$$
 f(x)=\int_0^\infty k_t(x)\,d\mu(t),\qquad
 \frac{d\mu}{dt}=\frac{\sin(\pi\alpha)}{\pi}
 \frac{t^\alpha}{q^2+2qt^\alpha\cos(\pi\alpha)+t^{2\alpha}} .
$$
This follows by applying the Cauchy formula on the slit plane to $(q+z^\alpha)^{-1}$ on the principal branch. The negative imaginary part of its upper boundary value at $-t$, divided by $\pi$, is the displayed density. The outer arc vanishes by $O(|z|^{-\alpha})$ decay and the inner arc is $O(|z|^{1-\alpha})$ even at $q=0$. For $\alpha=1$ use a unit atom at $q$. For $\alpha=0$ use the constant $1/(1+q)$, or the limit of $t k_t/(1+q)$ as $t\to\infty$.

The elementary identity
$$
 1-\beta_j(t)\beta_j(x)=
       \frac{2s_j(x+t)}{(t+s_j)(x+s_j)}
$$
telescopes, giving the coefficients and exact interpolant for a single kernel,
$$
 a_j(t)=\frac{2s_j}{t+s_j}B_{1:j-1}(t),\qquad
 r_t(x)=\sum_j a_j(t)\phi_j(x)
       =\frac{1-B_{1:n}(t)B_{1:n}(x)}{x+t}.                            \tag{3}
$$
Indeed $r_t(s_i)=k_t(s_i)$. Integrate the coefficients for $0<\alpha\le1$, and use $a_j=2s_j/(1+q)$ at $\alpha=0$. This proves both
$$
 |f(x)-r(x)|\le\rho f(x)\quad(\ell\le x\le u),
 \qquad |a_j|\le 2s_j f(s_j).                                         \tag{4}
$$
The second inequality prevents coefficient growth from clustering in this basis. It does not certify the accuracy of a floating-point triangular solve for those coefficients.

At a scalar spectral value $x$, write (1) in the eigenbasis and suppress component indices. Repeated substitution gives
$$
 w_j=\phi_j(x)b-\sum_{k\le j}\frac{B_{k:j-1}(x)}{x+s_j}d_k .
$$
The multiplier of $d_k$ in $r_t(A)b-\sum_j a_j(t)w_j$ is therefore
$$
 H_k(t,x)=\sum_{j=k}^n a_j(t)\frac{B_{k:j-1}(x)}{x+s_j}
 = B_{1:k-1}(t)\frac{1-B_{k:n}(t)B_{k:n}(x)}{x+t}.                    \tag{5}
$$
The last identity applies (3) to the tail beginning at $k$. Every factor in the product at $t\ge0$ has modulus at most one. Hence $|H_k(t,x)|\le(1+\rho_k)k_t(x)$. Positive integration, or the constant limit, proves $|H_k(f,x)|\le(1+\rho_k)f(x)$. The spectral theorem and (4) now give (2). No independence or sign assumption on the defects is used.

**Related constructions.** The factors in $\phi_j$ are the continuous half-plane rational basis of Takenaka–Malmquist type, up to normalization. For background see [Heuberger, de Hoog, Van den Hof and Wahlberg](https://publications.pvandenhof.nl/Paperfiles/SIAM2003.pdf). Uniform rational Krylov approximation for fractional diffusion and computable pole certificates are studied by [Danczul, Hofreither and Schöberl](https://arxiv.org/abs/2103.13068). For inexact shifted systems in low-rank ADI and rational Krylov methods for Lyapunov equations see [Kürschner and Freitag](https://arxiv.org/abs/1809.06903). Equations (3)–(5) derive the transfer bound directly for this interpolation rule.

## 3. Using a bank of independent solves without further spatial solves

Suppose the stored vectors instead satisfy
$$
 V=[v_1,\ldots,v_n],\qquad D=[e_1,\ldots,e_n],\qquad
 e_i=b-(A+s_i I)v_i,\qquad G=D^\top D .
$$
Write $r(x)=\sum_i c_i/(x+s_i)$. To bound the error of $Vc$, expand each basis function into partial fractions,
$$
 \phi_j(x)=\sum_i\frac{T_{ij}}{x+s_i},\qquad
 T_{ij}=\lim_{x\to-s_i}(x+s_i)\phi_j(x),\qquad T_{ij}=0\quad(i>j).
                                                                         \tag{6}
$$
This small triangular matrix is independent of the parameters. Explicitly,
$$
 T_{jj}=\prod_{k<j}\frac{s_j+s_k}{s_j-s_k},\qquad
 T_{ij}=\frac{2s_i}{s_i-s_j}
    \prod_{\substack{k<j\\k\ne i}}\frac{s_i+s_k}{s_i-s_k}\quad(i<j).
$$
Each column $T_j$ sums to one by the limit of $x\phi_j(x)$ at infinity. The two coefficient vectors obey $c=Ta$. Formally set $w_j=VT_j$, $T_0=0$ and $g_j=T_j-T_{j-1}$. Then
$$
 \widetilde y=Vc=\sum_j a_jw_j,\qquad d_j=Dg_j .                        \tag{7}
$$
To see the defect identity, use $Av_i=b-s_iv_i-e_i$. The $b$ terms cancel in (1) by the column sums. The coefficients of $v_i$ vanish by the residues of
$$
 (x+s_j)\phi_j(x)=(x-s_{j-1})\phi_{j-1}(x)
 \quad(j\ge2).                                                        \tag{8}
$$
The remaining terms are $D(T_j-T_{j-1})$, also valid at $j=1$.

Consequently the all-parameter quantity needed in (2) is
$$
 \boxed{\qquad
 \eta=\sum_{j=1}^n(1+\rho_j)\sqrt{g_j^\top G g_j}.
 \qquad}                                                              \tag{9}
$$
The transformed spatial vectors need never be assembled. Compute $G$ once with $O(Nn^2)$ work for $N$ spatial unknowns, then (9) with $O(n^3)$ small-matrix work. Alternatively evaluate the norms of $Dg_j$ directly in blocks. Trying several pole permutations affects the certificate but leaves $Vc$ unchanged in exact arithmetic. Take the least certified bound. The formulas with partial fractions require distinct poles. The sequential recursion and (3)–(5) themselves allow repeated poles with the corresponding confluent rational interpolation.

**Cancellation and its limits.** If every $e_i=e$ then $d_1=e$ and $d_j=0$ for $j>1$. The full defect term is bounded by $(1+\rho)\|e\|$ even when the individual partial-fraction coefficients are large. For general errors no bound uniform in pole separation can depend only on their separate norms. Take $A=[1]$, $b=1$, $s_1=1$, $s_2=1+\epsilon$, $\epsilon>0$, and $f(x)=1/x$. Equation (3) gives
$$
 c_1=-c_2=2(2+\epsilon)/\epsilon .
$$
With $e_1=\tau$, $e_2=-\tau$, the exact interpolant is correct at 1 and the computed error is $\tau(4+\epsilon)/\epsilon$ for $\tau>0$. The amplification is real. If (9) is too large, a different scalar evaluation of the same $Vc$ cannot in general repair the vectors. Remedies include re-solving selected systems, using the recurrence (1), or switching to a smaller well-separated subset and recertifying its approximation error.

## 4. A relative Euclidean bound with a measured denominator

Suppose a computed output $\widehat y$ satisfies
$$
 \|y-\widehat y\|\le\rho\|y\|+E
$$
with, for instance, $E=f(\ell)\eta$ plus assembly errors. Then
$$
 L_y=\max\left\{f(u)\|b\|,\ \frac{\|\widehat y\|-E}{1+\rho}\right\}
 \ \le\ \|y\|,\qquad
 \boxed{\quad \frac{\|y-\widehat y\|}{\|y\|}\le\rho+E/L_y .\quad}     \tag{10}
$$
The second lower bound follows from the triangle inequality. This can be much sharper than multiplying the solve contribution by the worst-case ratio $f(\ell)/f(u)$, which is at most $u/\ell$ for the entire family. For a uniform Euclidean guarantee using only (2), it suffices that $\rho+(u/\ell)\eta/\|b\|$ meet the target.

If $b^\top A b$ is available, another lower bound for $L_y$ is $\|b\| f(b^\top A b/\|b\|^2)$. Indeed $f^2$ is convex by the positive kernel representation and positivity of $f$, so Jensen's inequality applies to the spectral weights of $b$. One may also bound $\|f(A)d_j\|^2$ using the chord of $f^2$ over $[\ell,u]$ and the moments $\|d_j\|^2,d_j^\top A d_j$ if already available. For a bank of query coefficients the output norm before assembly follows from $V^\top V$ or $W^\top W$, with suitable rounding enclosures.

## 5. An optional per-query certificate for the independent vectors

For a particular coefficient vector $c$ the solve contribution is exactly
$$
 e_{\rm sol}=\sum_i c_i(A+s_i I)^{-1}e_i.
$$
The triangle estimate $\sum_i |c_i|\|e_i\|/(\ell+s_i)$ is cheap. The following two bounds can capture cancellation even if (9) is large. Write $h_i(x)=c_i/(x+s_i)$, $F(x)=Dh(x)$, and $\|z\|_G=\sqrt{z^\top G z}$.

**Total variation bound.** The spectral theorem gives
$$
 e_{\rm sol}
 =\tfrac12(F(\ell)+F(u))
 +\tfrac12\int_\ell^u {\rm sign}(A-xI) F'(x)\,dx .
$$
In an eigenvector of eigenvalue $\xi$ the integral uses the scalar sign of $\xi-x$ and the identity is the fundamental theorem of calculus. Thus
$$
 \|e_{\rm sol}\|\le
 \tfrac12\|h(\ell)+h(u)\|_G+
 \tfrac12\int_\ell^u \|h'(x)\|_G\,dx .                               \tag{11}
$$
Before numerical enclosure this is never larger than the triangle estimate, by applying the triangle inequality to each term and integrating $|c_i|/(x+s_i)^2$. A rigorous upper sum can use a midpoint $m$ in a cell $[a,b']$ and
$$
 \sup_{x\in[a,b']}\|h'(x)\|_G\le
 \|h'(m)\|_G+\sum_i |c_i|\|e_i\|
       \max_{z\in\{a,b'\}}|(z+s_i)^{-2}-(m+s_i)^{-2}| .
$$
Refine cells if this is too conservative.

**One quadratic form without quadrature.** For any $0<\gamma<2(\ell+\min_i s_i)$,
$$
 \boxed{\qquad
 \|e_{\rm sol}\|^2 \le \frac1{\gamma}
 \sum_{i,j}\frac{c_i c_j G_{ij}}{2\ell+s_i+s_j-\gamma}.
 \qquad}                                                             \tag{12}
$$
Use the Laplace representation of the resolvent and $\|\exp(-tA)\|\le e^{-\ell t}$. This bounds the norm by $\int_0^\infty e^{-\ell t}\|\sum_i c_i e^{-s_i t}e_i\|dt$. Cauchy–Schwarz, splitting off $e^{-\gamma t/2}$, gives (12) after integrating each exponential. Fix one $\gamma$ or try several and retain the smallest verified bound. The right side costs $O(n^2)$ per parameter and is nonnegative in exact arithmetic. Either (11) or the square root of (12) may replace $f(\ell)\eta$ in (10).

## 6. Verification details

* For the scalar coefficients one option is the lower triangular solve at the $s_i$ using interval arithmetic or extra precision with verified residual correction. Near-coincident nodes can require extra digits even in the bounded basis. Another option is to integrate (3) with certified tails. At $\alpha=0$ the exact output is simply $b/(1+q)$ and can bypass the bank. At $\alpha=1$ use (3) directly.
* Given rigorous coefficient errors $|\widehat a_j-a_j|\le\epsilon_j$, add $\sum_j\epsilon_j\|w_j\|$ and a bound on vector summation error to $E$ in (10). Use $c_i,v_i$ for independent vectors. The weighted bound in (2) needs these additional absolute errors multiplied by $1/f(u)$ before division by $\|b\|$.
* A more cancellation-aware route with approximate partial fractions $\widehat c$ is to certify the scalar relative error of $\widehat r=\sum_i\widehat c_i/(x+s_i)$ itself, for instance by adding $\max_{[\ell,u]}|\widehat r-r|/f$ to $\rho$. Apply (11) or (12) to $\widehat c$ and add only the assembly error. This route needs a verified scalar bound on the entire spectral interval.
* Recompute the true residuals of the stored vectors against the intended matrix. For an outward certificate use directed rounding, verified norm bounds or explicit residual error budgets. For instance if each residual column is known within $\delta_i$ in norm, evaluating $\|\widehat Dg\|+\sum_i \delta_i|g_i|$ suffices for a fixed exact $g$. Enclose $g$ as well if computed approximately. Large transformed coefficients can make a rounded Gram matrix inaccurate. Forming combinations of the residuals before taking norms can avoid a loss of precision in that case.
* The estimates cover errors of the shifted solves and rational approximation for the specified SPD matrix. Spatial discretization error, uncertainty in its spectral bounds and changes of the input vector require their own estimates.

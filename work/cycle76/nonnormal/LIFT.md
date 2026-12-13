# Nonnormal time operators and the C75 budget

Fix an accepted spatial table, $0\le a\le1$, exact source chart $L$, and arbitrary temporal vectors $b_j$ in that chart. Let $G\succ0$ define the time norm. If $GD+D^*G\succeq0$, then
$$
 Y=(A^a\otimes I+I\otimes D)^{-1}(L\otimes I)b,\qquad
 \widehat Y=\sum_i [W_i\otimes(x_i^a I+D)^{-1}]\,b
$$
satisfy $\|Y-\widehat Y\|_{I\otimes G}\le\varepsilon\|Y\|_{I\otimes G}$ with **exactly** the C75 pre-assembly budget (ideal, source, steps, updates and fit). All temporal solves, order powers, source transformations and assembly here are exact. Floating-point evaluation needs its own charges.

## Analytic relative error

Use $f_t(z)=(t^a+z)^{-1}$ and $\Re z\ge0$. The [grouped proof](../../cycle75/skeptic/GROUPED.md) and [coordinate checks](../../../outputs/FracComplex/ARITHMETIC.md) yield a spatial matrix $E(z)$ satisfying
$$
 f_A(z)L-\sum_i f_{x_i}(z)W_i=E(z)f_A(z)L,
 \qquad \sup_{\Re z\ge0}\|E(z)\|_2\le\varepsilon.
$$
Indeed, the ideal term is $I-(I_k f)(A)f_A^{-1}$. Every other defect has the form $H(A,z)e\,e_j^*$, with a fixed spatial error column $e$ and $|H(\lambda,z)|\le C|f_t(z)|$. Use $t=\ell$ for the rounded source, steps and updates, with $C=1+\rho,B_i+R_i,1+R_i$ respectively. Use $t=\max(x_i,s_i)$ and $C=1$ for the fit.

Choose a fixed dual row $d^*L=e_j^*$ with either $\|d^* A/\ell\|\le1/s_{0,j}$ or $\|d\|\le1/s_{\infty,j}$. Orthogonal projection off the other columns gives such rows from the two measured distances. Select the alternative attaining $\sigma_j(t)=\max(s_{0,j},(t/h)s_{\infty,j})$. Since $|f_t/f_\lambda|\le\min(\lambda/\ell,h/t)$, the contribution
$$
 E_{e,j}(z)=H(A,z)e\,d^*(A^a+zI)
$$
has norm at most $C\|e\|/\sigma_j(t)$. Summing gives the stated budget. All entries of $E$ are proper rational with poles only at $-x_i^a$, at most simple even for repeated **spatial** poles. Scalar order contraction was used before building $E$. No matrix order contraction or arbitrary relative-inequality lifting is assumed.

For charging subsequent temporal errors the same dual gives
$\|(t^a I+D)^{-1} b_j\|_G\le\|Y\|_{I\otimes G}/\sigma_j(t)$
by lifting the row $f_t(z)d^*(A^a+zI)$.

## Lifting, including a general time pencil

Replace $D+yI$ by $K+yM$ throughout the time equations, including each spatial eigenmode. Require $K+M$ invertible and $T=(K+M)^{-1}(K-M)$ contractive in $G$. Given invertibility, the contraction condition $TG^{-1}T^*\preceq G^{-1}$ is equivalent to
$$
 KG^{-1}M^*+MG^{-1}K^*\succeq0.
$$
This permits singular $M$. With $\phi(w)=(1+w)/(1-w)$, each inverse equals $2[(1+y)I+(1-y)T]^{-1}(K+M)^{-1}$. Its scalar multiplier is $2/(1-w)$ times $(y+\phi(w))^{-1}$. The common factor cancels in the relative identity, which extends across $w=1$. Thus $Y-\widehat Y=(E\circ\phi)(T)Y$. The dual-row estimate likewise controls $\|(K+t^a M)^{-1}b_j\|_G$.

For completeness, in an orthonormal time basis put $X=r e^{-i\theta}T$, $0<r<1$. The kernel
$$
 P=(I-X^*)^{-1}(I-X^*X)(I-X)^{-1}
 =I+\sum_{m\ge1}(X^m+(X^*)^m)
$$
is positive and averages to $I$. For any matrix rational $F$ analytic on the closed disk, $F(rT)$ is the circle average of $F(e^{i\theta})\otimes P$. This is a compression of multiplication by $F$ through the isometry $v\mapsto(I\otimes P^{1/2})v$. Letting $r\uparrow1$ proves the required matrix von Neumann bound.

For variable steps let $S$ be the causal lower shift, $H=\operatorname{diag}(\tau_n)>0$, $K=H^{-1}(I-S)$ and $M=\theta I+(1-\theta)S$, $1/2\le\theta\le1$. Then $G=M^*HM$ works, since for $D=M^{-1}K$
$$
 2\Re\langle v,Dv\rangle_G=|v_N|^2+(2\theta-1)\sum_n|v_n-v_{n-1}|^2,\qquad v_0=0.
$$
Backward Euler gets $G=H$. Converting to unweighted norm may cost $\sqrt{\kappa_2(G)}$.

## Necessity and a controlled relaxation

With one paired site $s$, order one and $\lambda\ne s$, the exact relative error operator is
$((\lambda-s)/(\lambda+s))(D-sI)(D+sI)^{-1}$. Keeping its sharp scalar allowance for all data is equivalent to accretivity by expanding $\|(D\pm sI)v\|_G^2$.

Positive distinct eigenvalues alone fail even at the target tolerance. Use the exact paired interpolant with $x_j=s_j=17+j/16$, $j=0,1,2,3$, on $[17,18]$. Every factor has modulus at most $1/35$, so $\rho\le35^{-4}<7.5\,10^{-7}$. At order one and $\lambda=18$ choose $G=I$, $D=\left(\begin{smallmatrix}1&128\\0&17\end{smallmatrix}\right)$ and $b=(128,35)^T$, giving $Y=e_2$. Write $P(u)=\prod_j(u-x_j)/(u+x_j)$. Since $P(17)=0$, the relative error is
$$
 \|P(18)P(D)e_2\|=8P(18)P(1)=2381357888/1082271968220465>2.2\,10^{-6}.
$$
This example uses hand-picked sites outside the frozen generator. More generally, the off-diagonal divided difference can be scaled arbitrarily for any nonconstant relative transfer on a pure spatial mode.

If $D+\delta I$ is accretive, $0\le\delta<\ell^a$, inflate $\varepsilon$ once by
$$
 \prod_{p\in\{x_i^a\}_{\rm distinct}}\frac{p+\delta}{p-\delta}.
$$
Indeed $E(z)\prod_p(z+p)/(z-p)$ is analytic and bounded by $\varepsilon$ on the closed left half-plane by boundary modulus and the maximum principle applied to scalar projections. Undo the product on $-\delta\le\Re z\le0$ and lift $E(z-\delta)$ for $D+\delta I$. This can be vacuous. For all orders in the C75 range $\delta<1$ suffices, while $\delta=1$ already allows the singular case $a=0,D=-I$.

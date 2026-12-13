# Sharp scalar remainder on the closed right half-plane

Let $x>0$, let $s_j>0$ be distinct, $P(y)=\prod_j(y-s_j)/(y+s_j)$ and let $I$ interpolate at those sites in the span of $1/(x+s_j)$. For $f(y)=1/(y^a+z)$, $0\le a\le1$, $\Re z\ge0$,
$$
 |1-If(x)/f(x)|\le |P(x)|.
$$
This is sharp even at finite shifts when $a=1$ and $\Re z=0$. This bound concerns the ideal interpolant. Use separate bounds, for example the rotated measure of total variation at most $2|f(x)|$ after kernel weighting, for numerical defects.

## A scalar flow

Suppose $x$ differs from every site, the other cases being exact. Write $c_j=1/P'(s_j)$, so the cardinal functions are $P(x)c_j/(x-s_j)$ and $1-I1=P$. For $q(y)=y^a$, define the normalized relative remainder
$$
 H(z)=\frac{1-If(x)/f(x)}{P(x)}
 =1-\sum_j c_j\frac{q(x)-q(s_j)}{x-s_j}\frac1{q(s_j)+z}.
$$
This is real rational, analytic on the closed right half-plane including infinity, with $H(\infty)=1$. At $a=1$, $H=P(z)$ by partial fractions. At $a=0$, $H=1$.

Set $a=e^{-\tau}$, starting at $\tau=0$. The velocity of each positive value of $q$ is
$$
 \partial_\tau q=-q\log q=\int_0^\infty\left(\frac{q}{q+t}-\frac{q}{1+t}\right)dt.
$$
For the perturbation $\dot q=q/(q+t)$, write $Q=q(x)$. Direct differentiation gives
$$
 L_t H(z)=-\frac{z}{t-z}H'(z)
 +\frac{t(Q+z)}{(Q+t)(t-z)^2}(H(t)-H(z)).
$$
Indeed the divided difference changes by the factor $t/((Q+t)(q(s_j)+t))$ per unit perturbation. The sum with denominators $(q(s_j)+t)(q(s_j)+z)$ is $(H(t)-H(z))/(t-z)$. For $\dot q=q$, the derivative is $-zH'(z)$ by scaling. Hence
$$
 \partial_\tau H(z)=\int_0^\infty [L_tH(z)+zH'(z)/(1+t)]\,dt.
$$
The combined integrand is absolutely integrable by the original velocity formula and finite differentiation. Only imaginary $z$ will be needed.

Let $M(\tau)=\max_{\omega\in\mathbb R\cup\{\infty\}}|H(i\omega)|$. The maximum principle gives $|H|\le M$ on the full right half-plane. At a maximizing point the scaling derivative $-zH'$ has zero radial component. At infinity $H$ is fixed. At zero the radial component of $L_tH$ is nonpositive since $L_tH(0)=Q(H(t)-H(0))/((Q+t)t)$. For a positive frequency we prove this sign below, and negative ones follow by conjugation. Thus each maximizing point has nonpositive $\tau$ derivative of the modulus. On every finite time interval, the boundary compactified by infinity and the time derivatives of $|H|^2$ are continuous. Taking maximizers at $\tau+\epsilon$ and passing to a convergent subsequence shows the upper right derivative of $M^2$ is nonpositive. Equivalently $M^2$ is locally Lipschitz with nonpositive derivative almost everywhere. Since $M(0)=1$, the claim follows.

## Sign at an imaginary maximizer

Set $F(w)=H(\omega w)/M$, $h=F(i)$, $r=t/\omega>0$, $b=F(r)$, and $p=Q/\omega$. Then $|h|=1$, $b$ is real with $|b|<1$ unless $F$ is constant, and $d=-F'(i)/h$ is real by tangency. A constant is immediate. The radial component of $\omega L_tH(i\omega)/M$ times $1+r^2$ is
$$
 -d+\frac{p D_\infty+r D_0}{p+r},
 \quad D_\infty=\frac{r}{1+r^2}\Re[(r+i)^2(b\bar h-1)],
 \quad D_0=\frac{1}{1+r^2}\Re[i(r+i)^2(b\bar h-1)].
$$

Use positivity of the Schur kernel $(1-F(u)\overline{F(v)})/(u+\bar v)$ at $i,-i,r$, approaching the boundary normally. This standard positivity follows by mapping to the disk, where multiplication by a bounded analytic $F$ of modulus at most one contracts the Hardy norm. Applying the adjoint to reproducing kernels gives the positive matrix, and undoing the map only introduces a diagonal congruence. The first two diagonal entries limit to $d$, their cross entry is $-h\Im h$, their last-column entries are $a_0=(1-hb)/(r+i)$ and its conjugate. The final diagonal is $g=(1-b^2)/(2r)>0$. Taking its Schur complement yields
$$
 d\ge m+|h\Im h+a_0^2/g|,
 \qquad m=|a_0|^2/g.
$$

First $D_\infty\le m$. Put $v=b\bar h$, $W=(1+v)/(1-v)$, $R=\Re W>0$. Then $m=2r/((1+r^2)R)$. For fixed $R$, the numbers $1/(1+W)$ lie on the circle with center and radius $1/(2(1+R))$. Thus $\Re[(r+i)^2/(1+W)]\ge-1/(1+R)$, proving $D_\infty\le 2r/((1+r^2)(1+R))<m$.

For $D_0$, write $h=(A+iB)^2$ with real $A^2+B^2=1$, $u=(1-b)/(1+b)$. By expanding,
$$
 m=\frac{2r}{1+r^2}(u A^2+B^2/u),\qquad
 C=\frac{2}{1+r^2}\big[(r^2-1)AB+r(u A^2-B^2/u)\big],
$$
$$
 D_0=m+b C,\qquad
 h\Im h+a_0^2/g= h\frac{1+r^2}{(r+i)^2} C .
$$
For example, $(1-hb)/(A+iB)=(1-b)A-i(1+b)B$ makes the imaginary terms cancel in the last identity. Consequently $D_0\le m+|C|\le d$, completing the sign check.

## Consequences for the actual bounds

Subscripts denote prefixes of the site order, with $I_0=0$, $P_0=H_0=1$. Use $H_j$ pointwise in $x$.

* Triangular ADI interpolates in $T_i(x)=2s_i P_{i-1}(x)/(x+s_i)$. The exact coefficient is $c_i(f)=(f(s_i)-I_{i-1}f(s_i))/P_{i-1}(s_i)$, so $|c_i(f)|\le |f(s_i)|$. For the suffix acting on the updated state at step $i$, the function is
$$
 G_i(x)=\frac{I_k f(x)-I_i f(x)}{P_i(x)}
 = f(x)(H_i(z)-P_{i+1:k}(x)H_k(z)).
$$
  By continuity this also holds at the prefix sites, and $|G_i(x)|\le2|f(x)|$. A solution error $e_i=U_i-2s_i(A+s_i I)^{-1}g_{i-1}$ and update error $d_i=g_i-g_{i-1}+U_i$ contribute $c_i(f)e_i+G_i(A)(d_i-e_i)$. Thus the local allowance per column is $|f(\ell)|(3\|e_i\|+2\|d_i\|)$ with no other factor. A representation defect in the fitted $T_i$ equation costs $|f(s_i)|$ times its norm.
* Independent solves use $K_i(x)=(\ell+s_i)/(x+s_i)$. Omit site and pole $i$ to define $I_{-i}$ and $P_{-i}$. Subtracting the corresponding interpolant at $s_i$ from $I_k f$ leaves only the $i$th coefficient times $K_i(s_i)-I_{-i}K_i(s_i)=K_i(s_i)P_{-i}(s_i)^2$. Its coefficient modulus is therefore at most $|f(s_i)|/(K_i(s_i)|P_{-i}(s_i)|)$.
* For even $k$ the Clark interpolant equals $I_k f/(1+P_k)$ by multiplying the denominator by $1+P_k$, which leaves all interpolation data unchanged. The ideal relative error is at most $2\rho/(1-\rho)$ if $\rho\ge\sup|P_k|<1$. For Clark defects retain the rotated ray factor unless separately improved.

All statements concern exact coefficients. The measured local, representation and assembly errors still require the arithmetic guards. In the ADI fit the running product costs up to four roundings per factor, including subtraction of sites whose ratio can exceed two.

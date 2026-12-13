# Grouped real ADI, local errors and ordering

Here $x_i>0$ are distinct interpolation sites, $s_i>0$ are poles that may repeat, $\lambda\ge\ell>0$ is a spectral point, $f(y)=1/(y^a+z)$ with $0\le a\le1$ and $\Re z\ge0$. For an index set $J$ write
$$
 P_J(y)=\prod_{j\in J}\frac{y-x_j}{y+s_j},\qquad
 C_J(z)=\prod_{j\in J}\frac{z-s_j}{z+x_j},\qquad
 K_J=\prod_{j\in J}x_j/s_j.
$$
A single subscript $i$ denotes the prefix ending at $i$. Subscript $>i$ denotes its complementary suffix. Let $k$ be the full length.

## Scalar transfers

The prefix interpolant $I_i f$ uses the basis $T_j(y)=P_{j-1}(y)(x_j+s_j)/(y+s_j)$, $j\le i$. The evaluation matrix at the sites is triangular with nonzero diagonal. Clearing denominators identifies this basis with all numerator polynomials of degree below $i$ over $\prod_{j\le i}(y+s_j)$. In particular $I_i1=1-P_i$.

At order one the relative remainder is
$$
 1-I_i f(\lambda)/f(\lambda)=P_i(\lambda)C_i(z).
$$
Indeed the polynomial obtained by clearing denominators vanishes at each site and has multiplier $C_i(z)$ by evaluation at $-z$. This also covers repeated poles. For fixed $\lambda$ the left side has real coefficients as in the [C74 scalar contraction](../../cycle74/skeptic/CONTRACTION.md). Thus for every order
$$
 |1-I_i f(\lambda)/f(\lambda)|\le |P_i(\lambda)|D_i,\qquad
 D_i=\max_{0\le t\le\infty}|C_i(it)|.
$$
Equality of the supremum is immediate from order one. At $a=0$ the remainder is $P_i$.

Within each contiguous group $G$ of $m$ equal poles $s$, require $K_G\ge1$ and $K_J\ge1$ for every prefix of that group. Check the represented dyadics exactly. By convexity and monotonicity of $u\mapsto\log(t^2+e^{2u})$, each group prefix satisfies $|C_J(it)|\le1$. Complete groups multiply, giving $D_i=1$ for every prefix. The condition is necessary for a group in isolation, by $t=0$. Reversing the order of sites $2,1/2$ at pole 1 gives $D_1=2$ while $D_2=1$.

Let $c_i$ be the coefficient of $T_i$ and $G_i(\lambda)=(I_k f(\lambda)-I_i f(\lambda))/P_i(\lambda)$ with removable values filled in. Both are real linear combinations of the sampled values $f(x_j)$, as is $F_i=c_i-G_i$. At order one
$$
 c_i=\frac{C_{i-1}(z)}{z+x_i},\qquad
 G_i(\lambda)=\frac{C_i(z)-P_{>i}(\lambda)C_k(z)}{\lambda+z},\qquad
 F_i(\lambda)=\frac{(\lambda+s_i)C_{i-1}(z)/(z+x_i)+P_{>i}(\lambda)C_k(z)}{\lambda+z}.
$$
The first identity follows by evaluating the prefix $i-1$ error at $x_i$, the other two by subtraction. Set $M_i=\max(x_i,s_i)$ and $B_i=\max(1,(\ell+s_i)/M_i)$. For all orders and shifts
$$
 |c_i|\le |f(M_i)|,\qquad |G_i(\lambda)|\le |f(\ell)|(1+|P_{>i}(\lambda)|),\qquad
 |F_i(\lambda)|\le |f(\ell)|(B_i+|P_{>i}(\lambda)|).
$$
To prove these, apply the scalar contraction separately after division by $f(M_i)$ or $f(\ell)$ as shown. At $z=it$ and order one, $|c_i|\sqrt{M_i^2+t^2}=\max(|C_{i-1}|,|C_i|)\le1$. For $G_i$ use $|\ell+it|\le|\lambda+it|$. For $F_i$ additionally use
$$
 (\lambda^2+t^2)((\ell+s)^2+t^2)-(\ell^2+t^2)(\lambda+s)^2
 =(t^2-s(\lambda-\ell))^2+\ell^2t^2+2s\ell(\lambda-\ell)(\lambda+s)\ge0.
$$

For a real symmetric $A\succeq\ell I$, define the exact defects of the stored steps
$$
 e_i=U_i-(x_i+s_i)(A+s_i I)^{-1}g_{i-1},\qquad d_i=g_i-g_{i-1}+U_i.
$$
The direct output defect is $c_i e_i$, and the updated state passes $d_i-e_i$ into the suffix. Thus the local output error is $F_i(A)e_i+G_i(A)d_i$. Any certified $R_i\ge\sup_{\lambda\in\sigma(A)}|P_{>i}(\lambda)|$ gives the per-column bound
$$
 |f(\ell)|\left((B_i+R_i)\|e_i\|_2+(1+R_i)\|d_i\|_2\right).
$$
A fit residual for column $i$ of the $T$ equation costs $|f(M_i)|$ times its norm. Query assembly still uses sampled values at $x_i$. These are mathematical transfer bounds. The solve, rescaling, update, representation, source reduction and query rounding each need separate enclosures. Use the scalar contraction before mixing source columns, then norms and verified source lower bounds for arbitrary complex directions. Applying contraction to a mixture with complex coefficients is unsafe by the C74 example.

## A sharp universal width threshold

For a nonempty subset $J$ of one group, let $d=\log(\max_J x_i/\min_J x_i)$ and $g=(\prod_J x_i)^{1/|J|}$. Then
$$
 d\le4\log(1+\sqrt2)\quad\Longrightarrow\quad
 \sup_{\lambda\ge0}|P_J(\lambda)|=\max(1,K_J).
$$
The lower bound follows from $0,\infty$. It suffices to prove the upper bound at $s=g$, since changing to a common pole $s$ contributes $((\lambda+g)/(\lambda+s))^{|J|}\le\max(1,K_J)$.

For $\lambda$ outside the site range the factors either all have modulus below one or decrease in modulus from their values at zero. At a site the product vanishes. Otherwise split the sites above and below $\lambda$, of proportions $p$ and $q=1-p$. The function $u\mapsto\log|\lambda-e^u|$ is concave on either side of $\log\lambda$. Replacing each part by its geometric mean $A$ or $B$ preserves $g$ and gives
$$
 |P_J(\lambda)|^{1/|J|}\le\frac{(A-\lambda)^p(\lambda-B)^q}{\lambda+g},
 \qquad B<\lambda<A,\quad g=A^p B^q .
$$
Maximizing in $1/(\lambda+g)$ gives $(A-B)p^p q^q/((B+g)^p(A+g)^q)$. Put $a=\tfrac12\log(A/B)\le2\log(1+\sqrt2)$. The logarithm of this maximum is
$$
 L(p)=\log\sinh a+h(p)+h(1-p),\qquad
 h(u)=u\log u-u\log\cosh(au).
$$
On $0<u<1$, with $v=au$,
$$
 h^{(4)}(u)=2/u^3+2a^3\operatorname{sech}^2(v)\big[4\tanh v+v(1-3\tanh^2v)\big]>0.
$$
Indeed $2\tanh v-v$ is concave and nonnegative up to $2\log(1+\sqrt2)$, where $2\tanh v=4\sqrt2/3>2\log(1+\sqrt2)$. Hence $L''$ is convex and symmetric, decreasing on $(0,1/2)$. So $L'$ is concave there and ends at zero. Once $L'$ is nonnegative it stays nonnegative to $1/2$. The maximum is at the endpoints or midpoint. The exponentiated values are $\tanh a$ and $\sinh(a/2)$, both at most one.

The ratio threshold $(1+\sqrt2)^4=17+12\sqrt2$ is best possible without more information. For sites $r,1/r$ and pole 1, the magnitude at $\lambda=1$ is $(r-1)^2/(4r)$, above one for $r>3+2\sqrt2$. For $r=8$ this is $49/32$. Scaling all sites and the pole by 136 gives sites $1088,17$ and testing point $136$ inside the C59 range. With a preceding group, an entering state defect sees the same suffix. A constant query gives $|G_i/f|=1+49/32>2$ there. Taking ratio $\le32$ is an easy exact sufficient check.

## An order with small intermediate growth

Choose each common pole with $s^m\le\prod_G x_i$, preferably the largest binary64 value satisfying this. Start with $K=1$. Take the smallest unused $x<s$ with $Kx\ge s$ if possible. Otherwise take a remaining $x\ge s$. Update $K\leftarrow Kx/s$ exactly. If all remaining sites are small, any one is feasible because $K_G\ge1$. The rule gives
$$
 1\le K\le\max(K_G,\max_G x_i/\min_G x_i).
$$
Indeed when a large site is needed but small sites remain, $K<s/\min_G x_i$. Once only large sites remain the product grows to $K_G$. Under the width threshold this bounds all prefix state amplifications on the nonnegative axis. Every suffix within a group has product at most $K_G$ by the lower bound on prefixes. Thus a valid common $R_i$ is $\prod_G K_G$ using the exact stored poles, rounded upward. A downward pole error, however small, precludes claiming an exact bound of one just from the threshold.

For small groups the minimum possible peak product over the admissible orders can be computed in $O(m2^m)$ steps. Put $V(\varnothing)=1$, $V(J)=\infty$ if $K_J<1$, and otherwise $V(J)=\max(K_J,\min_{j\in J}V(J\setminus\{j\}))$. This exhausts the possible last steps. The greedy rule is sufficient for the growth guarantee and need not minimize the peak.

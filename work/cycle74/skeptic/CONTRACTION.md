# Which coefficient fields contract?

For $x,s_j>0$ and **fixed real** $C,b_j$, set
$$
 H_a(z)=C+\sum_j b_j\frac{x^a+z}{s_j^a+z},\qquad
 M(a)=\sup_{\Re z\ge0}|H_a(z)|.
$$
Then $M(a)\le M(b)$ whenever $0\le a\le b\le1$. In particular a certified scalar sup norm for order one controls all lower orders.

Indeed for $q(y)=y^a$ one has
$$
 H_a=C+\sum_j b_j+
 \sum_j b_j\frac{q(x)-q(s_j)}{q(s_j)+z}.
$$
This has the same flow as in [the scalar proof](SCHUR.md), with arbitrary fixed multipliers $-b_j$ in place of $c_j/(x-s_j)$ and a fixed constant at infinity. None of the sign checks uses their values. A site equal to $x$ is constant. At $a=0$ the whole function equals its fixed value at infinity. Common complex multiples of real data follow by scaling.

## Failure for complex coefficients

Take
$$
 x=1/4096,\quad s_1=1,\quad s_2=9/4,\quad
 b_1=-2/5-3i/2,\quad b_2=2/5,\quad C=1/2+3i/4.
$$
We show $M(1)<1.14$ yet $M(1/2)>1.16$. Put $w=(z-1)/(z+1)$ and $F(w)=3/8-3iw/4+w^2/8$. On $w=i e^{i\theta}$,
$$
 |F|^2=1-\frac{3}{16}(1-\cos\theta)^2\le1.
$$
The disk maximum principle applies on $\Re z\ge0$. Subtraction gives
$$
 H_1(z)-F(w)=
 \frac{(s_2-1)z}{2(1+z)^2(s_2+z)}
 +x\left(\frac{b_1}{1+z}+\frac{b_2}{s_2+z}\right).
$$
Since $|1+z|^2\ge 2|z|$, the first term is bounded by $5/36$. Using $|b_1|<2$ gives $M(1)\le41/36+12/(5\cdot4096)<1.14$. On the other hand
$$
 \Re H_{1/2}(i)=\frac12+\frac{175}{260}-\frac{199}{64\cdot260}>1.16 .
$$
One site plus a constant cannot fail. Its normalized ratio maps the half-plane into the disk with diameter endpoints $1,(x/s)^a$, which shrinks as the order decreases.

If a zero constant is required, use $b_3=C$ at $s_3=x$. To keep sites different from $x$ set $s_3=(1+2^{-12})x$ instead. This changes either function by at most $2^{-12}$ uniformly since $|C|<1$. Scaling all sites and $x$ by $17\cdot4096$ fits the interval $[17,156672]$ and rescales the test point by its square root at half order. Thus the example lies inside the shifted spectral range.

Arbitrary complex source directions still obey scalar spectral interpolation bounds and estimates based on separate column errors. What fails is a direct application of the real coefficient contraction to an arbitrary complex linear functional.

The same example also rules out a blanket spectral-norm contraction for **real matrix** coefficients. Replace each complex scalar $a+ib$ by the real matrix $\begin{pmatrix}a&-b\\b&a\end{pmatrix}$. All these matrices share a unitary eigenbasis, so at each $z$ the spectral norm of the resulting matrix function is $\max(|H_a(z)|,|H_a(\bar z)|)$. Taking its supremum reproduces $M(a)$. In particular, checking real scalar projections alone does not resolve arbitrary complex combinations.

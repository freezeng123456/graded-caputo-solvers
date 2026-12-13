# C77 prior art and a sharper test

**What is established.** [Liao, Tang and Zhou, §4.1, Prop. 4.1](https://arxiv.org/pdf/2011.13383#page=15) prove positivity for the L1 kernel matrix $A=(a_{nj})$ acting on increments. Physical energy requires $\operatorname{Re}v^*HA\nabla v\ge0$, a different quadratic form. [Feng and Li, §6, Prop. 6.1](https://arxiv.org/pdf/2310.00972#page=12) use discrete resolvent positivity for cone invariance. Neither result implies physical accretivity, as the two-step example in [L1.md](../fractional/L1.md) demonstrates.

[Complete spectral sets and similarity](https://arxiv.org/pdf/1302.0546#page=12), [matrix Fejér–Riesz completion](https://uva.theopenscholar.com/files/james-rovnyak/files/p71.pdf#page=4), [rectangular Potapov factorization](https://arxiv.org/pdf/1410.0283#page=10) and [Smith’s dimension bound](https://www.math.uni-sb.de/ag/wittstock/OperatorSpace.pdf#page=47) are classical. Paulsen’s scalar/complete equality for $2\times2$ operators concerns the **full rational algebra**. The denominator constraint in [POLES.md](../skeptic/POLES.md) defines a linear space that need not be closed under products. Its scalar gap is consistent with that theorem. This targeted search found no direct counterpart for the covariance recursion, the finite-prefix repair or its graded-grid asymptotic. Priority remains unverified.

**Leading coefficient in exact arithmetic.** Let $\mathcal C_N$ denote the universal norm in [SHARP.md](../defect/SHARP.md), so $\mathcal C_N^2=1+\mathcal E$. Set $a=T^\beta N^{-\gamma\beta}$, $D_N=a^{-1}\widehat D_N$ with unscaled nodes $k^\gamma$, and $H$ their step weights. Write $B_N=\widehat D_N^{-1}$ and $\nu_N=\sup_{\|x\|_H=1}(-\operatorname{Re}\langle B_Nx,x\rangle_H)_+$. Prefix nesting gives $\nu_N\uparrow\nu<\infty$. With $Q=\operatorname{diag}(q)$ from [L1.md](../fractional/L1.md), $B_N$ inherits accretivity in $H Q$, and $Q-I$ is supported on a fixed prefix $K$, giving $\nu_N\le\|(Q-I)B_K\|_H$ for $N\ge K$. The same holds for $\widehat D_N$.

For $s=ap$, $C=(I-sB_N)(I+sB_N)^{-1}$ obeys $\|C\|_H^2\le1+4s\nu/(1-2s\nu)$ when $2s\nu<1$, by expanding both squared norms. Multiplying the Potapov bounds gives the upper half of
$$
\mathcal C_N=1+2\nu a\sum_jp_j+o(a\sum_jp_j)
$$
whenever $a\sum_jp_j\to0$. For the lower half compress the scalar full product to each fixed prefix $m$. It equals $I-2a(\sum_jp_j) B_m+O_m((a\sum_jp_j)^2)$. Take $N\to\infty$ before $m\to\infty$.

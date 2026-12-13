# Small Caputo orders and very steep grading

For fixed $\gamma\ge1$ there is an interval $0<\beta<\beta_0(\gamma)$ where **every** [L1 power-grid](../fractional/L1.md) prefix is accretive in the original $H$. The rational transfer then has no physical norm inflation, even with arbitrarily many poles. As $\gamma\to\infty$, the first loss of accretivity occurs at $\beta\sim 2\cdot 2^{-\gamma/2}$. The following proof uses only the column estimate of [L1](../fractional/L1.md).

Use unscaled $t_n=n^\gamma$, $p=1-\beta$ and $B=\Gamma(1+p)HD$. Write
$$
 d_n=B_{nn}=\tau_n^p,\quad b_{nj}=-B_{nj}\ (j<n),\quad
 W_n=\tau_n t_n^{-\beta},\quad u_n=\tau_n/t_n .
$$
Here $b_{nj}\ge0$. Let $A_{nj}$ be the average of $p(t_n-s)^{-\beta}$ on step $j$. Thus $b_{nj}=\tau_n(A_{n,j+1}-A_{nj})$ and $d_n-\sum_{j<n}b_{nj}=\tau_n A_{n1}\ge pW_n$. Put
$$
 K=\left\lceil 1+(\gamma-1)/\log(9/7)\right\rceil .
$$
For $n>K$ the unweighted row slack of $B+B^*$ is at least $pW_n/4$, because the L1 column excess satisfies $\delta_n\le p(7/12)(9/7)u_n\le 3p u_n^\beta/4$. For $n\le K+2\le6\gamma$, $u_n\ge c_0=1-e^{-1/6}$.

## A finite sufficient test at fixed grading

Choose $A>1$ and use a positive test vector with its first $K$ entries $A$ and the rest one. If
$$
 2d_k\ge\sum_{j<k} b_{kj}+(1-A^{-1})\sum_{k<n\le K} b_{nk}
           +A^{-1}(1+\delta_k)d_k\quad(1\le k\le K),
 \qquad
 (A-1)(u_{K+1}^{-\beta}-p)\le p/4 ,
$$
then $(B+B^*)v\ge0$ on every prefix. Indeed the first test uses the full column bound with weight $1/A$ and restores the extra weight within the first $K$ rows. For the remaining rows the extra cost is
$$
 (A-1)\sum_{j\le K} b_{nj}
 =(A-1)\tau_n(A_{n,K+1}-A_{n1})
 \le (A-1) W_n(u_{K+1}^{-\beta}-p),
$$
using $A_{n,K+1}\le (t_n-t_K)^{-\beta}$ and $t_K/t_n\le t_K/t_{K+1}$. The diagonal congruence by $v$ is then diagonally dominant with nonnegative diagonal. For any fixed grading take $A>\max(1,\max_{k\le K}(1+\delta_k(0))/2)$. Both tests hold strictly as $\beta\to0$, since the finitely many off-diagonals vanish. This proves the fixed-grading assertion.

## Sharp onset as grading increases

Write $h=p/2$, $R=2^\gamma$, $S=(3/2)^\gamma$. Along any sequence $\gamma\to\infty$, $\beta\to0$,

* if $\limsup\beta R^h<2$, every prefix is eventually accretive in $H$;
* if $\liminf\beta R^h>2$, two steps eventually fail.

For the lower obstruction take $r=R-1$. Directly for any neighboring steps with ratio $r_k=\tau_{k+1}/\tau_k$,
$$
 \frac{b_{k+1,k}}{d_{k+1}}
 =1-p\int_0^1(1+s/r_k)^{-\beta}\,ds
 \in[\beta,\beta(1+p/(2r_k))] .
$$
Thus $b_{21}^2/(d_1d_2)\ge\beta^2 r^p$, exceeding four in the second regime.

For sufficiency use $v_n=t_n^{-h}$. It suffices to bound the two weighted sums in each row,
$$
 \sum_{j<n} b_{nj}(t_n/t_j)^h+\sum_{k>n} b_{kn}(t_n/t_k)^h\le2d_n .
$$
All constants below are independent of $N,\beta,\gamma$. Assume $\beta R^h$ bounded and $\beta\to0$ so $\beta S^h\to0$. We isolate the link between steps one and two.

**Row excess.** For $n\ge3$ the first sum exceeds its unweighted value by $o(W_n)$ uniformly. To see this, telescoping gives
$$
 \sum_{j<n}b_{nj}(1-t_j/t_n)=\tau_n(t_n^{-\beta}-A_{n1})\le\beta W_n.
$$
On $j\ge2$ with $t_{j+1}>t_n/2$, $x=t_j/t_n\ge1/(2S)$ gives $x^{-h}-1\le(2S)^h(1-x)$. On earlier steps with $t_{j+1}\le t_n/2$, pairing equal relative positions on adjacent intervals and bounding the derivative of the kernel gives
$$
 b_{nj}\le\frac{p\beta\tau_n(\tau_j+\tau_{j+1})}{2(t_n-t_{j+1})^{1+\beta}}
 \le2\beta W_n(\tau_j+\tau_{j+1})/t_n .
$$
For these $j\ge2$ bound $(t_n/t_j)^h\le S^h(t_n/t_{j+1})^h$ and use
$\sum_{j<n}(\tau_j+\tau_{j+1})t_{j+1}^{-h}\le2t_n^{1-h}/(1-h)$.
The total for $j\ge2$ is $O(\beta S^h W_n)$. The remaining $j=1$ is in the earlier range for large $\gamma$ and contributes at most $2\beta R^h (t_2/t_n)^{1-h}W_n=o(W_n)$. On $n>K$ this proves the desired inequality since the column weights can only help.

**Early columns.** Write $R_k=t_{k+1}/t_k$. For $k\le K$, $n\ge k+2$, the gap $t_n-t_{k+1}\ge c_0 t_n$. The same derivative bound yields
$$
 \sum_{n\ge k+2} b_{nk}(t_k/t_n)^h
 \le C\beta t_{k+1} t_k^h t_{k+2}^{-\beta-h}
 \le C'\beta W_k R_k^h(t_{k+1}/t_{k+2})^{\beta+h}.
$$
Use the first summand and the integral from $t_{k+2}$ to infinity for the decreasing kernel $t^{-1-\beta-h}$, with $\beta+h\ge1/2$. This is $o(W_k)$, since $R_k\le S$ for $k\ge2$, and $t_2/t_3=S^{-1}$ for $k=1$. For $2\le k\le K$ the immediate neighbor is at most $(3/2)\beta t_k^p R_k^h=o(W_k)$ as well.

For $3\le n\le K$ the original row sum is at most $d_n$ and the additional terms are $o(W_n)\le o(d_n)$. For $n=1,2$ the only significant term is the common link. Both $b_{21}R^{-h}/d_1$ and $b_{21}R^h/d_2$ are at most $\beta R^h(1+p/(2r))$. This leaves strictly positive slack in the first regime and completes the proof.

Taking $\beta=(2\pm\epsilon)2^{-\gamma/2}$ gives the onset claim, since $\gamma\beta\to0$ on this scale and the sufficiency argument also covers any smaller positive orders. No monotonicity in $\beta$ is assumed.

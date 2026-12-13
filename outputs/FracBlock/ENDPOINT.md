# Why the inverse can miss both block errors

For SPD $A$, full-rank $B$ and an orthonormal basis $V$ of $\mathcal K_m(A,B)=\operatorname{span}\{B,AB,\ldots,A^{m-1}B\}$, define
$$
 Y_f=f(A)B,\qquad Z_f=V f(V^\top A V)V^\top B,\qquad E_f=Y_f-Z_f .
$$
The two relative errors considered here are
$$
 R_F(f)=\frac{\|E_f\|_F}{\|Y_f\|_F},\qquad
 R_*(f)=\sup_{c\ne0}\frac{\|E_fc\|_2}{\|Y_fc\|_2}.
$$
Abbreviate $f(x)=1/(x+q)$ by its shift $q$. Shifts $0$ and $1$ alone suffice, so all failures below occur in the original fractional family at $\alpha=1$.

**Both inverse-endpoint claims fail.** For every $m\ge2$, every $\delta>0$ and every $L>0$, one rational example has
$$
 \max(R_F(0),R_*(0))<\delta,\qquad
 \min(R_F(1),R_*(1))>L .
$$
Two orthonormal starting columns suffice, with exact projection and no deflation. At $m=1$ the two claims already fail separately. All examples use block tridiagonal $A$ with blocks of order two and $B=[e_1,e_2]$. Invertible lower couplings imply that the leading $2m$ coordinates span the exact Krylov space. Indeed the new block in $A^jB$ is the product of the first $j$ couplings.

## 1. Simultaneously small inverse errors and large shifted errors

Take $m=2$, integer $n\to\infty$, $h=n^2$, $\varepsilon=n^{-8}$ and
$$
 A_\varepsilon=
 \begin{pmatrix}
  2hI & F^\top &0\\
  F&D&G^\top\\
  0&G&hI
 \end{pmatrix},\qquad
 D=\begin{pmatrix}1&n\\n&2h+1\end{pmatrix},\quad
 F=\begin{pmatrix}n&0\\h&\varepsilon\end{pmatrix},\quad
 G=\begin{pmatrix}0&h\\\varepsilon&0\end{pmatrix}.
$$
For each $\varepsilon>0$ the two couplings are invertible. First analyze the limit matrix $A_0$ with the **same fixed leading four-coordinate projection**. The actual Krylov space can shrink at zero. Only positive $\varepsilon$ will be used for the counterexample.

**Inverse and positive definiteness.** Eliminate the first and last blocks of $A_0$ to obtain the middle Schur complement
$$
 S=\begin{pmatrix}1/2&n/2\\n/2&h/2+1\end{pmatrix},\qquad
 S^{-1}=\begin{pmatrix}h+2&-n\\-n&1\end{pmatrix}.
$$
Thus $A_0\succ0$ and $\|A_0^{-1}\|_2=O(h)$, since both elimination multipliers $F/(2h)$ and $G^\top/h$ are bounded. At $\varepsilon=0$, $D^{-1}F$ has first column $(n,0)^\top$ and zero second column. Therefore $GD^{-1}F=0$, so the padded projected inverse solves the full equations exactly.

The perturbation has norm $\varepsilon$ (two disjoint symmetric couplings). For all sufficiently large $n$, $A_\varepsilon\succ0$ and its inverse and the inverse of its compression have norms $O(h)$. The resolvent identity bounds the change in each inverse action by $O(h^2\varepsilon)$. Also $\sigma_{\min}(A_\varepsilon^{-1}B)\ge1/\|A_\varepsilon\|_2=\Omega(1/h)$. Hence
$$
 R_F(0)\le R_*(0)=O(h^3\varepsilon)=O(n^{-2}).
$$
The first inequality follows by summing the squared column bounds.

**Shift one.** At $\varepsilon=0$, eliminating the last block in the full system leaves the middle block
$$
 D_s=\begin{pmatrix}2&n\\n&h+s\end{pmatrix},
 \qquad s=3-\frac1{h+1}.
$$
For the projected system the corresponding block is $D+I$, i.e. $s=h+2$. Define
$$
 w_s=D_s^{-1}\binom{n}{h}=\frac1{h+2s}\binom{ns}{h},
 \qquad g_s=2h+1-(n,h)w_s=h+1+\frac{hs}{h+2s}.
$$
For the first right-hand side the top and middle solution blocks are $e_1^{(2)}/g_s$ and $-w_s/g_s$. The last full block is $h(w_s)_2 e_1^{(2)}/[(h+1)g_s]$. Here $e_1^{(2)}=(1,0)^\top$. For the second right-hand side both actions give $e_2/(2h+1)$ in six coordinates. Consequently
$$
 hY_1\longrightarrow [e_1-e_4+e_5,\ e_2/2],\qquad
 nZ_1\longrightarrow [-e_3/4,\ 0],\qquad
 nE_1\longrightarrow [e_3/4,\ 0].
$$
The same limits hold for $\varepsilon=n^{-8}$, since each shift-one inverse has norm at most one and the change in each action is at most $\varepsilon$.

The limiting rescaled exact action has full column rank. Thus the quotients converge uniformly on the unit coefficient circle. The limiting squared denominator for $c$ is $3c_1^2+c_2^2/4$. Taking Frobenius norms and maximizing over combinations respectively gives
$$
 \boxed{\quad
 \lim_{n\to\infty}\frac{R_F(1)}n=\frac1{2\sqrt{13}},\qquad
 \lim_{n\to\infty}\frac{R_*(1)}n=\frac1{4\sqrt3}.
 \quad}
$$
No conclusion about $R_*(0)$ was drawn from a single direction. Its upper bound is uniform in $c$.

## 2. Extending any strict example to the next depth

Given a block chain as above, for a positive integer $R$ prepend a starting block,
$$
 A_R=\begin{pmatrix}R^2I&-R B^\top\\-RB&A+BB^\top\end{pmatrix},
 \qquad B_R=\binom I0 .
$$
The first Schur complement is $A$, hence the new matrix is SPD. All couplings remain invertible and the new $(m+1)$-step space consists of the new top block plus the old $m$-step space. For the right-hand sides $R B_R$, eliminating the top at shift $q$ gives the bottom action
$$
 X_R=\left(A+qI+\frac{q}{R^2+q}BB^\top\right)^{-1}
       \frac{R^2}{R^2+q} B .
$$
The top action is $R(I+B^\top X_R)/(R^2+q)$. Thus the scaled full solution tends to the padded old one. The same calculation applies to the compression. Both relative errors are invariant under this common scaling and continuous at full-column-rank exact actions. Taking $R$ sufficiently large preserves strict comparisons at both shifts. Iteration proves the initial claim for every fixed $m\ge2$.

## 3. One step and the distinction between the two questions

**Frobenius error.** Set $\varepsilon=1/100$ and
$$
 A=\begin{pmatrix}
 \varepsilon&0&\varepsilon&0\\
 0&2&0&1\\
 \varepsilon&0&1&0\\
 0&1&0&2
 \end{pmatrix}.
$$
This is a permutation of two independent SPD chains. Exact solves give $R_F(0)^2<1/1000$ and $R_F(1)^2>1/100$. Both individual relative errors decrease between these shifts. The Frobenius ratio changes their weights through the exact column norms. In contrast, $R_*$ is the maximum of the two scalar ratios by orthogonality of the chains and is worst at zero by the scalar theorem. This example alone does not disprove the supremum statement.

**Worst combination.** Write $A=\left(\begin{smallmatrix}H&C^\top\\C&D\end{smallmatrix}\right)$, where
$$
 H=\operatorname{diag}(3,2n^2+1),\quad D=\operatorname{diag}(n^{-4},n^4),
 \qquad C=\begin{pmatrix}n^{-2}&n^{-1}\\ n^2&-n^3\end{pmatrix}.
$$
Put $H_q=H+qI$, $L_q=(D+qI)^{-1}C$ and $S_q=H_q-C^\top L_q$. Since $S_0=I$, $A$ is SPD. Parameterize every coefficient vector by $c=S_qx$. Direct elimination gives
$$
 Y_qc=\binom{x}{-L_qx},\qquad E_qc=\binom{H_q^{-1}C^\top L_qx}{-L_qx}.
$$
At zero the top error map is $\operatorname{diag}(2/3,2n^2/(2n^2+1))$, a strict contraction. Hence $R_*(0)<1$ by compactness. At $q=1$, $x=(0,1)^\top$, the first top error entry has magnitude $n(n^4-1)/[4(n^4+1)]$ and the tail norm is $\sqrt2 n^3/(n^4+1)$. Thus $R_*(1)$ grows without bound. At $n=5$ the coefficient direction $(1560,27\cdot313)^\top$ already gives squared ratio $54848225/31781464>1$.

**Why Section 1 uses two steps.** For a general one-step partition with starting block $\binom I0$, a small inverse worst-combination ratio does control the shifted kernels. Write $\eta=R_*(0)<1$ and $a=\eta/\sqrt{1-\eta^2}$. With $P_q=H_q^{-1}C^\top L_q$, the formula above gives $\|L_0\|_2\le a$ and $\|\binom{P_0}{-L_0}\|_2\le a$. The resolvent identity gives
$$
 P_q=H_q^{-1}H P_0-qH_q^{-1}L_0^\top L_q .
$$
Both $H_q^{-1}H$ and $qH_q^{-1}$ have norm at most one, and $\|L_qx\|\le\|L_0x\|$. Thus $\|E_q c\|\le (a+a^2)\|x\|$ while $\|Y_q c\|\ge\|x\|$. In particular $R_*(q)\le a+a^2$ for every shift. This explains the need for a second step in the stronger small-inverse, large-shift example.

## 4. Independent finite checks

Run `../../work/venv/bin/python -B block_endpoint.py` in this directory. The standard-library script uses dense rational elimination, checks the ranks of the block couplings and tests the upper squared combination threshold $s$ by positive definiteness of $sY^\top Y-E^\top E$. A lower bound uses an explicit combination. At $n=100$ in Section 1, both inverse ratios are below $10^{-12}$, while the shifted Frobenius ratio exceeds $13$ and the shifted worst-combination ratio exceeds $14$. The same checks pass after prepending blocks with $R=10^{24}$ and then $10^{36}$. These are exact-arithmetic examples with widely separated scales.

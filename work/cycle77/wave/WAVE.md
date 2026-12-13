# Cycle 77 · Rank and real factorizations for nonuniform waves

## Working brief

Can grouped poles transfer to the full undamped midpoint wave history? Assume an SPD stiffness, zero initial state, arbitrary forcing histories from fixed source columns, and relative nodal energy on every weighted prefix. The relevant bandwidth is the accumulated midpoint phase divided by $\pi$. A single alternating force exposes that many orthogonal histories, even with step sizes chosen in arbitrary order. On a broad band all $N$ directions are necessary at practical small tolerances. Repeated poles still help. Matching moments of the step sizes in a transformed coordinate allows $N$ real block substitutions with only $O(\log(N/\varepsilon))$ distinct real LU factors for bounded step ratios. A single spectral multiplier bounds the error on every input, including cancellation.

For 64 distinct steps, nine factors gave a verified scalar error bound below $1.142\times10^{-8}$. Seven failed the scalar check. This does not yet certify floating-point fields. The decisive next test is whether spatial and assembly rounding can be certified at the same tolerance without a new spatial march per query. Cost must include the dense reconstruction, which could erase savings even if the factor count drops.

## Problem and cost model

Let $A=A^*\succ0$, $h_j=\tau_j/2>0$, $T=\sum_j\tau_j$, $j=1,\ldots,N$, and $u_0=v_0=0$. Use bars for arithmetic midpoints and $\Delta$ for backward differences without the step divisor. Solve
$$
 \Delta u_j=\tau_j\bar v_j,\qquad
 \Delta v_j=\tau_j(Bc_j-A\bar u_j).
$$
For each prefix $1{:}r$ use the norm
$$
 \|(u,v)\|_r^2=\sum_{j\le r}\tau_j(\|A^{1/2}u_j\|_2^2+\|v_j\|_2^2).
$$
The desired error is at most $\varepsilon\|(u,v)\|_r$ for each $r$. Real or complex coefficients are permitted. The arguments below concern exact arithmetic on the discrete solution. High CFL here refers to discrete midpoint dynamics.

The lower bound applies whenever the physical displacement and velocity histories separately have spatial rank at most $k$. In particular it applies to $k$ scalar sites with one spatial response vector per site for one source. These two spans may be different, may depend on the data and may be chosen adaptively. This is a rank bound. With only $B$ and one new vector per real substitution, it implies at least $k-1$ substitutions. It does not bound additional free matrix actions, arbitrary nonlinear decompression or the number of distinct factorizations.

## 1. Phase bandwidth on any positive step sequence

Put $\omega=\sqrt\lambda$,
$$
 \phi_j(\omega)=\sum_{a\le j}2\arctan(h_a\omega),\qquad
 D_j(\omega)=\tfrac12(e^{i\phi_{j-1}}+e^{i\phi_j})
 =\frac{e^{i\phi_{j-1}}}{1-i h_j\omega}.
$$
For a frequency band $[\omega_-,\omega_+]\subset(0,\infty)$ take all the roots
$$
 \phi_N(\omega_i)=(i-\tfrac12)\pi,\qquad i=1,\ldots,N
$$
in that band. Their count $m$ differs from $(\phi_N(\omega_+)-\phi_N(\omega_-))/\pi$ by at most one. Let $d_i=\phi'_N(\omega_i)>0$, $C=\frac12(1+\max_{j<N}\tau_{j+1}/\tau_j)$ for $N>1$ and $C=1$ otherwise.

**Lower bound.** There is a diagonal $A$ in the band and one real source such that
$$
 \boxed{\quad k\ \ge\ m-4\varepsilon^2 C T\sum_{i\text{ in band}}1/d_i.\quad}
$$
It suffices to request the last prefix. No assumption about poles or site locations enters the proof.

Indeed, subtraction and telescoping give
$$
 \sum_j\tau_j D_j(\omega)\overline{D_j(\nu)}
 =\frac{e^{i(\phi_N(\omega)-\phi_N(\nu))}-1}{i(\omega-\nu)}.
$$
The real part vanishes for distinct roots and equals $d_i$ on the diagonal. Substituting $-\nu$ for $\nu$ shows that the real part of the product without conjugation vanishes even on the diagonal. Thus the real and imaginary parts separately have pairwise orthogonal rows in the $\tau$ metric, each with squared norm $d_i/2$.

Set $A_{ii}=\omega_i^2$, $B_i=d_i^{-1/2}$ and $c_j=2(-1)^{j+1}/\tau_j$. The exact solution is
$$
 v_{ij}=B_i(\cos\phi_j(\omega_i)-(-1)^j),\qquad
 \omega_i u_{ij}=B_i\sin\phi_j(\omega_i).
$$
The alternating term enforces zero initial velocity, contributes exactly the requested force and cancels at every midpoint. Each weighted midpoint matrix, for velocity and scaled displacement separately, has all $m$ singular values $1/\sqrt2$. Hence their combined squared rank-$k$ error is at least $m-k$. Taking midpoints costs at most $C$ in squared norm by convexity, with the known initial value fixed at zero. The exact squared nodal norm is at most $4T\sum_i1/d_i$. These give the inequality.

For the full positive band,
$$
 \sum_{i=1}^N 1/d_i=\sum_{j=1}^N 1/h_j.
$$
To see this, $\tan\phi_N$ is a proper odd rational function with precisely the $2N$ simple poles $\pm\omega_i$, each of residue $-1/d_i$. Expand it at infinity using $\phi_N=N\pi-2\sum_j h_j^{-1}/\omega+O(\omega^{-3})$. All roots lie between $\pi/(4\sum h_j)$ and $4\sum h_j^{-1}/\pi$ by $\arctan x\le x$. If the band contains them and $4\varepsilon^2 C T\sum_j1/h_j<1$, then $k\ge N$. For fixed $T$ and increasingly fine grids the phase at fixed $\omega$ tends to $T\omega$. The coarse-grid phase saturates at $N\pi$.

**Sharp substitution count with the source available for free.** Write $S=\sum_j1/h_j$. Append to the full-band example one mode of frequency $4S$ and source amplitude $\sqrt S$. Suppose the velocity history is in the span of this augmented source and $k$ further arbitrary vectors. This permits any adaptive shifted-solve rule returning one new real vector per call, if no other spatial vectors are available. Map the augmented velocity to the first $N$ coordinates by $L=[I,-B_{\rm old}/\sqrt S]$. This annihilates the free source and $\|L\|=\sqrt2$. The exact projected midpoint matrix differs from the old one by a rank-one matrix of norm at most
$$
 \sqrt S\left(\sum_j\tau_j|D_j(4S)|^2\right)^{1/2}
 = \sqrt{S\phi_N'(4S)}\le\sqrt2/4,
$$
using $\phi'_N(\omega)\le2S/\omega^2$. Thus its least singular value is at least $1/\sqrt2-\sqrt2/4=\sqrt2/4$. The projected approximation has rank at most $k$. Its squared error is at most $2C\varepsilon^2(8TS)$ from the nodal bound on the augmented example. Consequently $\varepsilon^2 C T S<1/128$ forces **at least $N$ new real vectors**, matching the $N$-substitution construction below. The enlarged admissible band must include $4S$.

There is also a continuous-time counterpart for an initial velocity impulse. With unit modal amplitudes and frequencies $(i-1/2)\pi/T$ in the band, both sine and cosine rows have squared norm $T/2$ and are separately orthogonal on $[0,T]$. Thus $k\ge m(1-\varepsilon^2)$ in relative integrated energy. A smooth unit-mass impulse concentrating near zero has the same limiting obstruction by convergence in that norm. This statement does not approximate arbitrary continuous forcings by midpoint impulses.

## 2. A common multiplier preserves the full history guarantee

For one scalar $\lambda$ and source entry $b_j$, compute
$$
 p_j=\frac{u_{j-1}+h_jv_{j-1}+h_j^2 b_j}{1+h_j^2\lambda},\qquad
 q_j=\frac{p_j-u_{j-1}}{h_j},\qquad
 (u_j,v_j)=2(p_j,q_j)-(u_{j-1},v_{j-1}).
$$
Every $u_j(\lambda),v_j(\lambda)$ is proper rational with common denominator $\prod_{a=1}^N(1+h_a^2\lambda)$ and numerator degree below $N$. This follows directly by induction, multiplying through by unused denominator factors. It holds for every choice of the forcing sequence.

Choose replacement halfsteps $\tilde h_a>0$, repeated as desired, and a real multiplier
$$
 R(\lambda)=c\frac{\prod_a(1+h_a^2\lambda)}{\prod_a(1+\tilde h_a^2\lambda)}.
$$
Every multiplied response belongs to the same $N$-dimensional proper rational space on the new poles. The resulting physical history is exactly $(R(A)u_j,R(A)v_j)$. The bound $\sup_{\lambda\ge0}|R(\lambda)-1|\le\varepsilon$ therefore controls every time separately, every weighted prefix, and every combination of source columns. It also preserves zero states. No condition number of the forcing enters this exact calculation. This works even when a resolvent bound on a closed half-plane is infinite.

### Compressing distinct real poles without increasing rank

Take a reference $h_*>0$ and write
$$
 y=\frac{h_*^2\lambda-1}{h_*^2\lambda+1},\quad
 \beta_j=\frac{h_j-h_*}{h_j+h_*},\quad
 P_b(y)=1+2by+b^2,\quad
 P_{\beta_j}(y)=(1-\beta_j)^2\frac{1+h_j^2\lambda}{1+h_*^2\lambda}.
$$
Let $q=\max_j|\beta_j|<1$. Choosing $h_*=\sqrt{h_{\min}h_{\max}}$ gives $q=(\sqrt\kappa-1)/(\sqrt\kappa+1)$ where $\kappa=h_{\max}/h_{\min}$. For odd $d\ge1$ replace the $N$ values by $N$ values $\zeta_j\in[-q,q]$ with at most $d$ distinct values and equal power sums of degrees $1$ through $d$.

**Existence and construction.** If more than $d$ distinct groups remain, choose $d+1$ of them, sorted as $t_i$ with integer multiplicities $n_i$. Move just these groups by
$$
 t_i'=-\frac1{n_i\prod_{a\ne i}(t_i-t_a)}.
$$
All moments through degree $d$ stay fixed. Differentiating the $k$th uses $\sum_i t_i^{k-1}/\prod_{a\ne i}(t_i-t_a)=0$ for $1\le k\le d$, the top coefficient of Lagrange interpolation. Since $d+1$ is even, consecutive selected pairs move inward. The motion remains bounded and ordered until a collision. Each speed is bounded below by $1/(N(2q)^d)$ if $q>0$, so the first collision of selected groups occurs in finite time. The limiting positions exist by monotonicity. Merge coincident groups and repeat. Unselected values may be crossed without affecting their moments. The all-equal case requires no moves. This procedure keeps the total multiplicity exactly $N$.

Now $\tilde h_j=h_*(1+\zeta_j)/(1-\zeta_j)$ and use
$$
 R=\prod_j P_{\beta_j}(y)/P_{\zeta_j}(y),\qquad
 |\log R|\le\frac{4N q^{d+1}}{(d+1)(1-q)}.
$$
Indeed, with $y=\cos\theta$ the log of $P_b$ is $2\sum_{k\ge1}(-1)^{k+1} b^k\cos(k\theta)/k$. The first $d$ terms cancel. Requiring the displayed upper bound to be at most $\log(1+\varepsilon)$ suffices. Thus a bounded step ratio costs $O(\log(N/\varepsilon))$ distinct real factorizations and exactly $N$ block substitutions in the spatial orbit. Unbounded ratios can make this vacuous. Partitioning halfsteps into geometric bands and splitting the log budget across bands gives the analogous sum of group counts, capped by $N$ by retaining original values where cheaper.

**Checking rounded proposals.** Recompute $\beta,\zeta$ as exact rationals from the binary halfsteps. Let $P=\prod P_{\beta_j}$ and $Q=\prod P_{\zeta_j}$. Compute the exact Chebyshev coefficients $a_k$ of $P-Q$. Then
$$
 \|1-R\|_{\infty}\le \sum_k|a_k|/\min(Q(-1),Q(1)).
$$
Each affine factor is positive, so $\log Q$ is concave and attains a minimum at an endpoint. This test is independent of the accuracy or convergence of the moment solver. Reject unsupported proposals. The endpoint test can become pessimistic when the factors vary strongly. The tiny diagnostic uses exact fractions, with no claim that the resulting bit complexity is optimal.

### Building the real table

Use the phase grid in Section 1 for the **replacement** sequence of length $M$ ($M=N$ above). Let $x_i=\omega_i^2$ and $d_i=\phi_M'(\omega_i)$ on this new grid. Set $q_j(\lambda)=\Re D_j(\sqrt\lambda)$. Compute $q_j(A)B$ by an unforced fictitious midpoint orbit with $u_0=0,v_0=B$, using one real block substitution at each $j$. These $q_j$ are proper rational with the new denominator. Section 1 shows that $[\sqrt{2\tilde\tau_j/d_i}\,q_j(x_i)]_{ij}$ is orthogonal. Thus they form a basis and the cardinal table is
$$
 W_i=R(x_i)\frac2{d_i}\sum_{j=1}^M\tilde\tau_j q_j(x_i)q_j(A)B.
$$
Run the scalar temporal filters at $x_i$ with the **original** time steps and each coordinate history, then combine their outputs with $W_i$. To verify this, evaluate the scalar cardinal functions at all $x_l$. Orthogonality gives $\delta_{li}$ before multiplication by $R(x_i)$. Since the target multiplied responses belong to this space, interpolation is exact. Repeated spatial poles require no temporal derivatives.

The substitution count omits dense table formation $O(n b M^2)$ for $n$ spatial degrees of freedom and $b$ source columns. Reconstruction costs $O(n b MN)$ per query with $O(n b M)$ storage besides the output. Temporal filtering takes $O(bMN)$ work, with a tree of affine two-state updates possible. The fictitious setup orbit is serial. Narrow bandwidth and large query count need actual comparison with direct marching. There is no parallel speedup claim.

### One-factor option with extra substitutions

For comparison, group steps into blocks. In each block take a common reference $h_*$, $\eta_j=(h_j^2-h_*^2)/(h_j^2+h_*^2)$, $Q_g(y)=\prod_{j\in g}(1+\eta_jy)$ with the same $y$ formula for this reference. Propose a Chebyshev polynomial $H_g$ approximating $1/Q_g$ and check the sum of the absolute Chebyshev coefficients of $1-Q_g H_g$ exactly, obtaining $e_g$. Use $R=\prod_g Q_g H_g$ and $M=\sum_g(|g|+\deg H_g)$. Multiplication cancels the original denominator and gives a proper response on these repeated poles. The global relative budget is $\prod_g(1+e_g)-1$. This trades extra substitutions for fewer distinct factors.

## 3. What still needs a floating-point certificate

The exact coefficient test covers the scalar multiplier at the represented halfsteps. It excludes phase roots, table generation, coordinate conversion, filtering and assembly rounding. A conditional bound illustrates one way to charge a stored table error. For a full-column-rank source chart $B$, pick a dual row $a^*B=e_l^*$. Let $(u_x,v_x)$ be exact scalar solutions at $x>0$ for temporal coordinate $l$. In the scalar prefix energy norm with weight $x$,
$$
 \|(u_x,v_x)\|_{x,r}\le
 \left[\max\{\sqrt{x}\|a^*A^{-1/2}\|,\|a\|\}
 +T_r\sqrt{C_r}\|a^*(A-xI)A^{-1/2}\|\right]\|(u,v)\|_r .
$$
Indeed the difference from $(a^*u,a^*v)$ is a zero-initial oscillator forced by $a^*(A-xI)\bar u$. Its exact homogeneous steps are unitary in energy and an input creates a state of energy norm at most $\tau_j$ times its magnitude. Summing and applying Cauchy–Schwarz gives the bound. Here $T_r,C_r$ are the prefix versions above. An enclosed error column $e$ of $W_i$ costs this bracket at $x_i$ times $\max(\|A^{1/2}e\|/\sqrt{x_i},\|e\|)$. Summing those costs is sufficient and may be very pessimistic at extreme sites. A tight inexpensive bound for rounded tables and applications remains open here.

## 4. Falsifiable checks

Run from the workspace root with single-thread BLAS.

~~~sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle77/wave/wave77.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle77/wave/moment77.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle77/wave/free_source77.py
~~~

The 64 distinct time steps are a fixed permutation of $1,65/64,\ldots,127/64$. The obstruction uses frequencies $0.016449\ldots$ through $113.598\ldots$. Direct marching on the prescribed forcing produced normalized midpoint Gram discrepancies below $1.9\times10^{-13}$. At $\varepsilon=10^{-6}$ the lower bound is $64-4.75\times10^{-8}$ up to displayed rounding. With the extra mode and the source removed, the [projected least singular value](free_source.log) was 0.6145 against the lower bound 0.3535.

A second test uses a $13\times13$ Dirichlet graph with random positive edge weights in $[10^{-3},10^3]$, a $0.001I$ shift, two random real source columns and independent normal histories. It compares binary64 table outputs with direct sparse midpoint marching. A dense eigensystem separately checks the multiplier identity. All recorded errors below use the maximum weighted prefix. The first error column rounds exact-rational upper bounds upward.

| Proposal | LU | Block substitutions | Scalar bound | Observed error | Discrepancy from multiplier |
|---|---:|---:|---:|---:|---:|
| One block | 1 | 80 | $2.300\,10^{-7}$ | $9.638\,10^{-8}$ | $3.066\,10^{-13}$ |
| Three blocks | 3 | 83 | $7.329\,10^{-8}$ | $2.362\,10^{-8}$ | $2.269\,10^{-13}$ |
| Nine moments | 9 | 64 | $1.142\,10^{-8}$ | $2.808\,10^{-10}$ | $3.217\,10^{-13}$ |
| Eleven moments | 11 | 64 | $6.547\,10^{-11}$ | $1.754\,10^{-12}$ | $1.940\,10^{-13}$ |

Seven moments failed the $2.5\times10^{-7}$ scalar test with a bound above $2.03\times10^{-6}$. The initial direct merge heuristic also failed at eleven moments. The revised implementation falls back to the collision flow, integrating weighted pair means and squared gaps before polishing the reduced moments. These examples are small diagnostics, with no held-out accuracy or timing claim. See [first control](wave77.py), [moment implementation](moment77.py), [initial failures](trial_moment.log), [direct log](check.log) and [moment log](moment.log).

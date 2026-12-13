# Independent C78 checks

Assume the successful C74/C75 checks, their numerical model and immutable inputs. Let $Y$ denote the exact normalized discrete solution and $H$ the diagonal physical weights.

## Anchor validity

Write $B=LD_0$, $X_v=(A+vI)^{-1}L$. At a binary64 real probe $v\ge0$, the C74 spatial bound $b$ implies $\|\widehat X_v a\|\le(1+b)\|X_v a\|$ for every mixture $a$. Restricting $a_j=1$ and taking infima proves that the measured lower distance divided by $1+b$ is a true lower distance $s_{vj}$. The C78 probes use $b$ before any tightening, including assembly. Rounding division and the factors below use C74 padding.

Choose $w^*X_v=e_j^*$ with $\|w\|\le 1/s_{vj}$. The row
$$
 R(z)=\frac{w^*(A+vI)^{-1}(A^\alpha+zI)}{x^\alpha+z}
$$
applied to $(A^\alpha+zI)^{-1}La$ gives $a_j/(x^\alpha+z)$. On the right half-plane, $|\lambda^\alpha+z|/|x^\alpha+z|\le\max(1,\lambda/x)$. Dividing by $\lambda+v$ bounds the result by $1/\min(\ell+v,x(1+v/h))$. This permits the maximum across anchors independently for every site and source. Taking the smaller of the new sum and previous endpoint sum is safe.

## Prefixes and arithmetic

Write $H\preceq G\preceq C^2H$ for a verified full-grid accretivity metric. For any causal lifted operator $F(D)$ with full-grid $G$ norm at most $r$, extend its **input** prefix by zero. The output prefix is unchanged and its $H$ norm is at most $Cr$ times the input prefix norm. Apply this to arbitrary $Y$ for both the relative-error matrix and the anchor rows. This avoids assuming principal submatrices of a dense $G$ certify shorter prefixes.

For exact $p=x^\alpha$, supplied $\hat p$ and $d=386u$, multiply $R(z)$ before lifting by $(p+z)/(\hat p+z)$ or $(p-\hat p)/(\hat p+z)$. The corresponding scalar suprema are at most $1/(1-d)$ and $d/(1-d)$. Thus with scalar charge $e$ and real matrix products over $2k$ terms, the additional charge per unit of $C\sum\|W_{ij}\|/\sigma_{ij}$ is at most
$$
 \frac{(1+\gamma_{2k})(1+e)}{1-d}-1
 \le(1+5\cdot10^{-7})[e+390u+(2k+12)u]
$$
for $e\le10^{-7}, k\le80$. The implementation's extra factor $C$ on $390u$ is conservative. Real and imaginary parts share the bound by summing squares.

The widened scalar guard retains nonzero components down to $2^{-780}$. The first retained nonzero prefix in a scalar channel has weighted norm at least $2^{-937}$, so the additive floor in [HALF](../half/HALF.md) becomes at most $2^{-103}$ before multiplying by $M$. The $64uM$ estimate survives. For a nonzero original prefix the force at its first nonzero step has some real or imaginary component of magnitude at least $2^{-152}$ by integer inputs. After dividing by the checked scale $\le2^{263}$, solving with diagonal $\|D_{ii}I+A^\alpha\|\le2^{79}$ and applying $\sqrt{\tau_i}\ge2^{-77}$, the exact norm is at least $2^{-571}$. Each dropped complex channel has physical norm below $2^{-779}$, and the shifted inverse norm is bounded by $C<2^{14}$. The column norm sum is below $2^{93}$. The direct relative loss is below $2^{-101}$. Comparing retained to original scalar responses in the arithmetic terms costs at most another $2^{-101}$. Relative to $2^{-96}$ there is ample room for both and matrix-product underflow. The absolute floor of even $2^{20}$ binary64 minimum subnormals per output coordinate is negligible after weighting, summing and dividing by $2^{-571}$.

## Regressions

Run from workspace root with `work/venv/bin/python -B work/cycle78/skeptic/widecheck78.py` and similarly `stress78.py`. The [old refusal](range78.log) was a legitimate input with minimum to maximum chart magnitude ratio $2^{-347.5}$. The [wide check](widecheck78.log) uses independent 180-digit direct L1 differences, the raw loads, Gauss–Legendre evaluation of $\pi$ and every prefix. There are 84 histories and 560 prefix comparisons, including complex histories. A synthetic chart exercises the exact cutoff on both sides. This chart was constructed explicitly and did not arise from a fitted spatial table. The [stress check](wide-stress78.log) adds 18 complex histories on a high-contrast diagonal with $2^{44}$ source cancellation and 14 exact rational comparisons of measured shift distances. The comparisons are numerical diagnostics. The argument above provides the uniform implication.

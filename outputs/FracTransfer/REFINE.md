# Certifying one shifted snapshot

`refine59.solve(A,B,s,ell=17)` returns a binary64 array `Y` with one or two columns and a vector `err`. For each column $b$,

$$
 \|Y_j - (\ell+s)(A+sI)^{-1} b\|_2\le\mathtt{err}[j].
$$

This bounds **absolute column error**. A caller handling cancellation in a combination must propagate the bounds through its basis transformation. The solve makes no claim that the accuracy of individual columns ensures relative accuracy of every combination.

## Contract

The caller supplies a real symmetric, positive definite CSR matrix with binary64 integer entries, $\ell I\preceq A$, $\|A\|_\infty\le 2^{28}$, at most five stored entries per row and valid signed 32-bit dimensions, indices and offsets. The spectral floor and matrix norm are hypotheses. The binary64 right sides have entries of magnitude at most $2^{40}$. The shift is finite and nonnegative and $1\le\ell\le2^{28}$, both interpreted as binary64 values. A vector input also yields a two-dimensional result.

The guarantee assumes IEEE binary64 with gradual underflow, round-to-nearest ties-to-even, correctly rounded elementary arithmetic, square root and fused multiply-add, and no reassociation. The C helper checks rounding mode and gradual underflow on entry and rejects solution or correction entries exceeding $2^{64}$ in magnitude or nonfinite values. SuperLU supplies candidates. Its numerical errors, including the diagonal shift addition and the initial right-side scaling, need no accuracy hypothesis.

## How the check works

Let $a$ be the power of two used to keep $\sigma=as\le 2^{100}$. Here $2^{-924}\le a\le1$, and all rescalings of coefficients and $\ell$ are exact. Write
$$
 T=a\ell+\sigma,\quad M=aA+\sigma I,\quad D=a2^{28}+\sigma.
$$
Then $T\ge1$, $\|M^{-1}\|_2\le1/T$ and $\||M|\|_2\le D$ by symmetry and the absolute row sum. The first solve produces $x$. Compute $r\approx Tb-Mx$ by compensated products and sums, solve once more using $r$ to get $z$, then compute $q\approx r-Mz$ by ordinary fused multiply-adds. The output and signed tail satisfy $Y+t=x+z$ exactly by TwoSum. Thus
$$
 \|Y-M^{-1}Tb\|_2
 \le \|t\|_2 + \|Tb-Mx-Mz\|_2/T.
$$
This separates final rounding from the condition number.

Put $u=2^{-53}$ and $w=2^{-1022}$. The absolute rounding allowance $u|v|+w$ for an operation with exact result $v$ covers subnormals. In the first pass the exact sum of absolute products in row $i$ is $P_i=T|b_i|+(|M||x|)_i$. The code keeps the two terms of $T$ and the two diagonal terms of $M$ separate.

* For each of at most eight products, round the product, recover its residual with a fused multiply-add, and add the rounded product to the running high sum by TwoSum. TwoSum is exact under the model. The product residual incurs at most $u^2$ times the absolute product plus $2w$.
* Each intermediate high sum has magnitude at most $2P_i+32w$ by eight applications of the rounding bound. The absolute values of the eight recovered product errors and eight addition errors sum to at most $48uP_i+64w$. Accumulating these low terms costs at most $17u(48uP_i+64w)+17w$ from at most 16 additions.
* Rounding the final high plus low costs at most $2u|r_i|+2w$. Combining gives
  $|(Tb-Mx-r)_i|\le 2u|r_i|+4096u^2 P_i+4096w$.
* Six fused multiply-adds in the second pass suffice. Their total error is at most $8u(|r_i|+(|M||z|)_i)+8w$.

Consequently a bound before rounding scalar arithmetic is
$$
 \|t\|+\frac{\|q\|+32u(\|r\|+D\|z\|)+4096u^2(T\|b\|+D\|x\|)+4104\sqrt n\,w}{T}.
$$

All norms here are Euclidean. C accumulates each squared norm $S$ using $n$ fused multiply-adds. The computed value is at least $(1-u)^n S-nw$. Taking roots costs a relative factor at most $(1-u)^{-n/2-1}$ and an additive allowance $2^{-490}$ per norm since $n<2^{31}$. Products, partial sums and sums of squares stay well below overflow, with the latter below $2^{380}$ by the size limits above. For the remaining positive scalar expression, each contribution encounters fewer than 20 elementary roundings including rounding $T,D$ and division. A rounded-up divisor costs a factor at most $(1-u)^{-1}$. As $D/T\le 2^{28}$, the additive norm and residual allowances together are below $2^{-480}$. Any further scalar underflow contributes less than $2^{-890}$ since no product chain amplifies an additive error by more than $2^{102}$. The implementation adds $2^{-400}$ and multiplies by $1+64(n+1)u$, which dominates $(1-u)^{-n/2-24}$ including the last two operations. This additive floor can dominate extremely small outputs.

## Cost accounting and regression

Call `prepare()` once to build and load the C helper with the host C compiler in a temporary directory. Compilation is a one-time environment cost. The Python process timer excludes child compiler CPU. Each call performs one SuperLU factorization with symmetric mode, zero pivot threshold and `MMD_AT_PLUS_A` ordering, two multi-right-side triangular solves and two sparse residual passes. The first candidate is overwritten with the final answer. Apart from input conversion, the checks use the solution, first residual and correction, each $n\times r$, and six scalars per column. The factorizer also needs its own sparse copy and workspace.

`factor_ns` includes CSC construction, adding the shift, factorization and releasing the factors. `solve_ns` includes the initial right-side multiplication and both solves. `correction_ns` is the second solve within that total. `cert_ns` covers the remaining work including input conversion and checks. Their three disjoint times sum to `total_ns` measured by `process_time_ns`. The namespace includes `nfactor=1`, `nsolve=2` and `nnz_factor=lu.nnz`, SuperLU's stored count including possible structural zeros. With `count_fill=True`, materializing the factors separately populates `nnz_L` and `nnz_U`. The associated `lookup_ns` is part of `cert_ns`. By default those counts are `None` to avoid copying the factors.

Run `../../work/venv/bin/python -B refine59.py` from this directory for tiny path tests against independent rational elimination. All 144 column bounds passed locally including nearly dependent inputs, an edge contrast of $2^{26}-8$ and the largest finite shift. The largest error divided by its bound was 0.999999999979.

**Limit of normalization by the inverse at zero.** On two sites let $A=17I+g\left(\begin{smallmatrix}1&-1\\-1&1\end{smallmatrix}\right)$, $g=2^{26}-8$, $b=(1,-1)^T$ and $s=17+2g$. The target equals $[(17+s)/(2s)]b$. Even rounding both entries to their nearest binary64 values incurs error $2.19134697316\times10^{-10}\|17A^{-1}b\|$. A universal $10^{-11}$ bound in this normalization would require another output representation.

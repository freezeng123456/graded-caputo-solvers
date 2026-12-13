# Checked complex solves for C74

Call `direct74.prepare()` once, then `out = direct74.solve(A,B,z,ell=17)`.
For every returned column the claim is

$$
  \|\mathtt{out.Y}_j-(A+zI)^{-1}b_j\|_2\le\mathtt{out.err}[j].
$$

These are **absolute, unnormalized** bounds. For exact multiplication by a coefficient vector $c$, sum $|c_j|\mathtt{out.err}[j]$ and separately bound any query rounding. A relative guarantee needs a lower bound on the requested output. Nearly identical inputs should be transformed before these solves.

## Contract and arithmetic

The caller guarantees a symmetric matrix with $A\succeq\ell I$ in valid CSR storage, $0<n,\mathrm{nnz}<2^{31}$, and immutable inputs during the call. The code screens integer coefficients (binary64 or integer storage), at most five stored coefficients per row, and maximum absolute stored row sum $a\le 2^{28}$. The latter sum is exact in binary64. The one or two real binary64 right sides have entries of magnitude at most $2^{40}$. Parameters are interpreted after conversion to binary64 components, with $1\le\ell\le2^{28}$, $z=x+iy$, $x\ge0$, $|z|\le2^{60}$. Near this radius an exact dyadic comparison guards admissibility. A failed factorization, arithmetic check, or component of the initial candidate or correction exceeding $2^{64}$ causes refusal.

Assume IEEE binary64 round-to-nearest ties-to-even, gradual underflow, correctly rounded arithmetic, square root and fused multiply-add, with no reassociation. The helper uses explicit FMA and disables implicit contraction. It tests rounding mode and gradual underflow on entry to each pass. NumPy complex128 data are interleaved real-imaginary binary64 pairs. SuperLU supplies arbitrary candidates, so even errors in forming the shifted diagonal are included.

## Derivation

For a fixed column let $M=A+zI$ and set
$$
 T=\sqrt{(\ell+x)^2+y^2},\qquad D=a_*+x+|y|.
$$
Symmetry gives $\|M^{-1}\|_2\le 1/T$ by diagonalization. Regard complex vectors as real pairs. Let $N$ accumulate absolute stored coefficients, **before** cancellation of duplicate entries. The block matrix with diagonal blocks $N+xI$ and off-diagonal blocks $|y|I$ bounds the absolute products componentwise and has operator norm at most $D$. In the absence of duplicates, $N=|A|$ is symmetric and $a_*=a$ suffices by its row sums. If the screen detects repeated indices in any row, use $a_*=2^{16}a$ since $\|N\|_2\le\|N\|_F\le\sqrt n\,a$ even if $N$ is asymmetric.

The first solve gives $v$, followed by a compensated residual $r\approx b-Mv$. A second solve gives $w$ from $r$. Compute $q\approx r-Mw$ with the same compensated algorithm. Componentwise TwoSum returns $Y,t$ satisfying $Y+t=v+w$ exactly. Thus
$$
 \|Y-M^{-1}b\|_2\le\|t\|_2+
 \left(\|q\|_2+\|b-Mv-r\|_2+\|r-Mw-q\|_2\right)/T .
$$

Write $u=2^{-53}$ and $\omega=2^{-1022}$. For either pass, start the high sum with the exact input component and low sum at zero. Add at most seven products, two for the shift and five for the matrix. Let $P$ be the sum of absolute exact products including the initial component. Under the elementary error model $u|s|+\omega$ for an exact result $s$:

* Each rounded product has its signed error recovered by FMA to within $u^2|p|+2\omega$ for exact product $p$. TwoSum recovers each addition error exactly.
* Each intermediate high sum has magnitude at most $2P+32\omega$ by seven steps of the elementary bound. The sum of magnitudes of all recovered errors is below $48uP+64\omega$ because each addition combines a high sum and one product. The low sums use at most fourteen additions, costing at most $17u(48uP+64\omega)+17\omega$.
* Final high-plus-low rounding costs at most $2u|d|+2\omega$ in terms of the **returned** component $d$. The total component error is bounded by $2u|d|+4096u^2P+4096\omega$.

Taking norms over $2n$ real components gives the bound
$$
 \|t\|+
 \frac{\|q\|+4u(\|r\|+\|q\|)+4096u^2
 [\|b\|+\|r\|+D(\|v\|+\|w\|)]+8192\sqrt{2n}\,\omega}{T}.
$$
Here the $4u$ coefficient includes slack. All norms are Euclidean.

For each norm, at most $2n$ FMAs produce a sum of squares at least $(1-u)^{2n}S-2n\omega$ for exact squared norm $S$. Taking the rounded root costs a relative factor at most $(1-u)^{-n-1}$ and additive allowance below $2^{-490}$. No intermediate square sum can exceed $2^{300}$ by the size limits. The remaining positive expression uses fewer than 32 roundings along any path, including the two additions for $D$ and the divisor $T$. The computed divisor can exceed its exact value by at most a factor $(1-u)^{-5}$, using $T\ge1$ even for subnormal $y^2$. Since $D/T\le 2^{44}+1$ and $D\le2^{62}$, all additive allowances including possible scalar underflow sum to less than $2^{-480}$ after division. The code replaces these by $2^{-400}$ and multiplies by $1+64(n+1)u$, which dominates $(1-u)^{-n-40}$ including the final rounds. The absolute floor can dominate the answer for tiny inputs.

## Cost and regression

The symmetric transpose provides a private CSC matrix. The solver uses a real factorization if $y=0$, otherwise a complex factorization. One ordering and factorization (`MMD_AT_PLUS_A`, symmetric mode, zero pivot threshold) and two multi-right-side solves are charged. Beyond the factorizer, its CSC copy, and any input conversions, the checks use three $n\times r$ complex arrays ($48nr$ bytes in total), six binary64 scalars per column, and scalar scratch. The first candidate becomes the output.

Timing fields follow C59 in process CPU nanoseconds. `factor_ns` covers CSC creation, diagonal addition, factorization and factor release. `solve_ns` includes both solves and output conversion. `correction_ns` is its second solve. `cert_ns` covers remaining validation, residuals and bound arithmetic. Their three disjoint times sum to `total_ns`. `nnz_factor` reports SuperLU's storage count. Optional `count_fill=True` additionally materializes `nnz_L` and `nnz_U`, charging `lookup_ns` inside `cert_ns`. The one-time C build in a temporary directory belongs outside per-query timing.

Run from the project root with single-threaded BLAS.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
work/venv/bin/python -B work/cycle74/direct/test74.py
```

`test74.py` clears dyadic denominators and uses fraction-free integer elimination on the full real block matrix. `regression.json` records 370 successful exact column checks including four deliberately inaccurate candidate columns and two duplicate-index cases, and ten refused invalid inputs. Boundary, imaginary, mixed, subnormal, high-contrast and nearly dependent cases were included. On ordinary solves the largest actual error divided by its bound was 0.99999999999858. The relative error in exact subtraction of two returned columns reached 0.767465, confirming that column accuracy alone cannot certify relative accuracy of all combinations.

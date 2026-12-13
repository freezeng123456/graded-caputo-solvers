# Fast binary64 assembly after validation

[fast_action.py](fast_action.py) evaluates the stored spectral approximation
$$
 y_*(\alpha,q)=\beta V B w,\qquad w_i=(q+t_i^\alpha)^{-1},
 \quad 0\le\alpha\le1,\quad q\ge0 .
$$
The data conventions come from FracProject's verified action. The input order and shift can be arbitrary rational numbers. The online computation uses integer operations on the two parameters, a small table of binary64 roots, and elementwise binary64 operations with two explicit pairwise reductions. It calls no matrix multiplication library, floating-point power function or numerical eigensolver.

**Result for the 63-by-63 rough energy data.** With the conservative physical denominator $D=0.008$, the extra relative error from scalar evaluation and assembly is below $1.046\,10^{-9}$. The requested allowance is $2\,10^{-8}$. The earlier projection and reduced-action errors must also be included. The guarantee depends on the arithmetic assumptions below.

## 1. Two entry points and the scale convention

From this directory, for an end-to-end evaluation using the earlier validator,

```python
from fractions import Fraction as Q
import sys
sys.path.insert(0, "../FracProject")
import campaign54
import fast_action

data = campaign54.load(63, "rough", "energy")
plan = fast_action.prepare(data, ell=17)
out = fast_action.action(plan, Q(2, 3), Q(1, 7))
print(out.scale, out.values[:3], float(out.bound))
```

Interpret the returned vector as **the exact rational `out.scale` times the binary64 entries of `out.values`**. For ordinary shifts the scale is one. For a shift so large that the final multiplication might underflow the verified grid, the stored vector approximates $(1+q)y_*$ and the returned scale is exactly $1/(1+q)$. Passing `normalized=True` always gives this latter convention. For very large shifts keep the scale as an exact rational. Casting it separately to binary64 can yield zero. The given bound excludes any subsequent conversion performed by the caller.

The alternative setup call is

```python
plan = fast_action.from_arrays(ticks, beta, t, B, ell, denom, bnlo, base=0)
```

Here `ticks` is $N\times m$ signed int64, $V={\tt ticks}/2^{58}$, $t$ has length $k$ and $B$ is $m\times k$. Use binary64 data for $t,B$. The caller supplies the following verified bounds with the **same** coefficients and spatial vectors,
$$
 \|b\|\ge b_{\rm lo}>0,\qquad
 \|f(A)b\|\ge D b_{\rm lo} f(\ell),\qquad
 \|y_*-f(A)b\|\le {\tt base}\,\|f(A)b\|.
$$
The positional inputs `denom` and `bnlo` are $D$ and $b_{\rm lo}$. With `base=0` the reported bound is assembly-only unless the projection is exact. This entry point performs no validation of $A$, the projection or the spectral proposals.

The snapshot adapter `prepare` reconstructs $V$ from the validated integer columns and checks exact round-trip decoding of each stored dyadic entry of $B$. With a packed denominator at most $2^{891}$, the adapter verifies equality of the converted binary64 numerators to the original Python integers before exact power-of-two scaling. For still larger nonminimal denominators it divides first and checks each quotient by integer cross multiplication. It takes `base=data.outer+data.reduced` and uses the supplied $\ell$ of the original certificate. This replaces the earlier scalar allowance with the complete fast assembly allowance. The plan owns new read-only copies of the working arrays. Use an unchanged validated snapshot at setup and leave the plan unchanged thereafter. Both entry points return exact rational `plan.extra` and `plan.total=plan.base+plan.extra`. The query exposes these as `out.extra` and `out.bound`.

## 2. Arithmetic assumptions

Assume IEEE binary64 round-to-nearest, ties-to-even for the separate scalar and NumPy elementwise additions, multiplications and divisions, including operations inside the pairwise reduction. Integer-to-binary64 conversions of exactly representable values and multiplication by representable powers of two in range must be exact. Assume standard binary64 storage with native byte order, unsigned 64-bit wraparound, and the specified exact meanings of integer shifts, Python integer arithmetic and integer square roots. NumPy square roots are checked proposals, so the proof needs no assumption on their precision. Use ordinary NumPy arrays, with no operator overrides, reassociation, reduced-precision modes or approximated division. The explicit order separates multiplications from additions in distinct arrays and operations. There is no assumption about the precision or order of a BLAS reduction.

The checked input range is $1\le t_i\le2^{20}$, $|B_{ji}|\le2^{100}$, positive exactly binary64 $\beta\le2^{100}$ and $1\le m,k\le2^{24}$. The fixed-point grid check in Section 5 can reject unusually small entries. These choices cover the intended C54 bank. A binary query input denotes its exact represented number. Use `Fraction` for other rational numbers.

Set $u=2^{-53}$ and $\gamma_j=ju/(1-ju)$. A product of relative factors bounded individually by $\gamma_{j_i}$ has relative error bounded by $\gamma_{\sum j_i}$ when the denominator is positive. This follows by multiplying the upper factors and bounding the lower error by the same quantity. In a positive sum, a common relative bound on the summands transfers to the sum. Signed sums are handled by absolute path contributions in Section 4.

## 3. Positive scalar evaluation

Use the normalized weights
$$
 W_i=(1+q)w_i=\frac1{(1-\theta)+\theta t_i^\alpha},\qquad
 \theta=\frac{1}{1+q}.
$$
Every $W_i$ lies in $[2^{-20},1]$. The input integer sizes can be large, but the floating-point operations never form a large $q$.

**Power table.** At setup let $X_0=t_i$ and propose $X_j$ using the binary64 square root of $X_{j-1}$ for $j=1,\ldots,64$. Check $1\le X_j\le 2^{20}$. Put $P=X_{j-1}$ and $Z={\rm fl}(X_j^2)$. Accept the table only when all entries pass
$$
 P/2\le Z\le 2P,\qquad |Z-P|\le 2^{-51}P.
$$
The first test makes subtraction exact by Sterbenz's lemma. Scaling $P$ by these powers of two is exact. Consequently every exact ratio $r_j=X_j^2/X_{j-1}$ lies in
$$
 \left[\frac{1-4u}{1+u},\frac{1+4u}{1-u}\right].
$$
The identity $X_j/t_i^{2^{-j}}=\prod_{a=1}^j r_a^{2^{a-j-1}}$ has positive exponents summing to $1-2^{-j}<1$. This product lies in the same interval, so the accepted roots have relative error at most $\gamma_5$.

If a test fails, the fallback uses $S=2^{80}$, $x_0=St_i$ exactly and $x_j=\lfloor\sqrt{Sx_{j-1}}\rfloor$. The true root $t_i^{2^{-j}}$ exceeds or equals $x_j/S$ by less than $2/S$. Both arguments of each square root are at least one in real units, so this operation contracts the preceding absolute error by at least a factor of two, followed by a loss of less than $1/S$. Round $x_j/S$ to binary64 by extracting a 53-bit significand using integer division, ties-to-even and exact power-of-two scaling. This route gives a relative error at most $2u$ per stored root.

For $\alpha<1$ use the 64 bits of $\lfloor2^{64}\alpha\rfloor$ and multiply the selected roots in decreasing bit significance. At $\alpha=1$ use $t_i$ directly. The truncated exponent contributes at most $20/2^{64}<u$ relative error, by $1-e^{-x}\le x$ and $\log t_i<20$. With at most 64 root errors and 64 multiplications the relative budget for the power is $\gamma_{1+64(5+1)}=\gamma_{385}$.

**Mixing and reciprocal.** Round $\theta$ onto the $2^{-96}$ grid by integer division. Take its exact complement on this grid. This perturbs the true denominator by at most $2^{20}2^{-97}<u$ in absolute value, hence also relatively since it is at least one. Round both grid values separately to binary64 by the same integer significand rule, then perform one multiplication and one addition. A grid value zero is exact. The denominator now has relative error at most $\gamma_{389}$, allowing one unit each for grid perturbation, component conversion, multiplication and addition beyond the power budget. The final rounded reciprocal therefore has relative error at most
$$
 \frac{u+\gamma_{389}}{1-\gamma_{389}}\le\gamma_{395}.
$$
No repeated-root evaluation or interval loop over the spectral sites is needed online.

## 4. Spatial assembly and the physical denominator

For each signed tick $a$, form $h=a\mathbin{\rm div}2^{32}$ by arithmetic shift and $l=a-2^{32}h$ by masking. Both words convert exactly, and the binary64 representation of $V$ is formed by one rounded addition
$$
 {\rm fl}(2^{-26}h+2^{-58}l).
$$
The one-unit error budget covers ticks larger than $2^{53}$ in magnitude. The entries of $B$ are the original binary64 coefficients.

Both matrix-vector products use the same order. Store the matrix transposed with contiguous rows. Form all scaled rows by elementwise multiplication. At a level with $r$ rows, add the last $\lfloor r/2\rfloor$ rows to the first $\lfloor r/2\rfloor$ in matching order, and retain the intervening unpaired row when $r$ is odd. Continue with $\lceil r/2\rceil$ rows. Every path crosses at most $\lceil\log_2 r\rceil$ additions from the initial size $r$. Perform the two reductions in the order $B W$ and then $V(B W)$, multiply by $\beta$ and apply the output scaling rule.

The total path budget is
$$
 h=395+6+\lceil\log_2 k\rceil+\lceil\log_2 m\rceil.
$$
The six additional units cover the tick conversion, two matrix-vector multiplications along each path, multiplication by $\beta$, conversion of the final scale, and the final scale multiplication. This is also safe when the scale is retained as a rational. Expanding the reductions gives a sum of the exact scalar paths, each perturbed relatively by at most $\gamma_h$. This yields the componentwise bound
$$
 |\widehat y-y_*|\le \gamma_h\beta\,|V|\,|B|\,w
$$
with the exact rational output scale understood. In particular cancellation has no effect on the validity of this absolute estimate.

**Norm certificates at setup.** We need $F_V\ge\|V\|_F$ and $M_B\ge\sum_i\|B_{:i}\|_2$. For the first, compute $H$ by squaring the rounded entries of $V$ and reducing all $Nm$ terms with the same binary tree. For $d=3+\lceil\log_2(Nm)\rceil$,
$$
 H\ge (1-u)^d\|V\|_F^2\ge(1-du)\|V\|_F^2 .
$$
Each nonnegative term incurs two uses of the one tick conversion error, one square and at most the stated number of additions. Nonzero ticks have magnitude at least $2^{-58}$ in real units and at most 32, so all nonzero operations here are normal even at the array size limit $Nm<2^{63}$. Round $\sqrt{H/(1-du)}$ upward on a $2^{-80}$ grid to obtain $F_V$.

For $B$, let $e_B$ be its exact grid exponent from Section 5 and $s=\max(0,e_B-511)$. The grid test ensures $e_B\le891$ and $s\le380$. Scale each entry exactly by $2^s$, square, then sum per column by the binary tree. Every nonzero scaled magnitude is between $2^{-511}$ and $2^{480}$. Its square and each nonzero sum are normal, using $m\le2^{24}$. For a computed sum $H_i$ the same argument gives
$$
 \|B_{:i}\|_2\le 2^{-s}\sqrt{H_i/(1-d_Bu)},
 \qquad d_B=1+\lceil\log_2 m\rceil.
$$
Round each right-hand side upward on a $2^{-e_B-64}$ grid and add these bounds exactly to obtain $M_B$. All upward square roots reduce to integer operations. For $a,b>0$ integers, $\lceil\sqrt{a/b}\rceil=1+\lfloor\sqrt{\lfloor(a-1)/b\rfloor}\rfloor$, with zero handled separately.

**Physical error bound.** Put $C=\max\{1,\ell/\min_i t_i\}$. For the whole family $w_i\le C f(\ell)$, since $f$ is nonincreasing and $x f(x)$ is nondecreasing. Consequently the extra contribution to the physical relative error is bounded by
$$
 \boxed{\qquad
 {\tt extra}=\gamma_h\,\frac{\beta F_V}{D b_{\rm lo}}\,M_B C .
 \qquad}
$$
All scalar factors of this bound are exact fractions or upward rational estimates at setup. No empirical error multiplier enters the estimate.

## 5. Why small weights and cancellation stay in range

The smallest positive grid mixing component is $2^{-96}$ and every table root is at least one. All power and mixing products are normal or zero. The reciprocal bound ensures the computed weights exceed $2^{-21}$, hence they are multiples of $2^{-73}$. Write $2^{-e_B}$ and $2^{-e_\beta}$ for common dyadic grids of $B$ and $\beta$. To obtain $e_B$ efficiently, skip both signed zeros and reject nonzero subnormals, which would fail the grid test below. A binary64 normal with stored exponent $E$ has magnitude $S2^{E-1075}$ with a 53-bit integer significand $S$. Let $a$ be the index of the lowest set bit of $S$, numbered from zero. The code obtains $2^a$ by isolating this bit with unsigned integer operations, converts this power exactly to binary64 and reads its exponent. Take $e_B=\max(0,\max(1075-E-a))$ over the nonzero entries.

The exact products and partial sums through multiplication by $\beta$ are on a grid no finer than
$$
 2^{-g},\qquad g=e_B+e_\beta+73+58.
$$
At a multiplication the input grid exponents add. At an addition the finer grid suffices. Rounding preserves membership of a dyadic grid in the normal range, since a coarser floating-point spacing is itself an integer multiple of the grid step. Thus the setup test $g\le1022$ excludes subnormal nonzero intermediate results, even after nearly exact cancellation. The magnitude restrictions, $|V_{ij}|\le32$ and the two dimension caps bound the largest absolute intermediate by $2^{260}$ with room for rounding.

For $\theta=n/d$ in lowest terms let $e={\rm bitlength}(d)-{\rm bitlength}(n)+1$. Then $\theta\ge2^{-e}$. If $g+52+e\le1022$, rounding $\theta$ to binary64 gives a multiple of $2^{-52-e}$, and the final multiplication remains safe. Otherwise the exact rational scale is retained. The plan for the rough energy example has $g=210$. Thus, for instance, the code can apply the final scaling at $q=10^{100}$ and keeps it exact at $q=10^{400}$.

## 6. Checks, storage and timing

Run `../../work/venv/bin/python -B fast_action.py --bench` in this directory. The default tests use 180 small assembly cases checked against independent exact rational powers and matrix actions. They include $\alpha=j/3$, shifts from $10^{-400}$ to $10^{400}$, both scale conventions, large signed ticks, non-power-of-two dimensions, packed input, and invalid data. Additional checks cover all 64 selected roots, a deliberately incorrect root proposal, exact rational error constants, zero columns, and grid extremes through $e_B=891$. A separate small-system check also compared 20 rational queries against the exact two-dimensional target after the C54 validator. No large-system reference solve is needed for the assembly proof.

The optional benchmark loads `../FracProject/results/63_rough.npz` and uses the energy spectral proposal and the first 200 plain basis columns. It checks only the extra assembly term using $D=0.008$, $b_{\rm lo}=\beta=63$ and $\ell=17$. A local single-threaded run gave the following measurements.

| Quantity | Result |
|---|---:|
| Spatial unknowns | 3,969 |
| Reduced dimensions $m,k$ | 200, 200 |
| $F_V$ and $M_B$, approximately | 14.14214 and 12.77850 |
| Path length bound $h$ | 417 |
| Relative overhead | $1.045806\,10^{-9}$ |
| First setup from unpacked arrays | 30.240 ms |
| Median of five setups from unpacked arrays | 30.240 ms |
| Median of 31 distinct rational queries | 3.631 ms |
| Mean query time | 9.591 ms |

Setup includes norm calculations, the root table, reconstruction of $V$ and copies of the arrays. It excludes file reading, the prior projection and reduced validation, and unpacking the C54 snapshot. Query times include normalized scalar weights, both reductions and final scaling after one warmup. Wall times varied with machine load. A repeat recorded a 489.390 ms first setup, a 20.084 ms median of five setups and a 3.017 ms median query. The median timings do not imply a latency guarantee.

Each query takes $O(Nm+mk+64k)$ arithmetic operations apart from rational input bit complexity. Stored binary64 arrays use $8(Nm+mk+65k)$ bytes, about 6.46 MiB here, with an additional temporary array of approximately $8\max(Nm,mk)$ bytes during an action.

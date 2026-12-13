# C75 · Seven real factorizations for the fractional block family

On two independently generated heterogeneous grids, six groups plus an inverse anchor lowered the median break-even against separate order-one solves to **13 and 8 queries**. The C74 imaginary-pole method needed 44 and 39 on these same inputs. The grouped method carries 58 terms instead of 54. It solves at each repeated pole with the current transformed source. This spends four additional basis steps to save 48 spatial factorizations.

[Design and proof](../../work/cycle75/design/DESIGN.md) · [Independent check](../../work/cycle75/skeptic/DESIGN_CHECK.md) · [Rounding and ordering](../../work/cycle75/skeptic/GROUPED.md) · [Code](grouped75.py) · [Protocol](PROTOCOL.md)

## Design result

Let $x_i$ be distinct positive sites in $[\ell,h]$. Partition their ranks into consecutive groups with fixed sizes. Pole magnitudes $s_i$ are constant within each group. In the class where the product of the largest $j$ pole magnitudes never exceeds the product of the largest $j$ sites, the minimizer of
$$
 \rho=\max_{\ell\le t\le h}\prod_i\left|\frac{t-x_i}{t+s_i}\right|
$$
is unique. Its poles are the geometric means of their groups. Its peaks have equal height. A fixed-pole rational Chebyshev formula gives the sites and the update to the log poles is contractive. The [implementation](design75.py) accelerates the equations with Newton's method using a dense system of group size. None of the proposal accuracy enters the certificate.

The hypothesis matters. For one pole per site it recovers the paired design. With multiple groups and at least one repeated pole, the exact right-half-plane test allows an improvement outside the partial-product class. For example, on sites $(64,1024,1125)$ changing pole magnitudes from $(256,256,1125)$ to $(240,240,1280)$ increases the denominator everywhere positive and retains the boundary inequality. The [exact polynomial comparison](../../work/cycle75/skeptic/DESIGN_CHECK.md) checks this directly. The measured solver uses the simpler partial-product class. No claim of global optimality over the larger class or over all algorithms is implied.

## Why repeated poles are stable here

Each group uses one sparse LU with all checks retained. Starting with the rounded transformed source $g_0$, form
$$
 U_i\approx(x_i+s_i)(A+s_i I)^{-1}g_{i-1},\qquad g_i\approx g_{i-1}-U_i.
$$
With $P_i(t)=\prod_{a\le i}(t-x_a)/(t+s_a)$, the ideal basis functions are $T_i(t)=P_{i-1}(t)(x_i+s_i)/(t+s_i)$. The small system for the stored real response table uses the ordinary values $T_i(x_j)$. No derivatives of the queried fractional function are needed.

Require the site-to-pole product within each group prefix to lie in $[1,33]$, the product of completed groups to be at most $1+10^{-8}$, and each group's largest to smallest site ratio to be at most 32. Check dyadic products exactly. The [sharp width threshold](../../work/cycle75/skeptic/GROUPED.md) is $17+12\sqrt2$. Every suffix amplification is then at most $1+10^{-8}$. Width cannot be omitted. Sites $1088,17$ with common pole magnitude 136 give amplification $49/32$ at 136, despite satisfying the group-product equality. The stable order inserts a small site whenever its inclusion preserves the prefix floor.

The [C74 scalar contraction](../../work/cycle74/skeptic/SCHUR.md) applies to these real cardinal functions. For $f(t)=1/(t^\alpha+z)$ the interpolation error divided by $|f(t)|$ is at most $|P_k(t)|$, attained at order zero. For the spatial solve error $e_i$ and update error $d_i$, charge
$$
 \left[\max(1,(\ell+s_i)/\max(x_i,s_i))+1+10^{-8}\right]\|e_i\|
 +(2+10^{-8})\|d_i\|
$$
per column, divided by the corresponding inverse-endpoint distance. Fit residuals use the distance allowance at $\max(x_i,s_i)$. Assembly uses $x_i$. The calculation follows [C74 arithmetic](../FracComplex/ARITHMETIC.md) with five rounding units for solve rescaling, $4k+12$ for basis coefficients and the same scalar tangent check using derivative $t(x_i+s_i)/((t-x_i)(t+s_i))$. The function $\log|P_k(e^v)|$ remains strictly concave in each gap. For the derivative, numerator and denominator sums can be paired in any order. Check both endpoints, all gaps, positive scalar budget and final allowance. Refuse failed tests.

Use `grouped75.fit(A,B,17,h)` and `grouped75.action(plan,alpha,z,c)` under the [C74 domain and exact output-scale conventions](../FracComplex/ARITHMETIC.md). Keep assertions enabled and use the default strict mode. The numerical library must respect ordinary API storage semantics, including distinct solution and correction arrays, unchanged inputs and valid aligned native arrays. The numerical values are verified. A [synthetic storage violation](../../work/cycle75/guard/alias.log) defeats an in-place residual check. [Installed SuperLU checks](../../work/cycle75/guard/storage.log) returned distinct owned arrays in all six tested configurations. Multiple calls reuse the [factor](../../work/cycle75/real/REAL.md), and every right-hand side and correction is checked afresh. There is no accuracy claim for library implementations that violate these storage assumptions.

## Held-out comparison

Median single-thread CPU over three fresh processes per method on each grid. Setup includes input validation, factor construction and release, substitutions, refinement, coordinate conversion and checking. The common workload is eight order-one shifts with source application. The mixed workload adds eight fractional and endpoint requests. The separate method is defined only on the common workload. Peak memory includes the interpreter.

| Grid | Method | Setup s | Common ms | Mixed ms | Peak MiB | First win vs separate |
|---|---|---:|---:|---:|---:|---:|
| 101×97 | Separate | .031 | 29.764 | — | 72.1 | — |
| | Six groups | .391 | 1.264 | 1.286 | 99.0 | 13 |
| | Clark | 1.271 | 1.501 | 1.579 | 112.0 | 44 |
| | Paired | 1.520 | 1.412 | 1.383 | 96.6 | 53 |
| 145×139 | Separate | .044 | 78.747 | — | 100.8 | — |
| | Six groups | .658 | 1.484 | 1.502 | 154.9 | 8 |
| | Clark | 2.956 | 2.252 | 2.347 | 180.1 | 39 |
| | Paired | 3.227 | 2.004 | 1.965 | 149.8 | 42 |

Individual grouped break-even counts ranged from **10 to 14** and **6 to 14**. Timing variation makes the long-run query ranking less certain. The grouped tables retain 9.12 and 18.73 MB versus 8.49 and 17.44 MB for paired. Grouped LU costs were .165 and .291 s, solve and residual-check medians together .153 and .258 s. This makes substitutions and checks nearly as important as LU. Six groups were fixed before the held-out test. These experiments do not select an optimal count.

The [new load generator](../../work/cycle75/held/generate75.py) includes a localized direction with more than $10^{13}$ cancellation in the raw columns and a broadband flux source. All 24 processes passed. Across 336 records, 112 distinct responses were checked individually with [256-bit reference enclosures](../../work/cycle74/reference/README.md), including the largest relative error over complex directions and an actual scaled application. The grouped maxima were below $5.07\,10^{-7}$ and $6.62\,10^{-7}$. The second maximum reached 99.1% of the all-order certificate. These are empirical checks at specific queries. The solver proof covers the admitted continuum.

See [freeze](FREEZE.sha256), [timing harness](bench75.py), [audit](audit75.py) and [results with repetitions](results/check.log).

# C78 · A checked fractional solver on strongly graded time grids

A single spatial table returned every time level of a half-order Caputo diffusion problem. In the largest test the plan reused **seven real factorizations** across orders and histories. The independent cached order-one march required 92. The table cost less from the first history in all three runs on that grid. The uniform-grid result favored a direct solve for short workloads.

## Scope

Use the [C75 spatial contract](../FracGrouped/README.md) for a real symmetric positive definite matrix $A$ and integer two-column load $B$. At zero initial data solve the discrete problem
$$
  (D_{1/2} + A^\alpha)Y = Bc,\quad
 0\le\alpha\le1,\qquad t_j=(j/N)^g
$$
where the two operators act in time and space respectively. Use the [L1 derivative](../../work/cycle77/fractional/L1.md), $1\le N\le2048$, integer $1\le g\le14$. The $N\times2$ history contains real or complex binary64 entries, with each nonzero real and imaginary component of magnitude in $[2^{-100},2^{100}]$. Interpret the returned field as the exact product of the rational scale and the array. For every prefix $r$, a successful certificate bounds
$$
 \left(\sum_{j\le r}\tau_j\|\widehat Y_j-Y_j\|_2^2\right)^{1/2}
 \ \le\ 10^{-6}
 \left(\sum_{j\le r}\tau_j\|Y_j\|_2^2\right)^{1/2},
 \qquad \tau_j=t_j-t_{j-1}.
$$
Zero prefixes are exact. A single isolated time level can have larger relative error. The bound excludes continuum discretization error and any manual rounding of the final scale.

~~~python
from fractions import Fraction
import caputo78

caputo78.prepare()
plan = caputo78.fit(A, B, 17, h, N, g)
answer = plan.evaluate(Fraction(2, 3), c)
print(answer.bound, answer.scale, answer.Y.shape)
~~~

Use [the frozen files](FREEZE.sha256), the C75 library and binary64 assumptions, unchanged data and plans, normal CPython execution with assertions, and serial access to the FLINT context. The code checks the proposed tolerance, roots, signs, arithmetic ranges, and spatial and temporal budgets. Failure or an exception supplies no answer. The spectral enclosure is part of the input contract.

## What changed

1. [C77](../FracPencil/README.md) gives a verified metric $H\preceq G\preceq C^2H$ making the time derivative accretive, with $H=\mathrm{diag}(\tau)$. The [C76 relative matrix and row lift](../../work/cycle76/nonnormal/LIFT.md) then costs $C$ in the physical norm. Causality lets us apply this full-grid bound to an arbitrary input prefix extended by zeros. We use a common metric for all orders. The [six-group fit](bank78.py) requests a scalar budget $7.25\,10^{-7}/C$.
2. [Stable time weights and triangular solve](../../work/cycle78/half/HALF.md) give a single temporal allowance $e=64uM$ for every site and prefix. $M$ bounds the physical norm of a positive triangular inverse at the smallest possible shift, one. The [widened kernel](wide78.c) retains normalized inputs through $2^{-780}$. The exact chart handles destructive cancellation before rounding. A separate $2^{-96}$ charge covers omitted terms and underflow.
3. If the endpoint distance test cannot support the application cost, use up to seven **evaluations of the existing table**. With exact chart $L$ and $X_v=(A+vI)^{-1}L$, a lower column distance on the computed response divided by $1+b$ is also a lower distance $s_{vj}$ on $X_v$. Here $b$ is the original spatial bound including assembly, already certified independently. For site $x_i$ use
$$
 \sigma_{ij}\ge\max_v s_{vj}\min\{\ell+v,\,x_i(1+v/h)\}.
$$
Here $\sigma_{ij}$ denotes the largest valid coordinate lower bound. The implementation selects the smaller of the total endpoint and probe charges. For $\chi=\sum_{ij}\|W_{ij}\|/\sigma_{ij}$, it charges $Cb$ plus a padded $C\chi[e+390uC+(2k+12)u]$ and the omission allowance. The [independent review](../../work/cycle78/skeptic/REVIEW.md) supplies the analytic row proof and rounding inequalities. This is a uniform implication under the numerical contract. The [independent field audit](../../work/cycle78/oracle/README.md) tests individual histories.

On the grading-14 [public stress case](results/pilot.jsonl) the original bound was $3.56\,10^{-6}$. Six [probes](results/rescue.jsonl) reduced $\chi$ from 462.01 to 54.02 and the total to just under $10^{-6}$. The reference upper bound was $2.68\,10^{-7}$. This is a public development test. None of the accepted held-out tables needed the probes. The [range controls](../../work/cycle78/skeptic/widecheck78.log) include an earlier valid input refused by the narrow range guard. The drop branch was exercised synthetically.

## Held-out comparison

[Protocol](PROTOCOL.md) · [Runner](bench78.py) · [Independent audit](audit78.py) · [Logs](results/audit.log) · [Inputs](../../work/cycle78/held/generate78.py) · [Direct solve](../../work/cycle78/separate/SEPARATE.md)

Three single-thread launches per arm, independent processes in rotated order. Times are medians of process CPU measurements in milliseconds. Query costs include mapping, all time solves, reconstruction and any checks. Mixed averages cover orders 1, 2/3 and 1/8 for the shared methods. The direct arms checked each history separately at order one. Peak RSS is in MiB including warmup.

| Grid, steps, power | Method | Setup | Order one | Mixed | Peak | First win |
|---|---|---:|---:|---:|---:|---:|
| 39×43, 64, 1 | Cached direct | 5.72 | 22.84 | — | 60.1 | — |
| | Grouped | 104.87 | 2.21 | 2.32 | 67.3 | 5 |
| | Clark | 319.98 | 3.11 | 2.93 | 69.0 | 16 |
| 39×43, 64, 10 | Cached direct | 283.66 | 16.58 | — | 130.8 | — |
| | Stream direct | 1.60 | 311.88 | — | 60.8 | — |
| | Grouped | 180.79 | 5.44 | 4.88 | 67.4 | 1 |
| | Clark | 513.15 | 4.14 | 5.18 | 69.4 | 19 |
| | Diagonal metric | 275.42 | 5.71 | 6.20 | 68.9 | 1 |
| 52×55, 92, 14 | Cached direct | 644.93 | 41.30 | — | 205.6 | — |
| | Stream direct | 1.01 | 994.14 | — | 63.4 | — |
| | Grouped | 141.35 | 4.33 | 6.40 | 74.3 | 1 |
| | Clark | 673.64 | 6.90 | 7.11 | 81.3 | 1 |
| | Diagonal metric | Refused | — | — | 61.4 | — |

First win compares setup plus an integer number of histories to the cheaper complete direct arm at that count. **Timing variation was substantial.** The grouped thresholds by repetition were 2, 4, 13 on the uniform grid, 18, 2, 1 at grading 10, and 1, 1, 1 at grading 14. The intermediate-grid first-history advantage is uncertain. The largest grid retained an estimated 112.1 MB of numeric data for the cached plan and 2.81 MB for grouped. Streaming saved storage and refactored in the query. Direct refinement was available and never needed. The diagonal control exhausted its degree cap in all three largest runs, using 62, 35 and 33 ms of CPU. Those failures have no break-even.

All **16,992 of 16,992** prefix comparisons passed across 234 recorded applications and 72 distinct fields. The maximum 192-bit audit upper bound was $3.33\,10^{-7}$. The first grid includes near-dependent sources with a cancellation direction $(31,-19)$. The second includes an interface load recovered by $(16,-9)$. Both operators are heterogeneous Kronecker sums. The audit uses this structure independently. The solver uses sparse matrices. There is no separate fractional-order timing claim or parallel scaling result.

For spatial dimension $n$, $k$ sites, and early block $m$, setup adds $O(m^3+N^2)$ to the spatial factorization, fit and checks, plus $O(nk)$ per optional probe. A full history costs $O(kN^2+nkN)$ with $O(N^2+nk)$ persistent numeric storage and $O(kN+nN)$ working and output storage. Long histories can make the dense time kernel a limitation.

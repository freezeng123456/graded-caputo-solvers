# C78 independent half-order L1 audit

The oracle encloses every prefix error for one supplied discrete trajectory. It imports the read-only [C76](../../cycle76/oracle/README.md) and [C74](../../cycle74/reference/README.md) reference helpers. The solver under test is absent from this calculation.

~~~python
from ref78 import Oracle
o = Oracle(w0, w1, B, bits=192)
upper = o.check(alpha, gamma, c, Y, scale=1)
lower = o.last_interval[:, 0]
~~~

The spatial matrix is \(A=17I+X\otimes I+I\otimes Z\) for positive integer weighted path Laplacians in row-major order. With \(n=(1+|w_0|)(1+|w_1|)\), use integer \(B\in\mathbb Z^{n\times2}\), binary64 \(c\) of shape \((N,2)\) and binary64 \(Y\) of shape \((n,N)\). Use integers or Fractions for \(0\le\alpha\le1\) and scale. The positive exponent \(\gamma\) also accepts binary64 as an exact input.

### Discrete target

Define \(t_j=(j/N)^\gamma\), \(\tau_j=t_j-t_{j-1}\), \(H=\operatorname{diag}(\tau)\). Start at zero and solve \((D+A^\alpha)y=Bc\) in time and space with the [C77 L1 matrix](../../cycle77/fractional/L1.md) at \(\beta=1/2\). In each row \(i\), let \(r_j=\sqrt{t_i-t_j}\), \(s_j=r_{j-1}+r_j\), \(C=2/\sqrt\pi\). Rationalizing the weights \(a_{ij}=C/s_j\) gives
\[
 D_{ii}=C/\sqrt{\tau_i},\qquad
 -D_{ij}=\frac{C(\tau_j+\tau_{j+1})}{s_js_{j+1}(r_{j-1}+r_{j+1})}
 \quad(j<i).
\]
The code evaluates these formulas in Arb on the mathematical grid. Grid or weight rounding in the tested implementation therefore enters the measured error.

### Inverse bound without accretivity

For \(p\ge1\) write \(K_p=(D+pI)^{-1}\). The positive diagonal, nonpositive off-diagonals and positive row sums \(a_{i1}\) of \(D\) imply
\(0\le K_p\le K_1\) entrywise by forward substitution, and \(K_p\mathbf1\le\mathbf1\). The same inequalities hold for a principal prefix. Compute \(x=(D+I)^{-T}\tau\) once by backward substitution. For any prefix \(m\), weighted Cauchy–Schwarz gives
\[
 \sum_{i\le m}\tau_i |(K_p v)_i|^2
 \le\sum_{i\le m}\tau_i\sum_{j\le i}(K_1)_{ij}|v_j|^2
 \le \left(\max_j x_j/\tau_j\right)\|v\|_{H,m}^2 .
\]
On strongly graded grids the last maximum can be very loose. A second bound follows from \((K_p)_{jj}\le\sqrt{\pi\tau_j}/2\). Subsequent entries of column \(j\) use nonnegative multiples of previous entries whose coefficients sum to at most one. Therefore
\[
 \left\|H^{1/2}K_p H^{-1/2}\right\|_2^2
 \le\sum_i \tau_i\sum_{j\le i}(K_p)_{ij}^2/\tau_j
 \le(\pi/4)\sum_i i\tau_i\le\pi N/4 .
\]
Use the smaller square-root bound \(G\), reported in `last_gain`. The full-grid bound holds for every prefix. This controls an absolute inverse norm. It does not establish accretivity in \(H\) or an unchanged relative transfer of a solver's scalar budget.

### Spatial defect and reported ratios

The checked tensor pair \(Q,S\) from C76 has \(S\succeq I\), \(\|QQ^T-I\|_2\le\delta\), \(\|A^\alpha Q-QS^\alpha\|_2\le\rho\). The latter follows from the C74 Frobenius residual via the divided differences of \(t^\alpha\) on \([1,\infty)\). Compute \(u=(D+S^\alpha)^{-1}Q^TBc\) with blocked triangular substitutions and \(z=Qu\). Applying the rate-wise bound to
\[
 (D+S^\alpha)(u-Q^T y)=(Q^T A^\alpha-S^\alpha Q^T)y
\]
gives \(\|z-y\|_{H,m}\le\epsilon\|y\|_{H,m}\), where \(\epsilon=\delta+\sqrt{1+\delta}\,G\rho\). This is `last_eps`. At \(\alpha=0\), solve directly in physical coordinates and set \(\epsilon=0\). For \(d=\|\mathrm{scale}\,Y-z\|_{H,m}/\|z\|_{H,m}\) return outward binary64 endpoints enclosing
\[
 \left[\max(0,(1-\epsilon)d-\epsilon),\ (1+\epsilon)d+\epsilon\right].
\]
Arb includes grid, history, reconstruction, scaling and norm errors. Exact integer source shearing and rational coefficients from C76 detect every identically zero forcing prefix. The corresponding exact target vanishes, so any nonzero scaled output on that prefix returns infinity. Mismatches also contribute on subsequent nonzero prefixes. Nonfinite inputs, unresolved positive grid spacings, failed spatial checks and unresolved denominators on known nonzero prefixes cause refusal. A ratio exceeding binary64 range yields an infinite upper endpoint.

### Tests and costs

Run each script from the project root with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=work/cycle63/deps work/venv/bin/python work/cycle78/oracle/SCRIPT.py`. Use one audit at a time per process because python-flint precision is global. The oracle caches the latest target by exact \((\alpha,\gamma,c)\). `setup_seconds` measures spatial construction. `last_seconds` includes `last_target_seconds`, zero for a cached target. The history costs \(O(nN^2)\) scalar operations with \(O(N^2+nN)\) temporary trajectory storage.

* `test_ref78.py` verified 4,080 prefix brackets against separate 640-bit physical space solves using direct L1 differences and increments. It covers \(\gamma=1,4/3,2,6,20\), endpoint and fractional orders, coefficient cancellation, exact dependence, subnormals and refused inputs.
* `bench_ref78.py` verified 2,160 prefix brackets on synthetic \(20\times23\) paths with 80 steps. Sources \(B_1=2^{54}B_0+\mathbf1\) cancel to a known constant mode. Direct 640-bit scalar solves confirmed every nonzero prefix fell on the intended side of \(7.5\times10^{-7}\) for perturbations \(7.49\) and \(7.51\) times \(10^{-7}\). Three trials each at \(\gamma=2,6,24\) gave pooled median setup 33 ms, target formation 124 ms and first field comparison 21 ms. These are auditor costs only. The logs are development checks and make no claim about held-out data or all solver queries.

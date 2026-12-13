# C76 independent backward Euler reference

Use `from ref76 import Oracle` with `PYTHONPATH=work/cycle63/deps:work/cycle76/oracle`. The reference loads the C74 path helpers from their original location. It imports no solver modules.

```python
o = Oracle(w0, w1, B, bits=192)
upper = o.check(alpha, tau, c, Y, scale)
lower = o.last_interval[:, 0]
```

The integer path weights are positive. Set \(n=(1+|w_0|)(1+|w_1|)\) in row-major tensor order and \(N=|\tau|\). Use integer \(B\) of shape \((n,2)\), binary64 \(c\) of shape \((N,2)\), and binary64 \(Y\) of shape \((n,N)\). Order \(0\le\alpha\le1\) and output scale (default 1) are integers or Fractions. Steps are exact powers of two in \([2^{-40},2^{10}]\) as binary64, integer or Fraction. Each entry of `upper` bounds the relative error of the actual scaled output on that prefix in the step-weighted norm. This audit covers only the supplied order, steps, inputs and output.

## Enclosure

For \(A=17I+X\otimes I+I\otimes Z\) use the [C74 residual checks](../../cycle74/reference/README.md) to obtain a candidate tensor transform \(Q\), a diagonal \(S\succeq I\), and bounds
\[
 \|I-QQ^T\|_2\le\delta,\qquad \|AQ-QS\|_F\le\rho.
\]
In the eigenbasis of \(A\), each entry of \(A^\alpha Q-QS^\alpha\) is the corresponding residual entry times a divided difference of \(t^\alpha\) on \([1,\infty)\), whose magnitude is at most one. Equal arguments give zero residual and zero power defect. Thus \(\|Q^T A^\alpha-S^\alpha Q^T\|_2\le\rho\).

For a chosen prefix \(1,\ldots,k\) let \(Dv_j=(v_j-v_{j-1})/\tau_j\), \(v_0=0\), with \(\|v\|_\tau^2=\sum_{j=1}^k\tau_j\|v_j\|_2^2\). Since
\[
 2\langle v,Dv\rangle_\tau=\|v_k\|_2^2+\sum_{j=1}^k\|v_j-v_{j-1}\|_2^2,
\]
the inverse of \(D+S^\alpha\) has weighted norm at most one. Solve the diagonal recurrence \((D+S^\alpha)u=Q^T Bc\) by Arb balls. The exact target satisfies \((D+A^\alpha)y=Bc\). Consequently
\[
 (D+S^\alpha)(u-Q^T y)=(Q^T A^\alpha-S^\alpha Q^T)y,
 \qquad
 \|Qu-y\|_\tau\le(\delta+\sqrt{1+\delta}\,\rho)\|y\|_\tau.
\]
Write \(\epsilon\) for the coefficient on the right. At order zero compute the recurrence directly in physical coordinates with \(\epsilon=0\). Using the reconstructed candidate \(z=Qu\) or its physical counterpart and \(d=\|\mathrm{scale}\,Y-z\|_\tau/\|z\|_\tau\), the true relative error lies between
\[
 \max(0,(1-\epsilon)d-\epsilon)
 \quad\text{and}\quad
 (1+\epsilon)d+\epsilon .
\]
No step-count or step-ratio factor enters this estimate. Arb encloses all computations including the norms. Both binary64 endpoints are checked against ball endpoints. Overflow of the endpoint range gives a vacuous upper bound. Unresolved spatial residuals or a nonpositive denominator on a known nonzero prefix cause refusal.

For exact cancellation, set \(a=B_0\), choose a pivot \(|a_i|=\max|a_j|\), and take \(q=B_{i1}/a_i\), or zero if \(a=0\). With \(q=p/d_0\), set \(h=d_0 B_1-pa\) in integers. Form both coefficients of \(Bc=a(c_0+qc_1)+h(c_1/d_0)\) in exact rational arithmetic before conversion to balls. Any nonzero columns in this representation are independent. A target prefix vanishes precisely when every forcing through it vanishes. Such prefixes return zero iff every scaled output so far is exactly zero. A mismatch returns infinity and still contributes to later errors.

## Reproducibility

Run each script from the project root with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=work/cycle63/deps work/venv/bin/python work/cycle76/oracle/SCRIPT.py`.

* `test_ref76.py` checks all 1,296 brackets against separate 640-bit dense solves on analytic fractional modes and heterogeneous integer operators. It exercises step jumps by \(2^{50}\), a \(2^{53}\) source shear, zero prefixes, dependent sources, subnormals and invalid inputs.
* `bench_ref76.py` checks 128 steps on 3,068 points with \(B_1=2^{54}B_0+\mathbf1\). Exact cancellation yields a constant mode with an independent scalar solution at order \(7/13\). Both sides of \(7.5\times10^{-7}\) are distinguished for deliberately perturbed fields. The log includes three repetitions, setup, target formation, comparison and peak process memory. All data are synthetic.

`setup_seconds` measures construction. `last_seconds` includes `last_target_seconds` for an uncached trajectory. Identical \((\alpha,\tau,c)\) reuses the last trajectory at \(O(nN)\) storage. `clear_cache()` releases it. As in C74, run one audit at a time per process because python-flint precision is process-global.

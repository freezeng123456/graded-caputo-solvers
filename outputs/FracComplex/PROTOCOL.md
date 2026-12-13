# C74 · A real table for complex fractional resolvents

Freeze before opening the two independently generated data files. SHA256 of the held-out manifest is `4fb15679e74fca29fc4ebb33d6aabb71452e563caeed750dee6e75047190a55e`. Grid sizes are 84×89 and 124×127. Each uses $A=17I+X\otimes I+I\otimes Y$ with positive integer path weights, $\|A\|_\infty\le 2^{28}$, two integer loads and an adversarial direction. The solver does not use separability. The independent audit may use it.

Require all-direction relative Euclidean error at most $10^{-6}$ for $(A^\alpha+zI)^{-1}Bc$, with $\alpha\in[0,1]$, $\Re z\ge0$ and each binary64 shift component of magnitude at most $2^{60}$. For direct solves restrict to the common disk $|z|\le2^{60}$ and $\alpha=1$. The returned pair has an exact rational coordinate map. Also time and check the actual application to a complex direction with a common exact scale. Supplied integer and binary64 components are interpreted exactly. Admission and floating-point assumptions follow C59.

* **ADI** uses one endpoint solve and a descending sequence of real filters.
* **Clark** uses an endpoint solve and independently shifted complex solves, one per conjugate pair of boundary poles. Real and imaginary parts give a rational Krylov basis.
* **Independent** uses the same endpoint and real sites as ADI with separately refined real solves. Use a two-part Cauchy matrix and compensated fit residual, because the ordinary check failed on the public development set.
* **Separate** uses a direct checked shifted solve for each order-one request. Use lattice reduction alone to avoid an extra endpoint factorization. Charge the compensation, correction and all-direction estimate each time.

Use the first even degree passing the implemented scalar selection test with budget $7.5\,10^{-7}$. All subsequent setup and evaluation errors must fit within the full tolerance. A refusal incurs its actual cost and has no certified break-even. No retuning on these grids. Store the cost and reason for every failed setup.

In three fresh single-thread processes per arm and grid, rotate the order of the arms. Exclude compilation, common warmup, raw input loading, hashing and result persistence. Include validation, chart selection, all shifts, residuals, verification and layout. Use eight matched order-one shifts, then eight additional orders and shifts for each shared table. Measure nine passes on the table, one on the direct method. Record the mean CPU per query including source application, process peak RSS, persistent array bytes, setup CPU and whole-run wall time. Compare median setup plus query count times median common-query cost. Report first winning integer against separate solves with repetition spread. The model assumes new queries of the same mix without result caching. Report the mixed-order rates separately.

Audit the captured responses against higher-precision independent spatial eigensystems after timings. Check each bitwise-distinct response on all complex mixtures, and its applied vector on the specified direction. Record failures to resolve references or close a bound. Keep raw files on disk.

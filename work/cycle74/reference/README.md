# C74 independent reference

Run `PYTHONPATH=work/cycle63/deps:work/cycle74/reference work/venv/bin/python work/cycle74/reference/test_ref74.py` from the project root. The auditor imports only NumPy and python-flint in addition to the standard library. The development scripts use generated data.

`Oracle(w0,w1,B,bits=256)` interprets positive integer path weights and an integer two-column full-rank load in row-major tensor order. With `f(s) = 1/(s^alpha + z)`:

* `check(alpha,z,Y,back)` encloses the worst relative Euclidean error of `Y back c` against `f(A) B c` for all nonzero complex coefficient pairs.
* `direction(alpha,z,v,scale,c)` checks the actual returned vector `scale v` for the supplied mixture, including rounding already present in `v`. This second check covers that mixture only.

Both return the upper endpoint and set `last_interval` to the outward binary64 bracket. Orders in [0,1], the back map and the output scale are integers or `Fraction` values. The shift and responses are exact binary64 or complex128 inputs. Mixture entries may also be exact integers or fractions. The audit certifies an individual query point. It does not extrapolate to other orders or shifts.

## Enclosure

Write `Q = Qx ⊗ Qy` and `S = diag(17 + x_i + y_j)`. An integer fixed-point tridiagonal QL iteration proposes the real path eigenpairs. Its rounding and deflation choices need no accuracy assumption. For each path, recompute in Arb

    dx ≥ ||I − Qx Qxᵀ||F
    rx ≥ ||X Qx − Qx diag(x)||F

and analogously for the second path. Assemble

    δ = dx + dy + dx dy                        ≥ ||I − Q Qᵀ||₂
    ρ = rx sqrt(m (1+dy)) + ry sqrt(n (1+dx)) ≥ ||A Q − Q S||F.

If `u` is a unit eigenvector for `θ`, then `||uᵀQ||₂ ≥ sqrt(1−δ)` and `||uᵀQ(θI−S)||₂ ≤ ρ`. Thus each true eigenvalue lies within `ρ/sqrt(1−δ)` of some candidate. The checker verifies `s ≥ 1` for all candidates and the true spectrum is at least 17. Since the power function has derivative bounded by 1 here, for

    p = min_s |s^alpha + z|
    t = p − ρ/sqrt(1−δ) > 0

the true denominators have magnitude at least `t`. In the exact eigenbasis of A, the entries of `f(A)Q − Q f(S)` are the corresponding entries of `AQ − QS` multiplied by divided differences bounded by `1/(pt)`. Equal arguments yield zero differences. Splitting off the factor `I − Q Qᵀ` therefore gives

    ||f(A) − Q f(S) Qᵀ||₂ ≤ (δ + ρ sqrt(1+δ)/p)/t.

No intra-path eigenvalue gap is required. At order zero the target is evaluated directly by scaling the original loads by `1/(1+z)`.

The exact rational shear `C = [[1,−q],[0,1]]`, `q = (B₀ᵀB₁)/(B₀ᵀB₀)`, first orthogonalizes the input. Integer arithmetic forms the second reduced column before division. Evaluate `U = Q f(S) Qᵀ B C` by separated transforms in complex balls, padding each entry by the operator bound times that column's source norm. In these coordinates the exact target lies in U. For `E = Y back C − U`, compute `G = U*U` and `H = E*E`. A triangular congruence followed by diagonal normalization makes G the identity. The explicit largest eigenvalue of the transformed Hermitian H gives the squared worst error. Positive pivots are mandatory. Direction checks use `U C⁻¹ c` and the norm ratio directly.

## Limits and cost accounting

The context precision is process-global. Use one audit at a time per process. Default precision is 256 bits with 224-bit proposals and a 448-bit scalar QL recurrence. Input rank loss, unresolved path residuals, singular or unresolved shifts, ambiguous target positivity, nonfinite data or failed endpoint conversion cause refusal. An unusually narrow separation or large cancellation may require more precision. The implementation relies on python-flint 0.6.0 ball enclosures. Python floats enter as exact dyadic values. Outward conversion is rechecked against the Arb endpoints.

`setup_seconds` measures construction and `target_seconds[(alpha,z)]` records the first target build per key. Each first check includes this target construction. Cached targets persist until `clear_cache()` or object disposal. Time cached checks separately and avoid adding target time twice.

The 640-bit checks in `test_ref74.py` use analytic four-mode transforms and dense shifted solves, then the direct characteristic polynomial on the original near-dependent columns. All 82 brackets contained those independent reference enclosures. `benchref.py` measures synthetic costs with deliberately approximate responses. Its error values describe those synthetic vectors only.

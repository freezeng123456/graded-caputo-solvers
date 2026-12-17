# v7 General Certified Baselines, Large-Scale 2D/3D & Independent Red-Team Audit Report

## 1. Execution Protocol & Independent Red-Team Audit Summary

All benchmarks were executed in locked single-thread BLAS mode
(`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`, Python 3.11 / NumPy
2.1.3 / SciPy 1.15.2) and audited by an independent Red-Team Numerical
Auditor subagent:

- **Round 1 Audit (`FAIL`)**: Independently uncovered 4 mathematical
  gaps — (1) branch-and-bound pruning discarded pruned interval upper
  bounds, (2) `_solve_m_matrix_bound` for $N>512$ scaled SOE weights by
  $(1-\varepsilon)$ and underestimated decaying/impulse steps, (3)
  one-way SOE mode retirement failed on non-monotone meshes (causing
  false certification on Case C4), and (4) `certify_spectral_enclosure`
  lacked a Sylvester global $\lambda_{\min}$ proof + `u0_orth` residual
  term — plus incremental-enrichment and B4-fairness bottlenecks.
- **Round 2 Fixes & Re-Audit (`PASS`)**: All 6 mandatory fixes were
  implemented (tracked `pruned_ub`, provable M-matrix row-sum majorant
  $\max_{j\le k}\mathrm{trunc}_j / \lambda_{\mathrm{lo}}^s$ for
  $N>512$, `is_monotone` guard + `dt_min = min(tau[1:])`, zero-pivot
  Sylvester `splu` check for $A - \lambda_{\mathrm{lo}} I \succ 0$,
  explicit `a1 * ||u0 - Q Q^T u0||_2` residual term, incremental
  zero-LU basis enrichment, and true residual `||B - A @ X||_F` in
  batched 3D MG-PCG). The independent auditor re-ran all 4
  counterexamples and its 7-case (19-check) unseen OOD stress test:
  **0/4 B&B violations, 0/600 M-matrix violations, Sylvester check
  passed on the adversarial $\mathbf{1}^\perp$ matrix, and 19/19 OOD
  checks valid and certified $\le 10^{-6}$**.

## 2. Suite 5A: Large-Scale 2D Non-Separable Scaling ($64^2, 128^2$)

Discontinuous 100:1 SPD operator, $\alpha = 0.2, g = 9, N = 64,
u_0 \ne 0$, comparing **v7 General Certified** vs **B3 Fast SOE-L1
($s=1$ only)** and **B4 Per-$s$ BURA/RKSM (uncertified, fair setup
separation)**:

| 2D Grid (DoFs / $\kappa$) | B4 3-ord / 20-q (ms, LU) | v7 3-ord / 20-q (ms, LU) | Speedup (3-ord / 20-q) | v7 Cert & $s=1$ Diff vs B3 |
| :--- | :--- | :--- | :--- | :--- |
| $64^2$ (4,096 / 88k) | 699.1 / 4551.3 (73 / 480) | 746.9 / 1933.7 (42 / 42) | 0.94x / **2.35x** | 20/20 PASS (`2.27e-8`) |
| $128^2$ (16,384 / 200k) | 3709.1 / 24229.5 (76 / 500) | 8527.7 / 13873.4 (43 / 43) | 0.43x / **1.75x** | 20/20 PASS (`5.50e-9`) |

## 3. Suite 5B: 3D Non-Separable Discontinuous Diffusion ($15^3, 19^3$)

3D 25:1 discontinuous inclusion + smooth variation, $\alpha = 0.2,
g = 9, N = 64, u_0 \ne 0$, comparing **v7 Direct 3D `splu`** vs
**v7 Batched Shifted Geometric MG-PCG (0 fine-grid LUs)** across all 3
orders $s \in \{1, 2/3, 1/8\}$:

| 3D Grid (DoFs) | 1x 3D `splu` | v7 `splu` 3-ord (ms / LU) | v7 MG-PCG 3-ord (ms / Fine LU) | MG Cert & Diff vs `splu` |
| :--- | :--- | :--- | :--- | :--- |
| $15^3$ (3,375) | 33.24 ms | 1205.64 / 20 | 1348.72 / **0** (0.89x) | **PASS** (`7.63e-7`, diff `6.91e-8`) |
| $19^3$ (6,859) | 161.85 ms | 6131.55 / 20 | **5011.84 / 0 (1.22x)** | **PASS** (`3.65e-7`, diff `6.18e-8`) |

## 4. Suite 4 Updated Multi-Query Continuous-$s$ Inversion ($32^2, Q=50$)

Under the re-audited fair timing and Sylvester-certified enclosure:
- **v7 General Certified**: `105.29 ms` setup (`23` real LUs),
  `14.84 ms/query`, `847.09 ms` total for 50 queries, **`50/50` PASS**.
- **B4 Per-$s$ BURA/RKSM**: `2,749.40 ms` (`1,050` real LUs).
- **Measured speedup**: **3.25x** at $Q=50$ (**3.69x** projected at
  $Q=2{,}000$ MCMC, **45.7x** fewer sparse LUs).

## 5. Explicit Honest Caveats (From Independent Red-Team Audit)

1. **3D MG spectral lower bound**: Unlike the 2D/3D LU solver (which
   proves $A - \lambda_{\mathrm{lo}} I \succ 0$ via Sylvester zero-pivot
   `LDL^T`), the fine-LU-free 3D MG solver estimates $\lambda_{\mathrm{lo}}$
   via 15 random-seed MG-PCG inverse power iterations + Krylov-Bogoliubov
   residual (`rq - res_ev`), which is empirically tight on elliptic PDEs
   but not a Sylvester global proof without a fine factorization.
2. **SOE kernel error check**: Mixed-DE SOE `max_rel_err` is checked on
   a 2,000-point geometric grid with a `1.1x` safety factor rather than
   continuous interval arithmetic.
3. **2D break-even regime**: Because `v7` precomputes `resolvent_AQ`
   and runs reference-free QR certification while B4 is uncertified, `v7`
   is slower than B4 at $Q=3$ on $128^2$ (`0.43x`) and wins in the
   multi-query regime ($Q \ge 20$: `1.75x–3.25x`, $10\times$–$45\times$
   fewer sparse factorizations).
4. **Full Suites 1–4 raw numbers** are preserved in `results.json`;
   Suite 5 raw numbers are preserved in `results_large_scale_3d.json`.

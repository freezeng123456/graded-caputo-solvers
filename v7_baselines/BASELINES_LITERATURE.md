# v7 Literature-Backed Baseline Specification (`graded-caputo-solvers`)

Every baseline in `v7_baselines/` corresponds to a published peer-reviewed
method in computational mathematics, evaluated under one fair protocol:
locked single-thread BLAS, identical problem inputs $(A, M, \alpha, s,
u_0, F, \{t_k\})$, identical target tolerance $\text{tol}$, end-to-end
timing (setup + solve + reconstruction + certification), and strict
`FAIL_UNCERTIFIED` rejection whenever a method cannot certify the target
accuracy without access to a reference solution.

## Baseline Matrix & Literature Support

| ID | Baseline Name | Primary Published References | Role in Benchmark |
| :--- | :--- | :--- | :--- |
| **B1** | Exact Reference Oracle (`2D DST-I` / dense `eigh`) | Stynes, O'Riordan & Gracia, *SIAM J. Numer. Anal.* 55(2):1057–1079, 2017 | Offline ground truth for exact discrete L1 error; demarcates separable DST-optimal regime |
| **B2** | Direct Sparse Graded L1 (`Direct-L1-spsolve`) | Stynes, O'Riordan & Gracia, *SIAM J. Numer. Anal.* 55(2):1057–1079, 2017 | Textbook $s=1$ & small-$N$ floor; checks for fixed-overhead inversion |
| **B3** | Fast Graded SOE-L1 + Grouped Shifted LU-PCG (`Fast-L1-SOE`) | Jiang, Zhang, Zhang & Zhang, *Commun. Comput. Phys.* 21(3):650–678, 2017; Zhu & Xu, *SIAM J. Numer. Anal.* 57(6):2829–2854, 2019 | Strongest published $s=1$ fast graded time-stepper for non-separable operators |
| **B4a** | Per-$s$ Contour Rational Quadrature + SOE-L1 (`Per-s-HHT-SOE`) | Hale, Higham & Trefethen, *SIAM J. Numer. Anal.* 46(5):2505–2523, 2008 | Published contour-integral $A^s$ SOTA baseline (requires complex LU per shift) |
| **B4b** | Per-$s$ Real-Pole Rational Approximation + SOE-L1 (`Per-s-BURA-SOE`) | Harizanov, Lazarov, Margenov et al., *Numer. Linear Algebra Appl.* 25(5):e2167, 2018; *Comput. Math. Appl.* 80(2):316–331, 2020; Hofreither, *Numer. Algorithms* 88:365–388, 2021 | #1 external space-fractional $A^s$ competitor; poles tuned per $s$ without cross-$s$ table reuse |
| **B5a** | Block Polynomial Krylov (`Block-Poly-Krylov`) | Saad, *SIAM J. Numer. Anal.* 29(1):209–228, 1992 | Zero-LU subspace baseline; tests failure on high-contrast / stiff operators |
| **B5b** | Per-$s$ Adaptive Rational Krylov (`Per-s-RKSM`) | Güttel, *GAMM-Mitt.* 36(1):8–31, 2013; Massei & Robol, *Numer. Linear Algebra Appl.* 28(4):e2365, 2021 | Subspace ablation isolating cross-$s$ shared real-shift table reuse |
| **B6** | Diagonal vs. Localized Schur Time-Metric Repair | Repo C77 (`work/cycle77/fractional/L1.md` & `metric/LOCAL.md`) | Theoretical ablation proving why diagonal reweighting fails at strong grading $g=(2-\alpha)/\alpha$ |

## Anti-Hardcoding Generality Rules

1. **No hard-coded shift counts or pole lists**: Shifts are derived
   automatically from certified spectral enclosure $[\underline{\lambda},
   \overline{\lambda}]$ and target tolerance $\text{tol}$, with adaptive
   enrichment if certification is not yet satisfied.
2. **No hard-coded spectral bounds**: $[\underline{\lambda},
   \overline{\lambda}]$ is computed for any SPD operator $A$ via
   Gershgorin upper bound + shift-invert certified residual lower bound.
3. **No hard-coded quadrature subinterval counts**: Continuous-interval
   rational error bounds use adaptive branch-and-bound bisection until the
   relative gap between lower and upper bounds is below $1\%$.
4. **No hard-coded $\alpha$, $u_0$, $s$, or SOE mode count**: Arbitrary
   $\alpha \in (0,1)$, continuous $s \in (0,1]$, non-zero $u_0$, general
   nondecreasing grids $\{t_k\}$, and tolerance-driven positive SOE.

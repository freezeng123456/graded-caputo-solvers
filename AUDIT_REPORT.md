# Code & Mathematical Proof Audit — `graded-caputo-solvers`

**Audit Date:** 2026-12-13  
**Target Journals Assessed:** SISC (Primary), JCP (Secondary)  
**Overall Verdict:** **SISC Moderate Candidate (Needs Larger Grids, Higher $N$, and $O(N\log N)$ Time-Stepping Comparison)**

## 1. Automated Integrity & Verification Checks
- `shasum -a 256 -c RESEARCH.sha256`: **PASS**
- Python syntax (`py_compile`, 76 files) & C syntax (`clang -fsyntax-only`, 12 files): **PASS**
- `python3 -B verify.py`: **PASS** (72 fields, 16,992 prefix comparisons, max audit upper endpoint $3.33 \times 10^{-7}$; strict wins at 5, 1, 1 histories for grading powers 1, 10, 14).

## 2. Mathematical Proof Audit
- **Strengths:** Explicitly addressing grading-induced spatial error amplification via a localized early-block time-metric repair (`metric(N, g)`) and certifying prefix-accumulated step-weighted Euclidean error ($\le 10^{-6}$) is solid numerical analysis.
- **Key Gaps & Referee Risks:**
  1. **Fixed Half-Order Time Derivative ($\beta = 1/2$):** `caputo78.py` hard-codes `F(1, 2)`. SISC/JCP referees will expect general Caputo orders $\beta \in (0, 1)$.
  2. **Quadratic Temporal Cost ($O(N^2)$):** The README acknowledges that the dense temporal calculation remains quadratic in step count $N$. On graded grids, fast sum-of-exponentials (SOE) L1 schemes (Jiang–Zhang–Zhang–Zhang 2017, SISC) achieve $O(N \log N)$ time complexity—yet no SOE-L1 baseline is compared.
  3. **Order-One-Only Timing Comparison:** Direct timing comparisons only cover spatial order $\alpha = 1$, whereas multi-order spatial reuse is the claimed advantage.

## 3. Code & Numerical Experiment Audit (`outputs/FracL1/caputo78.py`)
- **Hard-coded Limits:** `fit()` enforces `1 <= N <= 2048` and `1 <= g <= 14`, and `evaluate()` rejects entries outside `[2**-100, 2**100]`.
- **Small Spatial Grids:** Held-out benchmarks use $39 \times 43$ ($1{,}677$ DoFs, $N=64$) and $52 \times 55$ ($2{,}860$ DoFs, $N=92$), far below modern SISC/JCP 2D/3D PDE scales.
- **Silent Fallback in `metric()`:** `except (ArithmeticError, ValueError, ZeroDivisionError): pass` silently falls back to `'diagonal'` without logging diagnostics.

## 4. Actionable Recommendations
1. Generalize from $\beta = 1/2$ to arbitrary $\beta \in (0, 1)$ and benchmark against SOE-L1 on graded grids for $N \ge 10^3$ and spatial DoFs $\ge 10^5$.
2. Add multi-order ($\alpha \in (0, 1)$) timing baselines and explicit logging when `metric()` falls back from `'local'` to `'diagonal'`.

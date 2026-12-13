# Graded-grid Caputo diffusion solvers

**Internal AI-assisted research draft.** The mathematical arguments, implementation and numerical evidence are available for review. Independent peer review and literature priority checks remain open.

The [solver](outputs/FracL1/README.md) computes every state of the discrete half-order Caputo diffusion equation from zero initial conditions on a power-graded time grid. A single table serves different spatial fractional orders and histories of two fixed spatial loads. On the most strongly graded test, it reused **seven real factorizations** where a cached direct march needed 92.

## Why the time grid matters

Grading can amplify a small spatial approximation error. The [time-pencil analysis](outputs/FracPencil/README.md) develops a sharp bound given the pole list and a [localized repair](work/cycle77/metric/LOCAL.md) of the time metric. The repair changes the early block and accounts for omitted couplings. The [L1 column estimate](work/cycle77/fractional/L1.md), [pole-list proof](work/cycle77/skeptic/POLES.md) and [arithmetic review](work/cycle78/skeptic/REVIEW.md) describe the assumptions.

An accepted answer certifies at most 10⁻⁶ relative error in the step-weighted Euclidean norm accumulated over each time prefix. The reference is the **discrete** solution. A single time level can have a larger relative error. Spatial and time discretization errors against the continuum PDE remain outside this guarantee. The output scale must be interpreted exactly.

## Held-out results

Each row compares the grouped solver with the cheaper complete direct method at the same number of order-one histories. Three fresh single-thread launches were used per method. The crossover uses the median setup CPU time plus the history count times the median launch mean query CPU time.

| Grid | Steps | Grading power | Grouped setup (ms) | Grouped query (ms) | First strict win (histories) |
|---|---:|---:|---:|---:|---:|
| 39 × 43 | 64 | 1 | 104.87 | 2.21 | 5 |
| 39 × 43 | 64 | 10 | 180.79 | 5.44 | 1 |
| 52 × 55 | 92 | 14 | 141.35 | 4.33 | 1 |

The grading-10 crossover ranged from 1 to 18 histories. On the grading-14 grid it was one history in every launch. The diagonal-metric comparator reached its degree cap in all three grading-14 trials and was excluded from the timing ranking. The uniform-grid direct solver remained attractive for short runs.

The [192-bit audit](work/cycle78/oracle/README.md) used the two test operators’ separable structure to check 72 distinct fields. All 16,992 prefix comparisons across 234 recorded applications passed, with a maximum upper endpoint of 3.33 × 10⁻⁷. Repetitions share field digests. The tests cover spatial orders 1, 2/3 and 1/8. The direct timing comparison covers order one only. No multicore speedup has been established, and the dense temporal calculation still has quadratic cost in the step count.

Read the [frozen protocol](outputs/FracL1/PROTOCOL.md), [recorded timings and checks](outputs/FracL1/results/audit.log) and [individual launches](outputs/FracL1/results/held/) alongside the [solver code](outputs/FracL1/caputo78.py).

## Verification

Run `python3 -B verify.py` at the repository root. This standard-library check verifies the frozen source hashes, matches audit entries with recorded calls, checks error bounds and refusals, and recomputes the first strict wins. It uses the saved audit intervals.

To regenerate the inputs and replay the numerical work, use an isolated Python 3.9 environment, a C11 compiler available as `cc` and the [recorded packages](requirements.txt). The original runs used macOS on Apple silicon. Leave assertions enabled and restrict numerical libraries to one thread.

```sh
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B rebuild_inputs.py
python3 -B outputs/FracL1/audit78.py cost
```

For a fresh solver run and independent field audit, continue in a **disposable copy**. The runner skips existing records, so preserve the old ones separately.

```sh
cd outputs/FracL1
mv results recorded-results
mkdir results
python3 -Bu bench78.py
python3 -Bu audit78.py
```

The source tree keeps the cycle numbers used in the proofs and relative imports. The synthetic input generator checks its output against the archived SHA-256 manifest. Large numerical arrays, compiled libraries and environments are omitted. Supporting studies supply the mathematical and computational dependencies for this experiment.

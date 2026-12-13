# C76 · Full states on nonuniform time grids

Before inspecting inputs hash the methods, this protocol and timing harness. The independent manifest has SHA256 `baf2230788d847a1126780a77aa3b454fcc461295c1a051cbb3d2bda9c823f58`. Use the C74 spatial contract and C75 coordinate and storage requirements. Each grid has $A=17I+X\otimes I+I\otimes Y$ with heterogeneous positive integer edge weights. Timed methods take the assembled spatial matrix. Only the independent reference may assume separability.

Given $y_0=0$, return all states solving
$$
 y_j=(I+\tau_j A^\alpha)^{-1}(y_{j-1}+\tau_j Bc_j).
$$
For **every prefix** $1\le r\le N$, require
$$
 \sum_{j\le r}\tau_j\|\widehat y_j-y_j\|^2
 \le 10^{-12}\sum_{j\le r}\tau_j\|y_j\|^2 .
$$
Return exactly zero on zero prefixes. Count the exact output scale as part of the answer. Use dyadic power-of-two steps between $2^{-40}$ and $2^{10}$. Every represented nonzero input component has magnitude from $2^{-100}$ through $2^{100}$. For the shared methods require nonzero normalized chart entries of magnitude at least $2^{-320}$. Refuse unsupported histories. The 53×59 and 75×77 grids have 96 and 192 steps respectively. Each uses three distinct real histories. Orders are $1,2/3,1/8$.

* **Scan** uses the six-group C75 spatial table and an inclusive affine tree. Use the grid check with a single-word scan, switching to two-word arithmetic if necessary.
* **Serial** uses the same table with a serial scalar filter and its own checked fallback. The full spatial reconstruction is identical.
* **Clark** uses the C74 boundary-pole table, guarded for a positive scalar budget, with the same scan rule.
* **March** uses an independent order-one sparse march, retaining one LU per distinct step, checking actual weighted prefixes and correcting when required. Compare it only on the common order-one histories.

Require the all-order estimates before field reconstruction for the shared methods. Preserve refusals. Use three fresh single-thread processes per arm and grid in rotating order. Within each process time each table query three times and the march once. Require bitwise equality across repeated table calls. Include validation, factorization, certification, chart work, solver selection, corrections and output construction. Exclude imports, compilation, input assembly, small common warmup, hashing and saving. Store the CPU and wall times and peak process RSS. Keep one copy per distinct field. Use median setup CPU and median process-mean query CPU in the integer break-even calculation assuming a fixed time grid and new histories. Report repetition range and mixed-order results separately. Single-thread measurements do not establish parallel scaling.

After timing, compare every distinct response and all prefixes with an independent 192-bit modal enclosure. Repeat only unresolved references at higher precision. Report failures and all decision thresholds. Preserve the individual guards, timings and raw fields on disk.

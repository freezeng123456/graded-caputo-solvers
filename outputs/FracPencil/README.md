# C77 · How much can a nonnormal time discretization amplify spatial error?

The [C76 lift](../../work/cycle76/nonnormal/LIFT.md) applies an analytic relative-error matrix to a time pencil. When that pencil is noncontractive, knowing the allowed poles still gives an exact worst-case test. On graded L1 grids the expensive part can be restricted to a small, initial set of time steps. These are exact discrete operator estimates. [C78](../FracL1/README.md) adds checks for arithmetic.

## Sharp result for a prescribed denominator

Allow any proper rational matrix bounded by one in operator norm on the right half-plane, with poles among $-p_j$ at the listed multiplicities, $p_j>0$. Define $C_j=(K+p_jM)^{-1}(K-p_jM)$ for a pencil with all these inverses. For time norm $G\succ0$ the exact largest squared gain is the least $t$ such that
$$
 H_0=t G,\quad H_k=G,\quad H_{j-1}\succeq H_j,\quad
 H_{j-1}\succeq C_j^* H_j C_j .
$$
This includes unused poles. A particular spatial interpolant can have much smaller error. A full proof, the matching covariance maximization, and a two-time counterexample are in [POLES](../../work/cycle77/skeptic/POLES.md). Each factor splits a vector into orthogonal spatial components propagated by identity and by $C_j$. Maximize the resulting energy over all positive covariance splits. Completing a bounded transfer to an isometry on the boundary gives the converse. Spatial dimension equal to the time dimension suffices.

For $K=\left(\begin{smallmatrix}4&16\\0&8\end{smallmatrix}\right)$, $M=G=I$, $p=(1,2)$, the squared gain is exactly $41/25$ and every scalar transfer gives a strictly smaller answer. The [numerical cross-check](results/small-final.log) brackets the norm between 1.28062484745 and 1.28062484750. [chain77.py](chain77.py) treats the conic solver as a proposal. Arb checks repaired upper inequalities and a feasible lower covariance path. This implementation is for real data.

## The graded L1 application

On $t_j=T(j/N)^\gamma$, use physical squared norm $\sum_j (t_j-t_{j-1})|v_j|^2$. The [column estimate](../../work/cycle77/fractional/L1.md) proves accretivity at every prefix for $1\le\gamma\le2$ and every order $0<\beta<1$. For larger fixed $\gamma$ only $O(\gamma)$ early diagonal weights may need repair. The [localized construction](../../work/cycle77/metric/LOCAL.md) subtracts an upper bound on omitted couplings from the leading diagonal. In physical orthonormal coordinates it gives $D+D^*\succeq K_m\oplus0$ for the scaled L1 derivative. Choose $R\succeq0$ with $K_m+R\succeq0$. Solve $D_m^*W+WD_m=R$ on the early block and extend $W$ by zeros. The metric $I+W$ works for every positive pole. Positivity follows by integrating $e^{-D_m^*s}R e^{-D_ms}$.

[The short chain](prefix77.py) uses this same bound on omitted rows in the two matrix inequalities separately at each pole. The work is $O(km^3)$ and the running matrix storage is $O(m^2)$ for a streamed list. No dense $N$-row operator is used in the short chain. Restrict a causal output in the physical norm after extending its input prefix by zero. This preserves the guarantee on every prefix, even with a nondiagonal metric.

For $\gamma=10$, $\beta=1/2$, $T=1$ and 58 grouped spatial sites on $[17,2^{28}]$ taken at spatial order one, the [checked bounds](results/prefix.jsonl) used $m=9$. Entries below round up.

| Steps | Diagonal | Common metric | Complementary product | Short chain |
|---:|---:|---:|---:|---:|
| 32 | 34.636 | 1.29276 | 1.29276 | 1.25884 |
| 128 | 34.636 | 1.29276 | 1.26442 | 1.16976 |
| 512 | 34.636 | 1.29276 | 1.00833 | 1.000679 |
| 2048 | 34.636 | 1.29276 | 1.000010 | 1.000000664 |

When a fixed prefix fails accretivity the [sharp excess](../../work/cycle77/defect/SHARP.md) of the squared universal gain over one is
$$
 \Theta_{\gamma,\beta}\left(\min\{1,\sum_j \min(p_j/Z,Z/p_j)\}\right),
 \qquad Z=N^{\gamma\beta}/T^\beta .
$$
For fixed poles it therefore decays as $N^{-\gamma\beta}$. Refining the spatial discretization simultaneously can prevent that decay. A pole list containing just $Z$ suffices. The [literature note](../../work/cycle77/prior/NOTE.md) distinguishes positivity of the L1 increment kernel from this physical energy inequality. Priority is open.

Run `chain77.py` for small sharp tests and `prefix77.py` for the leading blocks using the workspace Python environment with NumPy, SciPy, Clarabel and python-flint. [Frozen files](FREEZE.sha256). The [nonuniform wave study](../../work/cycle77/wave/WAVE.md) identifies where full-field rank becomes a stronger barrier than pole count.

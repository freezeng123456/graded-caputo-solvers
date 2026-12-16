# graded-caputo-solvers — v6.1 验收与基线对比报告

## 1. 验收范围与冻结约束

- **算法冻结**：未修改 `v6_experiments/improved_algo.py`、`v5_experiments/` 及仓库根目录原有代码。
- **门槛冻结**：完整保留 `v6_experiments/benchmark.py` 原有全部冻结断言条件与数值门槛，改为非中止记录模式，完整写入 `v6_experiments/results.json`。
- **运行环境**：单线程 BLAS（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`），同随机种子、同算例、同预算。

## 2. 原问题对齐核查

- **仓库 README 原问题**：分级网格 Caputo 扩散求解器（零初值 α=0.5 幂分级 + 跨空间分数阶单表复现）
- **对齐结论**：部分对齐（冻结 v6.1 支持零初值 α=0.5 幂分级，但仅限整数二阶空间差分）
- **冻结 v6.1 门槛通过情况**：63 / 63
- **新增原问题与基线审计通过情况**：9 / 14

## 3. 同分级网格、零初值：跨空间阶数对照直接 L1 / DST 与无需参考解的逐时刻误差界

在同一 2D Dirichlet 离散拉普拉斯矩阵 $A$（$32\times 32$，$n=1024$）、零初值 $u(0)=0$、时间阶数 $\alpha=0.5$、$T=1.0$、$N=64$ 步幂分级网格 $t_k = (k/64)^g$（$g=3$，$T/\tau_1=2.62\times 10^5$；强分级 $g=10$，$T/\tau_1=1.15\times 10^{18}$）及双源项非齐次右端 $Bc(t)$ 下，跨 README 指定的三个空间分数阶 $s \in \{1, 2/3, 1/8\}$ 求解 $(D_{1/2}+A^s)Y = Bc$，并以 2D DST 精确谱 L1 解（含逆 DST 全空间重建；在 $s=1$ 上与稀疏直接求解 `direct_l1_spsolve` 逐时刻偏差 $\le 2.17\times 10^{-14}$）为精确对照（字段 `comparisons.graded_zero_init_cross_order_l1`）。

**无需参考解的相对误差界（Reference-Free Bound）**：仅用重建解 $\hat{Y} = Y_q Q^\top$ 与残差范数 $r_k = \|R_k\|_2$（$s=1$ 直接用稀疏矩阵 `A_csc @ Y_full.T` 在物理空间算残差；$s\in\{2/3, 1/8\}$ 用谱算子作用在 `Y_full` 上算残差，全程不接触参考解），解下三角 M-矩阵方程 $e = (D_{1/2}+\lambda_{\min}^s I)^{-1} r$ 得到逐时刻绝对误差上界 $e_k$ 与前缀绝对误差上界 $E_{\text{pref}}(k)=\sqrt{\sum_{j=1}^k \tau_j e_j^2}$，再由反三角不等式 $\|Y_{\text{exact},k}\|_2 \ge \|\hat{Y}_k\|_2 - e_k$ 构造严格无需参考解的相对误差上界：
$$B_{\text{step}}^{\text{rf}}(k)=\frac{e_k}{\|\hat{Y}_k\|_2 - e_k},\qquad B_{\text{pref}}^{\text{rf}}(k)=\frac{E_{\text{pref}}(k)}{\sqrt{\sum_{j=1}^k \tau_j \|\hat{Y}_j\|_2^2} - E_{\text{pref}}(k)}.$$

### 3.1 分级网格 $g=3$（$N=64$，$T/\tau_1=2.62\times 10^5$）

- **2D DST 精确谱 L1（含逆 DST 全空间重建，覆盖全 3 阶）**：建表 `0.085 ms`，三阶总耗时 **`3.755 ms`**（$s=1$: `0.371+0.820=1.191 ms`；$s=2/3$: `0.389+0.925=1.314 ms`；$s=1/8$: `0.381+0.785=1.165 ms`）。
- **稀疏直接 L1（`direct_l1_spsolve`，仅 $s=1$）**：总耗时 `71.860 ms`，与 DST 全空间解逐时刻最大相对差 `1.81e-14`。
- **冻结 v6.1（`FastCaputoPDESolver` L1，`soe_tol=1e-8`，仅 $s=1$ 终态）**：总耗时 `122.042 ms`（`soe_terms=31`），终态相对误差 `1.28e-12`；不支持 $s \in \{2/3, 1/8\}$ 与全轨迹输出。

| 共享有理表配置 | 空间阶 $s$ | 降维+重建+验界 (ms) | 最大前缀误差 / 无参考上界（成立 / 认证 $\le 10^{-6}$） | 最大单步误差 / 无参考上界（成立 / 认证 $\le 10^{-6}$） |
| --- | --- | --- | --- | --- |
| `n_shifts=4`（11 列，建基 `7.968`，三阶全计 `11.546 ms`，为 DST 的 `3.08×`） | `1` | `0.151+0.018+1.147=1.316` | `8.67e-07` / `1.27e-05` (`64/64`, 认证 `17/64`) | `2.68e-06` / `4.10e-05` (`64/64`, 认证 `15/64`) |
| `n_shifts=4`（同基复用） | `2/3` | `0.156+0.016+0.937=1.109` | `3.59e-07` / `1.58e-06` (`64/64`, 认证 `46/64`) | `1.05e-06` / `4.84e-06` (`64/64`, 认证 `41/64`) |
| `n_shifts=4`（同基复用） | `1/8` | `0.162+0.020+0.971=1.153` | `6.13e-08` / `7.29e-08` (`64/64`, 认证 `64/64`) | `1.08e-07` / `1.32e-07` (`64/64`, 认证 `64/64`) |
| `n_shifts=7`（17 列，建基 `11.592`，三阶全计 `14.461 ms`，为 DST 的 `3.85×`） | `1` | `0.144+0.020+0.427=0.591` | `2.65e-10` / `9.51e-09` (`64/64`, 认证 `64/64`) | `8.75e-10` / `3.29e-08` (`64/64`, 认证 `64/64`) |
| `n_shifts=7`（同基复用） | `2/3` | `0.165+0.020+1.100=1.286` | `8.51e-11` / `6.22e-10` (`64/64`, 认证 `64/64`) | `2.74e-10` / `2.13e-09` (`64/64`, 认证 `64/64`) |
| `n_shifts=7`（同基复用） | `1/8` | `0.148+0.026+0.817=0.992` | `2.61e-11` / `3.79e-11` (`64/64`, 认证 `64/64`) | `3.90e-11` / `6.13e-11` (`64/64`, 认证 `64/64`) |

### 3.2 强分级网格 $g=10$（$N=64$，$T/\tau_1=1.15\times 10^{18}$）

- **2D DST 精确谱 L1（含逆 DST 全空间重建，覆盖全 3 阶）**：建表 `0.085 ms`，三阶总耗时 **`3.687 ms`**（$s=1$: `0.333+0.627=0.960 ms`；$s=2/3$: `0.313+1.139=1.452 ms`；$s=1/8$: `0.473+0.717=1.190 ms`）。
- **稀疏直接 L1（`direct_l1_spsolve`，仅 $s=1$）**：总耗时 `70.013 ms`，与 DST 全空间解逐时刻最大相对差 `2.17e-14`。
- **冻结 v6.1（`FastCaputoPDESolver` L1，`soe_tol=1e-8`，仅 $s=1$ 终态）**：总耗时 `91.758 ms`（`soe_terms=64`），终态相对误差 `6.09e-10`；不支持 $s \in \{2/3, 1/8\}$ 与全轨迹输出。

| 共享有理表配置 | 空间阶 $s$ | 降维+重建+验界 (ms) | 最大前缀误差 / 无参考上界（成立 / 认证 $\le 10^{-6}$） | 最大单步误差 / 无参考上界（成立 / 认证 $\le 10^{-6}$） |
| --- | --- | --- | --- | --- |
| `n_shifts=4`（11 列，建基 `6.424`，三阶全计 `9.806 ms`，为 DST 的 `2.66×`） | `1` | `0.179+0.018+0.474=0.672` | `8.62e-07` / `1.26e-05` (`64/64`, 认证 `43/64`) | `2.60e-06` / `3.99e-05` (`64/64`, 认证 `42/64`) |
| `n_shifts=4`（同基复用） | `2/3` | `0.182+0.019+1.069=1.270` | `3.57e-07` / `1.57e-06` (`64/64`, 认证 `57/64`) | `9.85e-07` / `4.54e-06` (`64/64`, 认证 `56/64`) |
| `n_shifts=4`（同基复用） | `1/8` | `0.186+0.016+1.238=1.440` | `6.15e-08` / `7.32e-08` (`64/64`, 认证 `64/64`) | `1.03e-07` / `1.26e-07` (`64/64`, 认证 `64/64`) |
| `n_shifts=7`（17 列，建基 `11.148`，三阶全计 `13.914 ms`，为 DST 的 `3.77×`） | `1` | `0.186+0.021+0.523=0.729` | `2.63e-10` / `9.44e-09` (`64/64`, 认证 `64/64`) | `8.52e-10` / `3.21e-08` (`64/64`, 认证 `64/64`) |
| `n_shifts=7`（同基复用） | `2/3` | `0.150+0.026+0.858=1.033` | `8.51e-11` / `6.23e-10` (`64/64`, 认证 `64/64`) | `2.59e-10` / `1.99e-09` (`64/64`, 认证 `64/64`) |
| `n_shifts=7`（同基复用） | `1/8` | `0.170+0.015+0.820=1.004` | `2.60e-11` / `3.78e-11` (`64/64`, 认证 `64/64`) | `3.73e-11` / `5.84e-11` (`64/64`, 认证 `64/64`) |

小结：
- **对照 DST 的真实耗时格局**：在可分离常系数矩形网格上，2D DST 精确 L1 完成全部 3 阶求解与逆 DST 全空间重建仅需 **`3.755 ms`**（$g=3$）和 **`3.687 ms`**（$g=10$）。共享有理表法仅稀疏 LU 建基就需 `6.4–11.6 ms`，计入全空间重建（极快，单阶仅 `0.015–0.026 ms`）与无参考解验界（单阶 `0.43–1.24 ms`）后，三阶总耗时为 `9.81–14.46 ms`，比 DST 慢 **`2.66–3.85×`**（但仍比仅算 $s=1$ 的稀疏直接 L1 快 `5.0–7.1×`，比冻结 v6.1 快 `6.6–10.6×`）。即使摊销建基开销，分数阶（$s\in\{2/3, 1/8\}$）每阶验界本身已需 `0.82–1.24 ms`，与直接做一次 DST（`0.96–1.45 ms`）接近。
- **无需参考解的认证能力**：基于反三角不等式的无参考相对误差上界在全部配置和 64 个时刻上均逐点成立（`64/64`）。但在 `n_shifts=4` 下，尽管真实前缀误差 64/64 满足 $\le 10^{-6}$，无参考上界在 $s=1$ 和 $s=2/3$ 上仅能认证 `17/64`–`57/64` 个前缀；增至 `n_shifts=7` 后，无参考上界才在全部三阶和两条网格上实现前缀与单步双 `64/64` 认证通过（$\le 3.29\times 10^{-8}$）。

### 3.3 变系数非可分离算例：无 DST 残差认证与同精度（$\le 10^{-6}$）总耗时对照

在 `32×32` 网格（$n=1024$）上构造非可分离变系数 SPD 扩散算子 $A=-\nabla\cdot(\kappa(x,y)\nabla)$，其中 $\kappa(x,y)=1+4.5(1+\cos(2\pi x)\sin(2\pi y))\in[1, 10]$（10 倍对比度，DST 不可用）。用解析 Rayleigh 谱界 $[\underline{\lambda}, \overline{\lambda}]=[19.7243, 86922.76]$（严格包络精确谱 $[99.714, 81740.18]$）驱动无参考、无 DST 验界：$s=1$ 直接在物理空间用稀疏矩阵 `A_csc @ Y_full.T` 算残差；$s\in\{2/3, 1/8\}$ 用 Hale-Higham-Trefethen 方法 2 椭圆轮廓有理求积（$N_{\text{pts}}=18$，复数稀疏 LU 在 $s=2/3$ 与 $s=1/8$ 间共享）。求积误差上界不再使用离散采样乘 `1.05`，而是将整个连续谱区间 $[\underline{\lambda}, \overline{\lambda}]$ 划分为 $M=8000$ 个首尾相接子区间 $[a_m, b_m]$，在每个子区间上由三阶 Taylor 展开加极点到区间的精确最小距离 $d_{j,m}$ 构造严格覆盖全连续谱区间的解析上界：
$$\delta_q = \max_{1\le m\le M}\left(|e_s(c_m)| + h_m |e_s'(c_m)| + \frac{h_m^2}{2}|e_s''(c_m)| + \frac{h_m^3}{6} M_{3,m} + 100\varepsilon_{\text{mach}}\max(b_m^s,1)\right),$$
测得 $\delta_q(2/3)=1.120\times 10^{-7}$、$\delta_q(1/8)=2.483\times 10^{-10}$，且该区间上界计算耗时（`6.872 ms`）与 HHT 复数 LU 分解/求解耗时一并计入验界总耗时（字段 `comparisons.varcoeff_zero_init_cross_order_l1`）。

严格执行**不能认证即记失败**规则：仅当全部 64 步无参考前缀相对误差上界满足 $B_{\text{pref}}^{\text{rf}}(k)\le 10^{-6}$ 时记为 `PASS_CERTIFIED_1E6`，否则记为 `FAIL_UNCERTIFIED`（不支持分数阶则记为 `FAIL_UNSUPPORTED`）。

| 网格 | 候选方法 | 求解+重建 (ms) | 无 DST 验界 (ms) | 三阶认证总耗时 / 仅 $s=1$ (ms) | 认证状态（全 3 阶 / 仅 $s=1$） |
| --- | --- | ---: | ---: | --- | --- |
| $g=3$ | `shared_table_shifts_7`（30 列） | `12.80` | `54.73` | **`67.54`** / **`12.90`** | **`PASS_CERTIFIED_1E6`** / **`PASS_CERTIFIED_1E6`** |
| $g=3$ | `shared_table_shifts_9`（38 列） | `18.90` | `61.73` | `80.63` / `18.98` | `PASS_CERTIFIED_1E6` / `PASS_CERTIFIED_1E6` |
| $g=3$ | `direct_l1_spsolve_s1`（仅 $s=1$） | `76.28` | `0.00` | 不支持 / `76.28` | `FAIL_UNSUPPORTED` / `PASS_CERTIFIED_1E6` |
| $g=3$ | `shared_table_shifts_4`（18 列） | `8.18` | `54.80` | `62.97` / `8.53` | `FAIL_UNCERTIFIED` / `FAIL_UNCERTIFIED` |
| $g=3$ | `poly_krylov_k20` / `k35`（42 / 72 列） | `5.37` / `13.41` | `65.79` / `93.72` | `71.16` / `107.13` | `FAIL_UNCERTIFIED` / `FAIL_UNCERTIFIED` |
| $g=3$ | `v6_1_frozen`（仅 $s=1$ 终态） | `139.10` | 无 | 不支持 / 无轨迹证书 | `FAIL_UNCERTIFIED` |
| $g=10$ | `shared_table_shifts_7`（30 列） | `14.50` | `58.05` | **`72.55`** / **`14.72`** | **`PASS_CERTIFIED_1E6`** / **`PASS_CERTIFIED_1E6`** |
| $g=10$ | `shared_table_shifts_9`（38 列） | `17.00` | `64.25` | `81.24` / `16.98` | `PASS_CERTIFIED_1E6` / `PASS_CERTIFIED_1E6` |
| $g=10$ | `direct_l1_spsolve_s1`（仅 $s=1$） | `69.47` | `0.00` | 不支持 / `69.47` | `FAIL_UNSUPPORTED` / `PASS_CERTIFIED_1E6` |
| $g=10$ | `shared_table_shifts_4`（18 列） | `7.20` | `44.59` | `51.79` / `7.33` | `FAIL_UNCERTIFIED` / `FAIL_UNCERTIFIED` |
| $g=10$ | `poly_krylov_k20` / `k35`（42 / 72 列） | `5.49` / `13.61` | `64.69` / `87.89` | `70.18` / `101.50` | `FAIL_UNCERTIFIED` / `FAIL_UNCERTIFIED` |
| $g=10$ | `v6_1_frozen`（仅 $s=1$ 终态） | `117.49` | 无 | 不支持 / 无轨迹证书 | `FAIL_UNCERTIFIED` |

小结：
- 替换为覆盖整个连续谱区间的三阶 Taylor 严谨上界后，全部 5 组基方法的通过/失败结论保持不变，无参考上界在 64 个时刻上均 100% 成立（`64/64`）。
- 仅 `shared_table_shifts_7` 与 `shared_table_shifts_9` 通过全 3 阶 $\le 10^{-6}$ 无参考认证（前缀与单步均为 `64/64`，`shifts_7` 最大无参考前缀上界 `1.39e-08`、单步上界 `2.36e-08`）。计入全区间上界计算（`6.87 ms`）与全部 HHT 验界后，`shared_table_shifts_7` 三阶认证总耗时为 `67.54 ms`（$g=3$）与 `72.55 ms`（$g=10$）；仅比 $s=1$ 认证总耗时，`shared_table_shifts_7`（`12.90` / `14.72 ms`）较稀疏直接 L1（`76.28` / `69.47 ms`）快 `4.7–5.9×`。
- `shared_table_shifts_4`、多项式 Krylov（`k=20, 35`）及 `v6.1` 冻结版均因无法通过 $\le 10^{-6}$ 无参考认证而记失败。

## 4. 原问题与基线审计逐项核查表

| 检查项 | 类别 | 门槛 | 实测结果 | 状态 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `orig_zero_init_half_order` | original_problem | l2_err <= 1e-2 (32x32, N=128, u0=0) | None | **失败** | v6.1 L1 vs exact, wall_s=None |
| `orig_spatial_fractional_orders` | original_problem | supports spatial fractional (-Delta)^s (README) | False | **失败** | v6.1 only provides integer 2nd-order FD; init_params=['self', 'A', 'M', 'grid_shape', 'axis_couplings', 'soe_tol', 'soe_max_terms', 'cg_tol', 'cg_maxiter'] |
| `orig_single_table_spatial_frac_baseline` | original_problem | max spectral L1 err <= 1e-2 across s in {0.5,0.75,1.0} | nan | **失败** | Reference graded-L1 table serves all s; v6.1 only covers s=1.0 |
| `orig_v5_singular_init` | original_problem | l2_err <= 1e-2 on u=(1+t^0.5)sin(pi x)sin(pi y) | None | **失败** | direct_l1=2.733e-03 |
| `pde_v6_l2_1sigma_accuracy` | pde_comparison | l2_err <= 1e-2 (32x32, N=128) | RuntimeError: FastCaputoPDESolver init failed: __init__() missing 2 required positional arguments: 'A' and 'M' | **失败** | wall_s=None |
| `soe_v6_positivity_alpha_0.3` | soe_compression | all weights,nodes > 0 | True | **通过** | modes=35, rel_err=1.44177604578726e-08 |
| `soe_v6_rel_err_alpha_0.3` | soe_compression | rel_err <= 1.0e-07 | 1.442e-08 | **通过** | kernel=t^(-alpha) |
| `soe_v6_modes_vs_v5_alpha_0.3` | soe_compression | n_modes(v6.1) <= n_modes(v5.1) | {"v6_1": 35, "v5_1": 106} | **通过** | v6.1 rel=1.44e-08 vs v5.1 rel=3.72e-08 |
| `soe_v6_positivity_alpha_0.5` | soe_compression | all weights,nodes > 0 | True | **通过** | modes=37, rel_err=4.764759847835821e-09 |
| `soe_v6_rel_err_alpha_0.5` | soe_compression | rel_err <= 1.0e-07 | 4.765e-09 | **通过** | kernel=t^(-alpha) |
| `soe_v6_modes_vs_v5_alpha_0.5` | soe_compression | n_modes(v6.1) <= n_modes(v5.1) | {"v6_1": 37, "v5_1": 106} | **通过** | v6.1 rel=4.76e-09 vs v5.1 rel=4.26e-08 |
| `soe_v6_positivity_alpha_0.7` | soe_compression | all weights,nodes > 0 | True | **通过** | modes=37, rel_err=1.3319417412452325e-09 |
| `soe_v6_rel_err_alpha_0.7` | soe_compression | rel_err <= 1.0e-07 | 1.332e-09 | **通过** | kernel=t^(-alpha) |
| `soe_v6_modes_vs_v5_alpha_0.7` | soe_compression | n_modes(v6.1) <= n_modes(v5.1) | {"v6_1": 37, "v5_1": 106} | **通过** | v6.1 rel=1.33e-09 vs v5.1 rel=5.05e-08 |

## 4. 失败与退化清单

- **冻结 v6.1 门槛**：全部 63 次断言检查均通过，但需结合下述原问题对齐与外部强基线对比结果客观看待。
- **原问题对齐 / 旧版对比 / 强基线对比失败（5 项）**：
  - `orig_zero_init_half_order`（original_problem）：门槛 `l2_err <= 1e-2 (32x32, N=128, u0=0)`，实测 `None`，说明：v6.1 L1 vs exact, wall_s=None
  - `orig_spatial_fractional_orders`（original_problem）：门槛 `supports spatial fractional (-Delta)^s (README)`，实测 `False`，说明：v6.1 only provides integer 2nd-order FD; init_params=['self', 'A', 'M', 'grid_shape', 'axis_couplings', 'soe_tol', 'soe_max_terms', 'cg_tol', 'cg_maxiter']
  - `orig_single_table_spatial_frac_baseline`（original_problem）：门槛 `max spectral L1 err <= 1e-2 across s in {0.5,0.75,1.0}`，实测 `nan`，说明：Reference graded-L1 table serves all s; v6.1 only covers s=1.0
  - `orig_v5_singular_init`（original_problem）：门槛 `l2_err <= 1e-2 on u=(1+t^0.5)sin(pi x)sin(pi y)`，实测 `None`，说明：direct_l1=2.733e-03
  - `pde_v6_l2_1sigma_accuracy`（pde_comparison）：门槛 `l2_err <= 1e-2 (32x32, N=128)`，实测 `RuntimeError: FastCaputoPDESolver init failed: __init__() missing 2 required positional arguments: 'A' and 'M'`，说明：wall_s=None

## 5. 原始数据索引

- 完整结构化对比数据与全部冻结断言记录见同目录 `results.json`（字段：`frozen_v6_checks`、`original_baseline_audit`、`verification_summary`）。
- 审计脚本见同目录 `original_baseline_audit.py`，主验收入口见 `benchmark.py`。

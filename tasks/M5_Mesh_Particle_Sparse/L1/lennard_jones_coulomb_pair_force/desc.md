# `M5-L1-01`: `lennard_jones_coulomb_pair_force`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L1`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenMM (*Eastman et al.*)、华为 `MindSPONGE` (*2022*)、JAX-MD、Metal-Sci

## 数学定义

在经典分子动力学（MD）短程非键相互作用中，给定 $N$ 个粒子的三维坐标 $\mathbf{r} \in \mathbb{R}^{N \times 3}$、每粒子 Lennard-Jones 参数 $\sigma, \epsilon \in \mathbb{R}^{N}$、电荷 $q \in \mathbb{R}^{N}$ 以及固定宽度的对称邻居表 $\text{nbr\_idx} \in \mathbb{Z}^{N \times M}$（无效填充槽位为 `-1`），在截断半径 $r_c > 0$ 内计算**力移位（Shifted-Force）Lennard-Jones 12-6 + 力移位截断库仑（Shifted-Force Coulomb）**势能与解析保守力。

对粒子 $i$ 与有效邻居 $j = \text{nbr\_idx}[i, m] \ge 0$：
1. 位移向量（当 `box_len > 0` 时施加立方周期盒最小像约定 MIC）：
   $$\mathbf{r}_{ij} = (\mathbf{r}_i - \mathbf{r}_j) - L \operatorname{round}\!\left(\frac{\mathbf{r}_i - \mathbf{r}_j}{L}\right), \qquad r = \|\mathbf{r}_{ij}\|_2$$
2. Lorentz-Berthelot 组合规则：
   $$\sigma_{ij} = \frac{1}{2}(\sigma_i + \sigma_j), \qquad \epsilon_{ij} = \sqrt{\epsilon_i \epsilon_j}$$
3. 在 $0 < r < r_c$ 时，力移位势能与径向导数满足在 $r = r_c$ 处势能与力双连续归零：
   - **Lennard-Jones 12-6**：
     $$u_{\text{LJ}}(r) = 4\epsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^6\right], \qquad u'_{\text{LJ}}(r) = -\frac{24\epsilon_{ij}}{r}\left[2\left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^6\right]$$
     $$\tilde{u}_{\text{LJ}}(r) = u_{\text{LJ}}(r) - u_{\text{LJ}}(r_c) - (r - r_c) u'_{\text{LJ}}(r_c), \qquad \tilde{u}'_{\text{LJ}}(r) = u'_{\text{LJ}}(r) - u'_{\text{LJ}}(r_c)$$
   - **移位力库仑（Shifted-Force Coulomb）**：
     $$\tilde{u}_{\text{C}}(r) = k_e q_i q_j \left(\frac{1}{r} - \frac{1}{r_c} + \frac{r - r_c}{r_c^2}\right), \qquad \tilde{u}'_{\text{C}}(r) = k_e q_i q_j \left(-\frac{1}{r^2} + \frac{1}{r_c^2}\right)$$
4. 单粒子势能（对称全邻居表每对计两次，取因子 $\frac{1}{2}$）与解析保守力：
   $$E_i = \frac{1}{2}\sum_{j \in \mathcal{N}(i),\, 0 < r < r_c} \bigl(\tilde{u}_{\text{LJ}}(r) + \tilde{u}_{\text{C}}(r)\bigr), \qquad \mathbf{F}_i = -\sum_{j \in \mathcal{N}(i),\, 0 < r < r_c} \bigl(\tilde{u}'_{\text{LJ}}(r) + \tilde{u}'_{\text{C}}(r)\bigr)\frac{\mathbf{r}_{ij}}{r}$$

## 契约与物理性质
- **保守力严格一致**：对任意对称邻居表（$j \in \mathcal{N}(i) \Leftrightarrow i \in \mathcal{N}(j)$），解析力严格满足 $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} \sum_k E_k$。
- **牛顿第三定律**：内力合力严格守恒 $\sum_{i=0}^{N-1} \mathbf{F}_i = \mathbf{0}$。
- **截断光滑性**：$r \ge r_c$ 或 $\text{nbr\_idx} < 0$ 贡献严格为 $0$，且在 $r \to r_c^-$ 处能量与力均连续趋于 $0$。
- **优化提示**：重点考察按粒子分块将邻居坐标/参数加载到片上 UB/SharedMem、避免 $r^{-12}$ 重复开方/除法（仅需一次 `rsqrt(r2)`）与向量化归约。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L1-01` · `lennard_jones_coulomb_pair_force`（CANN 原型名：`LennardJonesCoulombPairForce`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L1`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`MD;Chemistry;StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | OpenMM (Eastman et al.) & 华为 MindSPONGE (2022) — 分子模拟最经典的短程范德华与截断库仑相互作用核 |
| **源模型与关联库 / Issues** | 源模型：`MindSPONGE, JAX-MD, OpenMM` · 关联库/Issue：`MindSPONGE, Metal-Sci` |
| **遴选理由** | 分子动力学最经典非键力核, 覆盖MindSPONGE与Metal-Sci, 理想L1物理原语 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `MindSPONGE, Metal-Sci`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`pos` (['float32'], shape: `[N, 3]`); `sigma` (['float32'], shape: `[N]`); `epsilon` (['float32'], shape: `[N]`); `charge` (['float32'], shape: `[N]`); `nbr_idx` (['int32'], shape: `[N, M]`)
  * **输出（Outputs）**：`forces` (['float32'], shape: `[N, 3]`); `energy` (['float32'], shape: `[N]`)
  * **属性（Attrs）**：`r_cut` (default=`2.5`); `k_coulomb` (default=`1.0`); `box_len` (default=`0.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

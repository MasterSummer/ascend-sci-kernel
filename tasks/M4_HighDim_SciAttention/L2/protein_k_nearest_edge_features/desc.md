# `M4-L2-01`: `protein_k_nearest_edge_features`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L2`（P2，昇腾高适配 Batch1）
- **来源模型与代表工作**：ProteinMPNN (`dauparas/ProteinMPNN`, `protein_mpnn_utils.py` :: `ProteinFeatures`, *Dauparas et al., Science 2022*)、ESM-IF、FrameDiff

## 数学定义

严格对齐 `dauparas/ProteinMPNN` `ProteinFeatures`：对蛋白质 3D 骨架四原子坐标 $(N, C_\alpha, C, O)$ 执行 **虚拟 $C_\beta$ 重建 + $C_\alpha$ 空间 $k$-NN 邻域构建 + 25 对骨架原子高斯 RBF 边特征提取**，输出严格满足 **$\mathrm{SE}(3)$ 刚体不变性** 的边几何特征。

给定输入：
- 骨架四原子坐标 $X \in \mathbb{R}^{B \times N \times 4 \times 3}$，原子顺序为 $(N, C_\alpha, C, O)$；
- 有效残基掩码 $m \in \{0, 1\}^{B \times N}$；
- 高斯 RBF 中心 $\mu \in \mathbb{R}^{K_{\text{rbf}}}$；
- 属性：近邻数 $k$（$1 \le k \le N$）、高斯宽度 $\sigma > 0$（ProteinMPNN 默认 $(22 - 2)/16 = 1.25$）、数值稳定项 $\epsilon > 0$（默认 `1e-6`）。

计算流程（`ProteinFeatures._dist` / `_rbf` / `_get_rbf` / `forward`）：
1. **虚拟 $C_\beta$ 重建（ProteinMPNN 标准系数）**：
   $$b_i = C_{\alpha,i} - N_i,\quad c_i = C_i - C_{\alpha,i},\quad a_i = b_i \times c_i$$
   $$C_{\beta,i} = -0.58273431\,a_i + 0.56802827\,b_i - 0.54067466\,c_i + C_{\alpha,i}$$

2. **$C_\alpha$ 空间 $k$-最近邻搜索（`_dist`）**：
   $$m_{b,i,j} = m_{b,i}\,m_{b,j},\qquad D_{b,i,j} = m_{b,i,j}\sqrt{\|C_{\alpha,i} - C_{\alpha,j}\|_2^2 + \epsilon}$$
   $$D_{\text{adjust},b,i,j} = D_{b,i,j} + (1 - m_{b,i,j})\max_{l} D_{b,i,l}$$
   沿末维选取最小的 $\min(k, N)$ 个距离与近邻索引 $(D_{\text{neighbors}}, \text{nn\_idx}) = \mathrm{topk}(D_{\text{adjust}}, \min(k, N), \text{largest=False})$。

3. **25 组骨架原子对高斯 RBF 边特征（精确 ProteinMPNN 排列顺序）**：
   对任意原子对 $(A, B)$：
   $$D_{AB,b,i,j} = \sqrt{\|A_{b,i} - B_{b,j}\|_2^2 + \epsilon},\qquad \phi(d) = \exp\!\left(-\left(\frac{d - \mu}{\sigma}\right)^2\right)$$
   按 ProteinMPNN 源码顺序依次拼接 25 组原子对的近邻 RBF（第 1 组直接使用 $D_{\text{neighbors}}$）：
   `(Ca-Ca, N-N, C-C, O-O, Cb-Cb, Ca-N, Ca-C, Ca-O, Ca-Cb, N-C, N-O, N-Cb, Cb-C, Cb-O, O-C, N-Ca, C-Ca, O-Ca, Cb-Ca, C-N, O-N, Cb-N, C-Cb, O-Cb, C-O)`，
   得到 `edge_feat` $\in \mathbb{R}^{B \times N \times k \times (25 K_{\text{rbf}})}$。

## 契约与优化提示
- 满足 $1 \le k \le N$，$\sigma > 0$；遵循 CANN-Bench `top_k` 惯例，输出 `nn_idx` 在 `proto.yaml` 中标记 `compare: false`（防止退化等距输入下 tie-breaking 顺序差异导致误判）。
- 输出 `edge_feat` 在全局任意刚体变换 $(R_g, t_g) \in \mathrm{SE}(3)$ 下严格保持不变。
- 将虚拟 $C_\beta$ 与 25 原子对距离 RBF 融合在片上寄存器/UB 中，可大幅降低中间边距离张量的 HBM 往返。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L2-01` · `protein_k_nearest_edge_features`（CANN 原型名：`ProteinKNearestEdgeFeatures`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L2`** · 优先级 `P2` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Forward_Only` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | ProteinMPNN (Dauparas et al., Science 2022) — 提取蛋白骨架 k-NN 局部几何特征指导高成功率蛋白设计 |
| **源模型与关联库 / Issues** | 源模型：`ProteinMPNN, ESM-IF, FrameDiff` · 关联库/Issue：`ProteinMPNN, VitaKernels` |
| **遴选理由** | 蛋白逆折叠高频几何前端, 多步叉积/二面角融合可显著降调度开销 |
| **上游源码血统（Pinned SHA）** | 仓库：`dauparas/ProteinMPNN` · Commit：`8907e6671b`（完整 SHA `8907e6671bfbfc92303b5f79c4b5e6ce47cdef57`） · 源文件：`protein_mpnn_utils.py` · 符号：`ProteinFeatures` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `dauparas/ProteinMPNN` · Stars: **1,944★** · 累计 Issue/PR: **171** · 最近提交: `2024-08-14` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **3,141**（年均 785/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`coords` (['float32'], shape: `[B, N, 4, 3]`); `mask` (['float32'], shape: `[B, N]`); `rbf_centers` (['float32'], shape: `[K_rbf]`)
  * **输出（Outputs）**：`edge_feat` (['float32'], shape: `[B, N, k, 25*K_rbf]`); `nn_idx` (['int64'], shape: `[B, N, k]`) **[`compare: false` 非确定性索引不逐元素强比]**
  * **属性（Attrs）**：`k` (default=`30`); `rbf_sigma` (default=`1.25`); `eps` (default=`1e-06`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 注：输出 `nn_idx` 在 `proto.yaml` 中标记为 `compare: false`（例如并列距离下的非唯一索引序），评测器自动跳过其逐元素比对。

<!-- ASK_STANDARD_SPEC_END -->

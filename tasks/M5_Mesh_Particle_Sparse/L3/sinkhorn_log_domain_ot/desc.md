# `M5-L3-07`: `sinkhorn_log_domain_ot`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`
- **来源模型与代表工作**：`jeanfeydy/geomloss` (*Feydy et al., AISTATS 2019*; `geomloss` commit `00e493f36bd6cc8471526e59afc07193a1926e47`)

## 数学定义

给定批量离散概率测度 $\alpha = \sum_{i=1}^{N} a_i \delta_{x_i}$ 与 $\beta = \sum_{j=1}^{M} b_j \delta_{y_j}$（其中 $a \in \mathbb{R}_{>0}^{B \times N}$、$b \in \mathbb{R}_{>0}^{B \times M}$、$x \in \mathbb{R}^{B \times N \times D}$、$y \in \mathbb{R}^{B \times M \times D}$），在正则化温度 $\varepsilon > 0$、距离阶数 $p \in \{1, 2\}$ 及迭代次数 $K = n_{\text{iters}}$ 下，使用对数域稳定化对称 Sinkhorn 算法计算熵正则最优传输代价 / 去偏 Sinkhorn 散度 $S_\varepsilon(\alpha, \beta)$ 及最优对偶势 $(f, g)$（与 `src/geomloss/_legacy/sinkhorn_samples.py` `softmin_tensorized` 及 `src/geomloss/ot/_abstract_solvers/sinkhorn_ot.py` `sinkhorn_loop` 逐行一致）：

1. **地面代价矩阵**：
   $$C(x, y)_{ij} = \begin{cases}\frac{1}{2}\|x_i - y_j\|_2^2, & p = 2, \\ \|x_i - y_j\|_2, & p = 1.\end{cases}$$
2. **对数域 Soft-C-Transform**（`softmin_tensorized`）：
   $$\operatorname{softmin}_\varepsilon(C_{xy}, h)_i = -\varepsilon \log\sum_{j=1}^{M} \exp\!\left(h_j - \frac{C_{xy,ij}}{\varepsilon}\right)$$
3. **对称 Sinkhorn 对偶迭代与去偏自相关势**：
   记 $\tilde{a}_i = \log a_i$、$\tilde{b}_j = \log b_j$。初始化：
   $$f_{ba}^{(0)} = \operatorname{softmin}_\varepsilon(C_{xy}, \tilde{b}), \qquad g_{ab}^{(0)} = \operatorname{softmin}_\varepsilon(C_{yx}, \tilde{a})$$
   若 `debias = True`，同时初始化 $f_{aa}^{(0)} = \operatorname{softmin}_\varepsilon(C_{xx}, \tilde{a})$、$g_{bb}^{(0)} = \operatorname{softmin}_\varepsilon(C_{yy}, \tilde{b})$。
   随后执行 $K$ 轮对称阻尼更新（`0.5 * (old + new)`）及最后 1 轮并行外推：
   $$f_{ba} \leftarrow \tfrac{1}{2}\bigl(f_{ba} + \operatorname{softmin}_\varepsilon(C_{xy}, \tilde{b} + g_{ab}/\varepsilon)\bigr), \qquad g_{ab} \leftarrow \tfrac{1}{2}\bigl(g_{ab} + \operatorname{softmin}_\varepsilon(C_{yx}, \tilde{a} + f_{ba}/\varepsilon)\bigr)$$
   $$f_{aa} \leftarrow \tfrac{1}{2}\bigl(f_{aa} + \operatorname{softmin}_\varepsilon(C_{xx}, \tilde{a} + f_{aa}/\varepsilon)\bigr), \qquad g_{bb} \leftarrow \tfrac{1}{2}\bigl(g_{bb} + \operatorname{softmin}_\varepsilon(C_{yy}, \tilde{b} + g_{bb}/\varepsilon)\bigr)$$
4. **去偏 Sinkhorn 散度与对偶势输出**：
   - `debias = True`：$f = f_{ba} - f_{aa}$，$g = g_{ab} - g_{bb}$，$S_\varepsilon(\alpha, \beta) = \langle a, f \rangle + \langle b, g \rangle + \frac{\varepsilon}{2}(\sum a - \sum b)^2$
   - `debias = False`：$f = f_{ba}$，$g = g_{ab}$，$\text{OT}_\varepsilon(\alpha, \beta) = \langle a, f \rangle + \langle b, g \rangle$

## 契约与物理性质
- **零自散度与对称性**：当 $\alpha = \beta$ 且 `debias = True` 时，$S_\varepsilon(\alpha, \alpha) \equiv 0$ 且 $f \equiv 0, g \equiv 0$；对任意 $\alpha, \beta$，$S_\varepsilon(\alpha, \beta) = S_\varepsilon(\beta, \alpha) \ge 0$。
- **对数域数值稳定性**：全流程基于 `logsumexp` 实现，无 $\exp(-C/\varepsilon)$ 下溢风险。
- **算子融合提示**：`C_xy` 构造与 `logsumexp` 归约采用类 FlashAttention 在线分块（online tile-wise log-sum-exp）可彻底消除 $O(BNM)$ 显存占用。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L3-07` · `sinkhorn_log_domain_ot`（CANN 原型名：`SinkhornLogDomainOt`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`SingleCell;Physics;Materials` · 潜在服务套件：`General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | GeomLoss / Sinkhorn Divergences (Feydy et al., AISTATS 2019, 29.4k PyPI/30d, MIT) |
| **源模型与关联库 / Issues** | 源模型：`GeomLoss, OTT, Single-Cell Trajectory OT` · 关联库/Issue：`jeanfeydy/geomloss, getkeops/keops` |
| **遴选理由** | 2.94万/月下载的跨学科母算子，避免 O(N^2) 显存爆炸与指数下溢，迭代 logsumexp 极适合片上融合 |
| **上游源码血统（Pinned SHA）** | 仓库：`jeanfeydy/geomloss` · Commit：`00e493f36b`（完整 SHA `00e493f36bd6cc8471526e59afc07193a1926e47`） · 源文件：`src/geomloss/_legacy/sinkhorn_samples.py; src/geomloss/ot/_abstract_solvers/sinkhorn_ot.py` · 符号：`softmin_tensorized + sinkhorn_loop` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `jeanfeydy/geomloss` · Stars: **719★** · 累计 Issue/PR: **102** · 最近提交: `2026-05-12` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **29,373** · OpenAlex 实测引用: **858**（年均 123/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`a` (['float32'], shape: `[B, N]`); `x` (['float32'], shape: `[B, N, D]`); `b` (['float32'], shape: `[B, M]`); `y` (['float32'], shape: `[B, M, D]`)
  * **输出（Outputs）**：`cost` (['float32'], shape: `[B]`); `f` (['float32'], shape: `[B, N]`); `g` (['float32'], shape: `[B, M]`)
  * **属性（Attrs）**：`eps` (default=`0.05`); `n_iters` (default=`20`); `p` (default=`2`); `debias` (default=`True`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

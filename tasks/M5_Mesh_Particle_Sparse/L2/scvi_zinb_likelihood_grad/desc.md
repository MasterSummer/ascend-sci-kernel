# `M5-L2-05`: `scvi_zinb_likelihood_grad`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`
- **来源模型与代表工作**：`scverse/scvi-tools` (*Lopez et al., Nature Methods 2018*; `scvi-tools` commit `71fb046aa292ac4082c9cea752fee95e8176f5d1`)

## 数学定义

在单细胞转录组学（scRNA-seq）变分自编码器（scVI）中，对基因表达计数矩阵 $x \in \mathbb{R}_{\ge 0}^{N \times G}$、负二项均值 $\mu \in \mathbb{R}_{>0}^{N \times G}$、逆离散度 $\theta \in \mathbb{R}_{>0}^{N \times G}$ 以及零膨胀 dropout logit $\pi \in \mathbb{R}^{N \times G}$，计算数值稳定的零膨胀负二项（ZINB）逐元素对数似然 $\mathcal{L} = \log p_{\text{ZINB}}(x \mid \mu, \theta, \pi)$ 及其解析梯度 $(\frac{\partial \mathcal{L}}{\partial \mu}, \frac{\partial \mathcal{L}}{\partial \theta}, \frac{\partial \mathcal{L}}{\partial \pi})$：

1. **稳定化负二项对数比率**（与 `src/scvi/distributions/_negative_binomial.py` `_log_nb_rates` 逐行一致，消除 $\mu \gg \theta$ 时的灾难性相消）：
   $$r_\theta = -\operatorname{log1p}\!\left(\frac{\mu}{\theta + \varepsilon}\right), \qquad r_\mu = -\operatorname{log1p}\!\left(\frac{\theta}{\mu + \varepsilon}\right)$$
   $$s_\pi = \operatorname{softplus}(-\pi), \qquad z = -\pi + \theta\, r_\theta$$
2. **分支对数似然**（与 `log_zinb_positive` 逐行一致）：
   - 零计数分支（$x < \varepsilon$）：
     $$\mathcal{L}_0 = \operatorname{softplus}(z) - s_\pi = \log\!\left(e^{-\pi} + \left(\frac{\theta + \varepsilon}{\theta + \varepsilon + \mu}\right)^\theta\right) - \operatorname{softplus}(-\pi)$$
   - 正计数分支（$x \ge \varepsilon$）：
     $$\mathcal{L}_+ = -s_\pi + z + x\, r_\mu + \ln\Gamma(x + \theta) - \ln\Gamma(\theta) - \ln\Gamma(x + 1)$$
   $$\mathcal{L} = \mathbb{I}(x < \varepsilon)\,\mathcal{L}_0 + \mathbb{I}(x \ge \varepsilon)\,\mathcal{L}_+$$
3. **逐元素解析梯度**：
   - 对零计数分支（$p_0 = \sigma(z)$）：
     $$\frac{\partial \mathcal{L}_0}{\partial \mu} = -\frac{p_0 \theta}{\theta + \varepsilon + \mu}, \qquad \frac{\partial \mathcal{L}_0}{\partial \theta} = p_0\!\left(r_\theta + \frac{\theta\mu}{(\theta+\varepsilon)(\theta+\varepsilon+\mu)}\right), \qquad \frac{\partial \mathcal{L}_0}{\partial \pi} = \sigma(-\pi) - \sigma(z)$$
   - 对正计数分支（$\psi$ 为 digamma 函数）：
     $$\frac{\partial \mathcal{L}_+}{\partial \mu} = -\frac{\theta}{\theta + \varepsilon + \mu} + \frac{x\theta}{(\mu+\varepsilon)(\mu+\varepsilon+\theta)}, \qquad \frac{\partial \mathcal{L}_+}{\partial \theta} = r_\theta + \frac{\theta\mu}{(\theta+\varepsilon)(\theta+\varepsilon+\mu)} - \frac{x}{\mu+\varepsilon+\theta} + \psi(x+\theta) - \psi(\theta), \qquad \frac{\partial \mathcal{L}_+}{\partial \pi} = -\sigma(\pi)$$

## 契约与物理性质
- **严格对数概率归一性**：对固定 $(\mu, \theta, \pi)$，$\sum_{k=0}^\infty \exp(\mathcal{L}(k)) = 1$（至 $O(\varepsilon)$ 截断精度）。
- **无相消大计数稳定性**：使用 `log1p` 单比率形式，在 $x/\theta > 10^5$ 场景下 FP32 梯度仍保持有效精度（对应 `scvi-tools#4086`）。
- **单遍融合机会**：`lgamma`/`digamma`/`log1p`/`softplus` 融合为单次逐元素遍历，避免 6+ 中间张量 HBM 落盘。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L2-05` · `scvi_zinb_likelihood_grad`（CANN 原型名：`ScviZinbLikelihoodGrad`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L2`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Genomics;SingleCell` · 潜在服务套件：`General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | scVI (Lopez et al., Nature Methods 2018, 3,231 cites; scvi-tools 52.8k PyPI/30d — 单细胞装机量第一) |
| **源模型与关联库 / Issues** | 源模型：`scVI / scvi-tools, scANVI, totalVI` · 关联库/Issue：`scverse/scvi-tools` |
| **遴选理由** | 填补单细胞生命科学空白（5.28万/月下载，是 scGPT 的 30 倍），lgamma/softplus 数值稳定纯 Vector 融合核 |
| **上游源码血统（Pinned SHA）** | 仓库：`scverse/scvi-tools` · Commit：`71fb046aa2`（完整 SHA `71fb046aa292ac4082c9cea752fee95e8176f5d1`） · 源文件：`src/scvi/distributions/_negative_binomial.py` · 符号：`log_zinb_positive + _log_nb_rates` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 1.110e-15`） |
| 开源仓库与活跃度 | `scverse/scvi-tools` · Stars: **1,746★** · 累计 Issue/PR: **4,180** · 最近提交: `2026-12-28` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **52,828** · OpenAlex 实测引用: **3,231**（年均 404/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[N, G]`); `mu` (['float32'], shape: `[N, G]`); `theta` (['float32'], shape: `[N, G]`); `pi` (['float32'], shape: `[N, G]`)
  * **输出（Outputs）**：`log_prob` (['float32'], shape: `[N, G]`); `grad_mu` (['float32'], shape: `[N, G]`); `grad_theta` (['float32'], shape: `[N, G]`); `grad_pi` (['float32'], shape: `[N, G]`)
  * **属性（Attrs）**：`eps` (default=`1e-08`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

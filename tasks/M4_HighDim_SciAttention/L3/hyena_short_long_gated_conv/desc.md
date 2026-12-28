# `M4-L3-06`: `hyena_short_long_gated_conv`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：HazyResearch Safari (`HazyResearch/safari`, `standalone_hyena.py` :: `HyenaOperator` / `fftconv`, *Poli et al., ICML 2023*)、HyenaDNA、StripedHyena 2、Evo 2

## 数学定义

长序列/基因组大模型核心门控短-长卷积融合块，严格对齐 `HazyResearch/safari` `standalone_hyena.py`（order=2 `HyenaOperator` + `fftconv`）：对三路投影流 $(q, k, v)$ 执行 **PyTorch `Conv1d(padding=K_s-1)` 因果短深度卷积（含偏置）**、**前置逐元素门控**、**长度 $2L$ 的 `rfft`/`irfft(norm='forward')` 因果长卷积 + 跳跃连接**以及**后置逐元素门控**，全过程严格保持**自回归因果性**。

给定输入：
- 外门控、内门控、值三路序列流 $q, k, v \in \mathbb{R}^{B \times D \times L}$（对应 `HyenaOperator` 中的 $x_0, x_1, v$）；
- 三路因果短深度卷积核 $W_s \in \mathbb{R}^{3 \times D \times K_s}$ 与偏置 $b_s \in \mathbb{R}^{3 \times D}$（标准 PyTorch `Conv1d` 权重布局）；
- 因果长深度卷积核 $h \in \mathbb{R}^{D \times L}$ 与对角跳跃连接权重 $d_{\text{skip}} \in \mathbb{R}^{D}$；
- 属性 `use_short_conv`：布尔值，控制是否对 $(q, k, v)$ 施加因果短深度卷积（默认 `True`）。

计算公式：
1. **三路因果短深度卷积**（当 `use_short_conv=True` 时，对应 `nn.Conv1d(3D, 3D, K_s, padding=K_s-1, groups=3D)(cat(q,k,v))[..., :L]`）：
   $$\tilde{x}^{(m)}_{b,d,t} = b_{s,m,d} + \sum_{j=0}^{K_s-1} W_{s,m,d,j}\, x^{(m)}_{b,d,t-(K_s-1-j)},\quad m \in \{0, 1, 2\}$$
   负时刻索引补零；否则恒等映射 $\tilde{q}=q,\tilde{k}=k,\tilde{v}=v$。
2. **前置门控**：$u_{b,d,t} = \tilde{v}_{b,d,t} \cdot \tilde{k}_{b,d,t}$。
3. **因果长深度卷积 + 对角跳跃连接（`fftconv`，`fft_size = 2 * L`）**：
   $$k_f = \frac{\mathrm{rfft}(h, n=2L)}{2L},\quad u_f = \mathrm{rfft}(u, n=2L),\quad y = \mathrm{irfft}(u_f \cdot k_f, n=2L, \text{norm='forward'})[\dots, :L]$$
   $$z_{b,d,t} = y_{b,d,t} + d_{\text{skip}, d}\, u_{b,d,t}$$
4. **后置门控**：
   $$\text{out}_{b,d,t} = z_{b,d,t} \cdot \tilde{q}_{b,d,t}$$

## 契约与优化提示
- 严格满足因果性：时刻 $t$ 的输出仅依赖于 $[0, t]$ 的输入，任何未来时刻 $t' > t$ 的扰动不得影响 $\text{out}_{:,:,t}$。
- 融合短卷积、前置门控、长 FFT 卷积与后置门控可避免超长基因组序列（$L \ge 64\text{k}$）多份中间流写回 HBM。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L3-06` · `hyena_short_long_gated_conv`（CANN 原型名：`HyenaShortLongGatedConv`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Genomics` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | Evo 2 (Nature 2026) & HyenaDNA (Nguyen et al., NeurIPS 2023) — 紧邻长 FFT 卷积的高频门控短卷积融合块 |
| **源模型与关联库 / Issues** | 源模型：`Evo 2, StripedHyena2, HyenaDNA` · 关联库/Issue：`StripedHyena2, VitaKernels` |
| **遴选理由** | StripedHyena2中紧邻长卷积的高频融合块, 消除超长序列中间显存占用 |
| **上游源码血统（Pinned SHA）** | 仓库：`HazyResearch/safari` · Commit：`02220c69d2`（完整 SHA `02220c69d247e5473616cd053a443ad99fd2559b`） · 源文件：`standalone_hyena.py` · 符号：`HyenaOperator / fftconv` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `HazyResearch/safari` · Stars: **920★** · 累计 Issue/PR: **50** · 最近提交: `2024-06-13` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **740**（年均 247/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`q` (['float32', 'bfloat16', 'float16'], shape: `[B, D, L]`); `k` (['float32', 'bfloat16', 'float16'], shape: `[B, D, L]`); `v` (['float32', 'bfloat16', 'float16'], shape: `[B, D, L]`); `short_w` (['float32', 'bfloat16', 'float16'], shape: `[3, D, K_s]`); `short_b` (['float32', 'bfloat16', 'float16'], shape: `[3, D]`); `long_h` (['float32', 'bfloat16', 'float16'], shape: `[D, L]`); `d_skip` (['float32', 'bfloat16', 'float16'], shape: `[D]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, D, L]`)
  * **属性（Attrs）**：`use_short_conv` (default=`True`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

# `M4-L3-07`: `enformer_relpos_dna_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`
- **来源模型与代表工作**：`lucidrains/enformer-pytorch`（`enformer_pytorch/modeling_enformer.py` 中 `Attention.forward`、`get_positional_embed`、`relative_shift`，*Avsec et al., Nature Methods 2021*），基因表达调控长序列 DNA Transformer（Enformer）核心多基函数相对位置多头自注意力算子

## 数学定义

与上游 `lucidrains/enformer-pytorch`（`modeling_enformer.py`）逐行对齐的 Enformer 多基函数相对位置自注意力层（确定性前向路径，`dropout=0`）：

1. **Q / K / V 线性投影与缩放**：
   给定序列特征 $x \in \mathbb{R}^{B \times N \times D_{\text{in}}}$ 与投影权重 $W_Q, W_K \in \mathbb{R}^{(H D_k) \times D_{\text{in}}}$、$W_V \in \mathbb{R}^{(H D_v) \times D_{\text{in}}}$：
   $$
   Q = \frac{1}{\sqrt{D_k}} \operatorname{reshape}(x W_Q^\top,\; [B, H, N, D_k]), \quad
   K = \operatorname{reshape}(x W_K^\top,\; [B, H, N, D_k]), \quad
   V = \operatorname{reshape}(x W_V^\top,\; [B, H, N, D_v])
   $$
2. **内容注意力打分**（带可学习内容偏置 $u \in \mathbb{R}^{1 \times H \times 1 \times D_k}$）：
   $$
   L^{\text{content}}_{b,h,i,j} = \langle Q_{b,h,i} + u_{h},\; K_{b,h,j} \rangle
   $$
3. **三类相对距离位置基函数编码**（`get_positional_embed`，距离向量 $d = (-N+1, \dots, N-1) \in \mathbb{Z}^{2N-1}$，特征数 $R$ 须为 6 的倍数，每类基函数个数 $m = R / 6$）：
   - **指数衰减基**（`exponential`）：半衰期 $h_k = 2^{\operatorname{linspace}(h_{\min},\; \log_2 N,\; m)}$，$\phi^{\text{exp}}_{p, k} = \exp\!\bigl(-\frac{\ln 2}{h_k}|d_p|\bigr)$；
   - **中心掩码基**（`central_mask`）：宽度 $c_k = 2^{k+1} - 1$，$\phi^{\text{mask}}_{p, k} = \mathbf{1}[|d_p| < c_k]$；
   - **Gamma 概率密度基**（`gamma`）：$\mu_k = \operatorname{linspace}(N/m, N, m)$，$\sigma = N/(2m)$，浓度 $\alpha_k = (\mu_k/\sigma)^2$，速率 $\beta_k = \mu_k/\sigma^2$，计算 $\text{GammaPDF}(|d_p|; \alpha_k, \beta_k) + \varepsilon$ 并按最后一维最大值归一化。
   将三类基拼接得对称特征 $E_{\text{sym}} \in \mathbb{R}^{(2N-1) \times (R/2)}$，再与反对称特征 $\operatorname{sign}(d) \odot E_{\text{sym}}$ 拼接得 $P \in \mathbb{R}^{(2N-1) \times R}$。
4. **相对位置投影与 Toeplitz 相对移位（`relative_shift`）**：
   $$
   K^{\text{rel}} = \operatorname{reshape}(P W_{\text{rel}}^\top,\; [H, 2N-1, D_k]), \qquad
   L^{\text{rel}} = \operatorname{relative\_shift}\!\bigl(\langle Q + v,\; K^{\text{rel}} \rangle\bigr)
   $$
   其中 `relative_shift` 通过左列零填充 + reshape 移位精确提取 Toeplitz 索引 $L^{\text{rel}}_{b,h,i,j} = \tilde{L}^{\text{rel}}_{b,h,i,\, (N-1) + j - i}$。
5. **Softmax 聚合与输出投影**：
   $$
   A = \operatorname{softmax}_j(L^{\text{content}} + L^{\text{rel}}), \qquad
   \text{out} = \operatorname{reshape}(A V,\; [B, N, H D_v]) W_{\text{out}}^\top + b_{\text{out}}
   $$

## 契约与优化提示
- 须满足 $R \bmod 6 = 0$，且 `w_q`/`w_k`/`w_rel_k` 行数为 $H D_k$、`w_v` 行数为 $H D_v$、`w_out` 形状为 $[D_{\text{in}}, H D_v]$。
- 位置基函数（含 `torch.xlogy` / `torch.lgamma`）与 Softmax 在低精度输入（FP16/BF16）时自动提升至 FP32 计算以保证数值稳定，全过程无 `einops` 依赖、最大张量秩 4、支持端到端自动微分。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L3-07` · `enformer_relpos_dna_attention`（CANN 原型名：`EnformerRelposDnaAttention`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Genomics` · 潜在服务套件：`General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | Enformer (Avsec et al., Nature Methods 2021, 1,915 cites, DeepMind) — 基因调控预测第一经典模型 |
| **源模型与关联库 / Issues** | 源模型：`Enformer (DeepMind), Borzoi` · 关联库/Issue：`lucidrains/enformer-pytorch` |
| **遴选理由** | 补齐基因组调控第一经典，相对位置基函数构造与 Toeplitz shift 融合显著区别于普通 LLM RoPE |
| **上游源码血统（Pinned SHA）** | 仓库：`lucidrains/enformer-pytorch` · Commit：`29cd2529f3`（完整 SHA `29cd2529f31cc41456da7511e720d730f0bdd19d`） · 源文件：`enformer_pytorch/modeling_enformer.py` · 符号：`Attention.forward, get_positional_embed, get_positional_features_exponential, get_positional_features_central_mask, get_positional_features_gamma, gamma_pdf, relative_shift` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `lucidrains/enformer-pytorch` · Stars: **577★** · 累计 Issue/PR: **57** · 最近提交: `2026-06-26` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **12,075** · OpenAlex 实测引用: **1,915**（年均 383/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[B, N, D_in]`); `w_q` (['float32', 'bfloat16', 'float16'], shape: `[H*D_k, D_in]`); `w_k` (['float32', 'bfloat16', 'float16'], shape: `[H*D_k, D_in]`); `w_v` (['float32', 'bfloat16', 'float16'], shape: `[H*D_v, D_in]`); `w_rel_k` (['float32', 'bfloat16', 'float16'], shape: `[H*D_k, R]`); `rel_content_bias` (['float32', 'bfloat16', 'float16'], shape: `[1, H, 1, D_k]`); `rel_pos_bias` (['float32', 'bfloat16', 'float16'], shape: `[1, H, 1, D_k]`); `w_out` (['float32', 'bfloat16', 'float16'], shape: `[D_in, H*D_v]`); `b_out` (['float32', 'bfloat16', 'float16'], shape: `[D_in]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, N, D_in]`)
  * **属性（Attrs）**：`heads` (default=`8`); `min_half_life` (default=`3.0`); `gamma_eps` (default=`1e-08`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

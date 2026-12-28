# `M4-L4-01`: `triangle_multiplicative_update`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenFold (`aqlaboratory/openfold`, `TriangleMultiplicativeUpdate`)、AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 11 & 12)、AlphaFold 3、Boltz-1/2、Protenix

## 数学定义

结构生物学 2D 残基对表征（Pair Representation）核心三角乘法更新算子，严格对齐 OpenFold `TriangleMultiplicativeUpdate`（含全部 6 路线性层偏置），通过在三元组 $(i, j, k)$ 上执行 $O(N^3)$ 门控双线性缩并强制距离/接触几何满足三角不等式约束，支持 **Outgoing（出边）** 与 **Incoming（入边）** 两种模式。

给定输入：
- 2D 对表征 $Z \in \mathbb{R}^{B \times N \times N \times C}$ 与二值对掩码 $m \in \{0, 1\}^{B \times N \times N}$；
- 输入层归一化参数 $\gamma_{\text{in}}, \beta_{\text{in}} \in \mathbb{R}^{C}$；
- 左右投影与门控权重及偏置 $W_{a,\text{proj}}, W_{a,\text{gate}}, W_{b,\text{proj}}, W_{b,\text{gate}} \in \mathbb{R}^{C \times C_h}$，$b_{a,\text{proj}}, b_{a,\text{gate}}, b_{b,\text{proj}}, b_{b,\text{gate}} \in \mathbb{R}^{C_h}$；
- 缩并后层归一化参数 $\gamma_{\text{out}}, \beta_{\text{out}} \in \mathbb{R}^{C_h}$；
- 输出投影权重/偏置 $W_{\text{out}} \in \mathbb{R}^{C_h \times C}, b_{\text{out}} \in \mathbb{R}^{C}$ 与输出门控权重/偏置 $W_{g,\text{out}} \in \mathbb{R}^{C \times C}, b_{g,\text{out}} \in \mathbb{R}^{C}$；
- 属性 `mode`（`"outgoing"` 或 `"incoming"`）与层归一化稳定项 `eps`（默认 `1e-5`）。

计算流程：
1. **输入层归一化**：$X = \mathrm{LayerNorm}(Z;\,\gamma_{\text{in}}, \beta_{\text{in}}, \epsilon)$
2. **掩码门控左右分支**：
   $$A = \bigl(m \odot \sigma(X W_{a,\text{gate}} + b_{a,\text{gate}})\bigr) \odot (X W_{a,\text{proj}} + b_{a,\text{proj}})$$
   $$B = \bigl(m \odot \sigma(X W_{b,\text{gate}} + b_{b,\text{gate}})\bigr) \odot (X W_{b,\text{proj}} + b_{b,\text{proj}})$$
3. **$O(N^3)$ 三角缩并**：
   - `mode == "outgoing"`：$T_{b,i,j,c} = \sum_{k=0}^{N-1} A_{b,i,k,c}\, B_{b,j,k,c}$
   - `mode == "incoming"`：$T_{b,i,j,c} = \sum_{k=0}^{N-1} A_{b,k,i,c}\, B_{b,k,j,c}$
4. **输出归一化、投影与门控**：
   $$Y = \bigl(\mathrm{LayerNorm}(T;\,\gamma_{\text{out}}, \beta_{\text{out}}, \epsilon)\, W_{\text{out}} + b_{\text{out}}\bigr) \odot \sigma(X W_{g,\text{out}} + b_{g,\text{out}})$$

## 契约与优化提示
- $O(N^3)$ 缩并可重排为按隐藏通道 $C_h$ 批处理的矩阵乘（Cube / Tensor Core 友好），融合前后 LayerNorm、Sigmoid 门控与投影可显著降低 $O(B N^2 C_h)$ 中间张量 HBM 峰值显存。
- 对称输入下 `outgoing` 与 `incoming` 严格等价；一般输入下满足转置对偶性（$T_{\text{in}}(Z^T) = T_{\text{out}}(Z)$）。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L4-01` · `triangle_multiplicative_update`（CANN 原型名：`TriangleMultiplicativeUpdate`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Cube_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | AlphaFold 2/3 (Nature 2021/2024) & GPU MODE BioML TriMul 竞赛 — 强制 2D 残基距离满足三角不等式，结构生物头号算子 |
| **源模型与关联库 / Issues** | 源模型：`AlphaFold2/3, Boltz-1/2, OpenFold, Protenix, Chai-1` · 关联库/Issue：`cuEquivariance, GPU MODE TriMul, boltz issues, VitaKernels` |
| **遴选理由** | 结构生物学头号明星算子, Boltz/Chai-1高频OOM与Triton锁版本痛点, 极适配昇腾Cube |
| **上游源码血统（Pinned SHA）** | 仓库：`aqlaboratory/openfold` · Commit：`be2ec1841f`（完整 SHA `be2ec1841f16c966c65ae0e7599ebbadc725757d`） · 源文件：`openfold/model/triangular_multiplicative_update.py` · 符号：`TriangleMultiplicativeUpdate` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `aqlaboratory/openfold` · Stars: **3,468★** · 累计 Issue/PR: **593** · 最近提交: `2025-12-16` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **53,333**（年均 10667/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`z` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, C]`); `mask` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N]`); `ln_in_w` (['float32', 'bfloat16', 'float16'], shape: `[C]`); `ln_in_b` (['float32', 'bfloat16', 'float16'], shape: `[C]`); `w_a_proj` (['float32', 'bfloat16', 'float16'], shape: `[C, C_h]`); `b_a_proj` (['float32', 'bfloat16', 'float16'], shape: `[C_h]`); `w_a_gate` (['float32', 'bfloat16', 'float16'], shape: `[C, C_h]`); `b_a_gate` (['float32', 'bfloat16', 'float16'], shape: `[C_h]`); `w_b_proj` (['float32', 'bfloat16', 'float16'], shape: `[C, C_h]`); `b_b_proj` (['float32', 'bfloat16', 'float16'], shape: `[C_h]`); `w_b_gate` (['float32', 'bfloat16', 'float16'], shape: `[C, C_h]`); `b_b_gate` (['float32', 'bfloat16', 'float16'], shape: `[C_h]`); `ln_out_w` (['float32', 'bfloat16', 'float16'], shape: `[C_h]`); `ln_out_b` (['float32', 'bfloat16', 'float16'], shape: `[C_h]`); `w_out` (['float32', 'bfloat16', 'float16'], shape: `[C_h, C]`); `b_out` (['float32', 'bfloat16', 'float16'], shape: `[C]`); `w_g_out` (['float32', 'bfloat16', 'float16'], shape: `[C, C]`); `b_g_out` (['float32', 'bfloat16', 'float16'], shape: `[C]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, C]`)
  * **属性（Attrs）**：`mode` (default=`outgoing`); `eps` (default=`1e-05`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

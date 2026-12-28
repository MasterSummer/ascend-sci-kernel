# `M4-L4-02`: `triangle_self_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenFold (`aqlaboratory/openfold`, `TriangleAttention`)、AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 13 & 14)、AlphaFold 3、DeepSpeed4Science (`DS4Sci_EvoformerAttention`)、Protenix (`#379`)、NVIDIA cuEquivariance

## 数学定义

Evoformer / Pairformer 2D 残基对网格上的**起始节点 / 终止节点三角自注意力（Triangle Self-Attention）**，严格对齐 OpenFold `TriangleAttention` 的加性掩码偏置 `inf * (mask - 1)` 语义，同时覆盖非 16/32 倍数任意序列长度 $N$ 及全掩码行/列下的零 `NaN` 前反向数值稳定性。

给定输入：
- 2D 对网格上的查询、键、值与输出门控 $Q, K, V, G \in \mathbb{R}^{B \times N \times N \times H \times D}$；
- 共享 2D 三角偏置 $B_{\text{pair}} \in \mathbb{R}^{B \times H \times N \times N}$；
- 二值 2D 对掩码 $m \in \{0, 1\}^{B \times N \times N}$（允许存在全零行或全零列）；
- 属性 `mode`（`"starting"` 或 `"ending"`）、`scale`（`<= 0` 时自动取 $1/\sqrt{D}$）、`inf`（默认 `1e9`）。

计算公式：
- **起始节点模式（`mode == "starting"`，固定行 $i$，沿列 $j \to k$ 做注意力）**：
  $$S_{b,i,h,j,k} = \langle \text{scale} \cdot Q_{b,i,j,h}, K_{b,i,k,h} \rangle + \text{inf} \cdot (m_{b,i,k} - 1) + B_{\text{pair}, b,h,j,k}$$
  $$P_{b,i,h,j,k} = \mathrm{softmax}_k(S_{b,i,h,j,k}), \qquad O_{b,i,j,h} = \left(\sum_{k=0}^{N-1} P_{b,i,h,j,k}\, V_{b,i,k,h}\right) \odot \sigma(G_{b,i,j,h})$$
- **终止节点模式（`mode == "ending"`，固定列 $j$，沿行 $i \to k$ 做注意力，对应 AF2 Algorithm 14）**：
  $$S_{b,j,h,i,k} = \langle \text{scale} \cdot Q_{b,i,j,h}, K_{b,k,j,h} \rangle + \text{inf} \cdot (m_{b,k,j} - 1) + B_{\text{pair}, b,h,k,i}$$
  等价于将 $Q, K, V, G, m$ 沿 $(1, 2)$ 转置、$B_{\text{pair}}$ 沿 $(-2, -1)$ 转置后执行 `starting` 模式再转置输出。

## 契约与优化提示
- OpenFold 的有限大常数加性偏置 $\text{inf} \cdot (m - 1)$ 在整行/整列全掩码时经 Softmax 平移不变性天然避免 `NaN`（前向与反向均有限）。
- 朴素实现会物化 $[B, N, H, N, N]$ 五维注意力张量引发 $O(N^3)$ 显存爆炸；在线分块 Flash 融合可将显存从 $O(N^3)$ 降至 $O(N^2)$。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L4-02` · `triangle_self_attention`（CANN 原型名：`TriangleSelfAttention`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Cube_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | AlphaFold 2/3 (Nature 2021/2024) & DeepSpeed4Science (Microsoft, 2023) — 显存爆炸核心点，定制核可降显存 13× |
| **源模型与关联库 / Issues** | 源模型：`AlphaFold2/3, Boltz-1/2, OpenFold, Protenix` · 关联库/Issue：`cuEquivariance, DS4Sci_EvoformerAttention, Protenix#379, VitaKernels` |
| **遴选理由** | Evoformer/Pairformer最大显存黑洞, Protenix#379暴露非对齐S下NaN梯度真Bug |
| **上游源码血统（Pinned SHA）** | 仓库：`aqlaboratory/openfold` · Commit：`be2ec1841f`（完整 SHA `be2ec1841f16c966c65ae0e7599ebbadc725757d`） · 源文件：`openfold/model/triangular_attention.py` · 符号：`TriangleAttention` · 协议：`Apache-2.0` |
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
  * **输入（Inputs）**：`q` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, H, D]`); `k` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, H, D]`); `v` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, H, D]`); `pair_bias` (['float32', 'bfloat16', 'float16'], shape: `[B, H, N, N]`); `mask` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N]`); `gate` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, H, D]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, N, N, H, D]`)
  * **属性（Attrs）**：`mode` (default=`starting`); `scale` (default=`0.0`); `inf` (default=`1000000000.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

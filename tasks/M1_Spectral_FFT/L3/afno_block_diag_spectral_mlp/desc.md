# `M1-L3-06`: `afno_block_diag_spectral_mlp`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`NVlabs/FourCastNet` (`networks/afnonet.py`, class `AFNO2D`)、`AFNO` (*Guibas et al., ICLR 2022*)、`FourCastNet` (*Pathak et al., 2022*)、华为 `MindEarth`

## 数学定义

与上游 `NVlabs/FourCastNet`（`networks/afnonet.py` 中 `AFNO2D.forward`）逐行对齐的自适应傅里叶神经算子核心频域 Token 混合层。输入特征场 $x \in \mathbb{R}^{B \times H \times W \times C}$（$C = K \cdot D_b$ 划分为 $K$ 个对角块，每块通道数 $D_b$），经 2D 正交实数 FFT 后，在 FourCastNet 双轴模式窗口内执行共享权重的块对角双层复数 MLP 与软阈值收缩，最后逆 FFT 返回物理空间并叠加残差：

1. **2D 正交实数 FFT 与块重排**：
   $$
   \hat{x} = \operatorname{reshape}\!\bigl(\operatorname{RFFT2}_{\text{ortho}}(x, \text{dim}=(1, 2)),\; [B, H, \lfloor W/2 \rfloor + 1, K, D_b]\bigr)
   $$
   按 `AFNO2D` 原始切片规则计算 `total_modes = H // 2 + 1`、`kept_modes = int(total_modes * hard_thresholding_fraction)`，仅对双轴切片 $S = (:, [\text{total\_modes} - \text{kept\_modes} : \text{total\_modes} + \text{kept\_modes}],\; [:\text{kept\_modes}])$ 执行频域 MLP，其余频点置零。
2. **块对角复数双层 MLP**（权重/偏置前导维 `2` 存实部 `[0]` 与虚部 `[1]`，与 `AFNO2D.w1/b1/w2/b2` 布局一致）：
   $$
   \begin{aligned}
   o_{1,\text{re}}[S] &= \operatorname{ReLU}(\hat{x}_{\text{re}}[S] W_{1,\text{re}} - \hat{x}_{\text{im}}[S] W_{1,\text{im}} + b_{1,\text{re}}) \\
   o_{1,\text{im}}[S] &= \operatorname{ReLU}(\hat{x}_{\text{im}}[S] W_{1,\text{re}} + \hat{x}_{\text{re}}[S] W_{1,\text{im}} + b_{1,\text{im}}) \\
   o_{2,\text{re}}[S] &= o_{1,\text{re}}[S] W_{2,\text{re}} - o_{1,\text{im}}[S] W_{2,\text{im}} + b_{2,\text{re}} \\
   o_{2,\text{im}}[S] &= o_{1,\text{im}}[S] W_{2,\text{re}} + o_{1,\text{re}}[S] W_{2,\text{im}} + b_{2,\text{im}}
   \end{aligned}
   $$
3. **软阈值稀疏收缩（Soft-Thresholding Shrinkage）**：
   $$
   \tilde{y} = \operatorname{view\_as\_complex}\!\bigl(\operatorname{softshrink}(\operatorname{stack}([o_{2,\text{re}}, o_{2,\text{im}}], -1),\; \lambda = \text{sparsity\_threshold})\bigr)
   $$
4. **2D 正交逆实数 FFT 与残差连接**：
   $$
   \text{out} = \operatorname{cast}_{\text{dtype}}\!\bigl(\operatorname{IRFFT2}_{\text{ortho}}(\tilde{y}, s=(H, W), \text{dim}=(1, 2))\bigr) + \mathbb{I}[\text{residual}] \cdot x
   $$

## 契约与优化提示
- 输入采用 FourCastNet 标准 channel-last `[B, H, W, C]`，权重采用前导实虚轴 `[2, K, D_b, D_h]`，每个实/虚块内存完全连续，便于直接映射至昇腾 Cube 单元。
- 复数线性层全部拆分为 4 次实数 `torch.einsum`（零 `DT_COMPLEX64` BatchMatMul），100% 兼容昇腾 CANN 8.3。
- 支持 `float32` / `bfloat16` / `float16`（低精度输入时 FFT 与复数 MLP 在 FP32 累加后转回输入精度再加残差）。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-06` · `afno_block_diag_spectral_mlp`（CANN 原型名：`AfnoBlockDiagSpectralMlp`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP16/FP32/Complex64` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather;Fluid` · 潜在服务套件：`MindEarth` |
| **从哪来（代表论文 / 项目）** | AFNO (Guibas et al., ICLR 2022) & FourCastNet (2022) — 频域块对角 MLP + 软阈值实现全球 0.25° 气象预报 |
| **源模型与关联库 / Issues** | 源模型：`FourCastNet` · 关联库/Issue：`DeepKernelBench, MindEarth` |
| **遴选理由** | 气象大模型FourCastNet与ORNL DeepKernelBench标杆算子, 融合块对角频域MLP与软阈值 |
| **上游源码血统（Pinned SHA）** | 仓库：`NVlabs/FourCastNet` · Commit：`93360c1720`（完整 SHA `93360c1720a9f97aabf970689f21c9fad8737788`） · 源文件：`networks/afnonet.py` · 符号：`AFNO2D.forward` · 协议：`BSD-3-Clause` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `NVlabs/FourCastNet` · Stars: **710★** · 累计 Issue/PR: **30** · 最近提交: `2023-10-02` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **2,101**（年均 525/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16', 'float16'], shape: `[B, H, W, C]`); `w1` (['float32', 'bfloat16', 'float16'], shape: `[2, K, D_b, D_h]`); `b1` (['float32', 'bfloat16', 'float16'], shape: `[2, K, D_h]`); `w2` (['float32', 'bfloat16', 'float16'], shape: `[2, K, D_h, D_b]`); `b2` (['float32', 'bfloat16', 'float16'], shape: `[2, K, D_b]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[B, H, W, C]`)
  * **属性（Attrs）**：`sparsity_threshold` (default=`0.01`); `hard_thresholding_fraction` (default=`1.0`); `residual` (default=`True`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

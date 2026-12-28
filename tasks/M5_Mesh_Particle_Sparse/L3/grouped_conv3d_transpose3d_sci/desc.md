# `M5-L3-08`: `grouped_conv3d_transpose3d_sci`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`
- **来源模型与代表工作**：`MIC-DKFZ/nnUNet` (*Isensee et al., Nature Methods 2021*; commit `f672540abfed7dbb76e99974192ee09f6a4abdcd`)、昇腾痛点 `Ascend/pytorch#52` & `#85`（3D 分组卷积与 3D 转置卷积上采样组合）

## 数学定义

在三维医学影像分割（CT / MRI 体积分割，如 nnU-Net 3D FullRes 解码器）与三维科学体数据重建中，对五维体特征张量 $x \in \mathbb{R}^{B \times C_{\text{in}} \times D \times H \times W}$ 连续执行标准 nnU-Net 3D 解码上采样块：

1. **分组 3D 空间卷积**（`groups` $\in \{1, 2, 4, 8\}$）：
   $$h_1 = \operatorname{Conv3d}\bigl(x;\; W_{\text{conv}}, b_{\text{conv}}, \text{stride}=1, \text{padding}=p_{\text{conv}}, \text{groups}=g\bigr) \in \mathbb{R}^{B \times C_{\text{mid}} \times D' \times H' \times W'}$$
2. **3D 实例归一化**（每样本每通道在 $(D', H', W')$ 空间维独立计算均值与有偏方差，含仿射缩放偏移）：
   $$\mu_{b,c} = \frac{1}{D'H'W'}\sum_{d,h,w} h_1[b,c,d,h,w], \qquad \sigma^2_{b,c} = \frac{1}{D'H'W'}\sum_{d,h,w}\bigl(h_1[b,c,d,h,w] - \mu_{b,c}\bigr)^2$$
   $$h_2[b,c,d,h,w] = \gamma_c \frac{h_1[b,c,d,h,w] - \mu_{b,c}}{\sqrt{\sigma^2_{b,c} + \varepsilon}} + \beta_c$$
3. **LeakyReLU 激活**：
   $$h_3 = \operatorname{LeakyReLU}(h_2;\; \alpha)$$
4. **3D 转置卷积上采样**（`up_stride` $= 2$ 典型 2x 体素上采样，支持分组 `up_groups`）：
   $$y = \operatorname{ConvTranspose3d}\bigl(h_3;\; W_{\text{deconv}}, b_{\text{deconv}}, \text{stride}=s_{\text{up}}, \text{padding}=0, \text{groups}=g_{\text{up}}\bigr)$$

## 契约与物理性质
- **严格等价于标准 PyTorch 模块序列**：与 `nn.Sequential(nn.Conv3d, nn.InstanceNorm3d(affine=True), nn.LeakyReLU, nn.ConvTranspose3d)` 在 FP64 下实现 1:1 精确对齐（`< 1e-12`）。
- **多形态硬件覆盖**：覆盖 `groups` $\in \{1, 2, 4, 8\}$、步长 2 的 3D 转置卷积、非对齐素数/奇数 $(D, H, W)$ 体尺寸以及 FP32 / BF16 混合精度。
- **融合与内存优化提示**：将 `InstanceNorm3d` + `LeakyReLU` 融合至 `Conv3d` 输出片上写回路径，并在 `ConvTranspose3d` 中采用隐式 GEMM / Winograd / col2im 融合可显著降低 5D 特征图 HBM 流量。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L3-08` · `grouped_conv3d_transpose3d_sci`（CANN 原型名：`GroupedConv3dTranspose3dSci`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Cube_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/BF16` |
| **适用科学域 & 业务需求映射** | 科学域：`BioImaging;Fluid;Weather` · 潜在服务套件：`General_AI4Sci;MindFlow` |
| **从哪来（代表论文 / 项目）** | nnU-Net (Isensee et al., Nature Methods 2021, 15,232 cites, 234k PyPI/30d) & Ascend/pytorch#52,#85 |
| **源模型与关联库 / Issues** | 源模型：`nnU-Net v2, MONAI 3D U-Net` · 关联库/Issue：`MIC-DKFZ/nnUNet, Ascend/pytorch#52, Ascend/pytorch#85` |
| **遴选理由** | 同时命中 1.5 万引顶刊第一经典(nnU-Net)与 Ascend/pytorch#52/#85 昇腾 ConvTranspose3d/分组 Conv3d 实报缺口 |
| **上游源码血统（Pinned SHA）** | 仓库：`MIC-DKFZ/nnUNet` · Commit：`f672540abf`（完整 SHA `f672540abfed7dbb76e99974192ee09f6a4abdcd`） · 源文件：`nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py` · 符号：`3D PlainConvUNet decoder block (Conv3d + InstanceNorm3d + LeakyReLU + ConvTranspose3d)` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `MIC-DKFZ/nnUNet` · Stars: **9,206★** · 累计 Issue/PR: **3,142** · 最近提交: `2026-12-28` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **234,189** · OpenAlex 实测引用: **15,232**（年均 2539/年）· 验活分级: **`T1_HighUsage`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32', 'bfloat16'], shape: `[B, C_in, D, H, W]`); `conv_weight` (['float32', 'bfloat16'], shape: `[C_mid, C_in // groups, kD, kH, kW]`); `conv_bias` (['float32', 'bfloat16'], shape: `[C_mid]`); `norm_weight` (['float32', 'bfloat16'], shape: `[C_mid]`); `norm_bias` (['float32', 'bfloat16'], shape: `[C_mid]`); `deconv_weight` (['float32', 'bfloat16'], shape: `[C_mid, C_out // up_groups, uD, uH, uW]`); `deconv_bias` (['float32', 'bfloat16'], shape: `[C_out]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16'], shape: `[B, C_out, D_out, H_out, W_out]`)
  * **属性（Attrs）**：`groups` (default=`1`); `up_groups` (default=`1`); `conv_padding` (default=`1`); `up_stride` (default=`2`); `eps` (default=`1e-05`); `negative_slope` (default=`0.01`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.02` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

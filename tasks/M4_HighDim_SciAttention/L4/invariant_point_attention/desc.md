# `M4-L4-03`: `invariant_point_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：OpenFold (`aqlaboratory/openfold`, `InvariantPointAttention`)、AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 22)、RFdiffusion (*Watson et al., Nature 2023*)、FrameDiff、华为 MindSPONGE

## 数学定义

蛋白质 3D 骨架折叠与扩散生成的核心几何注意力算子 **Invariant Point Attention (IPA)**，严格对齐 OpenFold `InvariantPointAttention`（含方形加性掩码 `inf * (m_i m_j - 1)` 与 `(o_scalar, o_pt_x, o_pt_y, o_pt_z, o_pt_norm, o_pair)` 输出拼接布局）：在局部刚体坐标系 $T_i = (R_i, t_i) \in \mathrm{SE}(3)$ 下融合**标量注意力、2D 残基对偏置注意力与 3D 刚体点欧氏距离注意力**三路分支，并将聚合后的全局 3D 点逆变换回残基局部坐标系，使全部输出特征严格满足 **$\mathrm{SE}(3)$ 全局刚体不变性**。

给定输入：
- 标量查询/键/值 $q_s, k_s, v_s \in \mathbb{R}^{B \times N \times H \times D_s}$；
- 局部坐标系 3D 点查询/键 $q_p, k_p \in \mathbb{R}^{B \times N \times H \times P_q \times 3}$ 与点值 $v_p \in \mathbb{R}^{B \times N \times H \times P_v \times 3}$；
- 2D 对偏置 $b_{\text{pair}} \in \mathbb{R}^{B \times N \times N \times H}$ 与 2D 对表征 $z \in \mathbb{R}^{B \times N \times N \times C_z}$；
- 残基刚体旋转 $R \in \mathrm{SO}(3)^{B \times N \times 3 \times 3}$ 与平移 $t \in \mathbb{R}^{B \times N \times 3}$；
- 每头原始点距离权重 $\gamma_{\text{raw}} \in \mathbb{R}^H$（经 $\gamma_h = \mathrm{softplus}(\gamma_{\text{raw}, h})$ 映射为正值）；
- 二值残基掩码 $m \in \{0, 1\}^{B \times N}$；属性 `eps`（默认 `1e-8`）、`inf`（默认 `1e5`）。

计算流程（OpenFold `InvariantPointAttention.forward`）：
1. **局部点前向刚体变换至全局坐标系**：
   $$q^{\text{glob}}_{b,i,h,p} = R_{b,i} q_{p,b,i,h,p} + t_{b,i},\quad k^{\text{glob}}_{b,j,h,p} = R_{b,j} k_{p,b,j,h,p} + t_{b,j},\quad v^{\text{glob}}_{b,j,h,p} = R_{b,j} v_{p,b,j,h,p} + t_{b,j}$$
2. **三分支融合注意力 logits 与方形加性掩码 Softmax**：
   $$L_{b,h,i,j} = \sqrt{\frac{1}{3 D_s}} \langle q_{s,b,i,h}, k_{s,b,j,h} \rangle + \sqrt{\frac{1}{3}}\, b_{\text{pair},b,i,j,h} - \frac{\gamma_h}{2}\sqrt{\frac{1}{3 \cdot \frac{9}{2} P_q}} \sum_{p=0}^{P_q-1} \bigl\|q^{\text{glob}}_{b,i,h,p} - k^{\text{glob}}_{b,j,h,p}\bigr\|_2^2$$
   $$M_{b,i,j} = \text{inf} \cdot (m_{b,i} m_{b,j} - 1),\qquad A_{b,h,i,j} = \mathrm{softmax}_j\bigl(L_{b,h,i,j} + M_{b,i,j}\bigr)$$
3. **三分支聚合与点逆变换**：
   - Scalar 分支：$o^{\text{scalar}}_{b,i,h,d} = \sum_j A_{b,h,i,j}\, v_{s,b,j,h,d}$
   - Point 分支（全局加权后逆变换回 $T_i$ 局部坐标并附带模长）：
     $$o^{\text{pts}}_{b,i,h,p} = R_{b,i}^T \left(\sum_j A_{b,h,i,j}\, v^{\text{glob}}_{b,j,h,p} - t_{b,i}\right),\quad o^{\text{norm}}_{b,i,h,p} = \sqrt{\bigl\|o^{\text{pts}}_{b,i,h,p}\bigr\|_2^2 + \epsilon}$$
   - Pair 分支：$o^{\text{pair}}_{b,i,h,c} = \sum_j A_{b,h,i,j}\, z_{b,i,j,c}$
4. **OpenFold 输出拼接布局**：
   将 $o^{\text{pts}}$ 展平为 $[B, N, H P_v, 3]$ 并沿最后一维 `unbind` 为 $(o^{\text{pts}}_x, o^{\text{pts}}_y, o^{\text{pts}}_z)$，按 OpenFold 顺序拼接为 $(o^{\text{scalar}}, o^{\text{pts}}_x, o^{\text{pts}}_y, o^{\text{pts}}_z, o^{\text{norm}}, o^{\text{pair}}) \in \mathbb{R}^{B \times N \times H(D_s + 4 P_v + C_z)}$。

## 契约与优化提示
- 对所有刚体帧施加任意全局变换 $(R_g, t_g) \in \mathrm{SE}(3)$（$R_i \leftarrow R_g R_i,\; t_i \leftarrow R_g t_i + t_g$），输出 `out` 严格保持不变。
- 避免用 $\|q\|^2 + \|k\|^2 - 2 q \cdot k$ 展开计算全局点距离，直接相减再求平方可在大平移 $t_g$ 下避免灾难性抵消。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L4-03` · `invariant_point_attention`（CANN 原型名：`InvariantPointAttention`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L4`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32/BF16` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | AlphaFold 2 (Nature 2021) & RFdiffusion (Watson et al., Nature 2023) — 在 3D 刚体局部坐标系下做几何等变注意力 |
| **源模型与关联库 / Issues** | 源模型：`AlphaFold2, OpenFold, FrameDiff, RFDiffusion` · 关联库/Issue：`FastFold, OpenFold, MindSPONGE, VitaKernels` |
| **遴选理由** | 蛋白3D骨架生成/折叠核心几何注意力, 融合刚体坐标变换与多分支注意力 |
| **上游源码血统（Pinned SHA）** | 仓库：`aqlaboratory/openfold` · Commit：`be2ec1841f`（完整 SHA `be2ec1841f16c966c65ae0e7599ebbadc725757d`） · 源文件：`openfold/model/structure_module.py` · 符号：`InvariantPointAttention` · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 8.882e-16`） |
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
  * **输入（Inputs）**：`q_scalar` (['float32', 'bfloat16'], shape: `[B, N, H, D_s]`); `k_scalar` (['float32', 'bfloat16'], shape: `[B, N, H, D_s]`); `v_scalar` (['float32', 'bfloat16'], shape: `[B, N, H, D_s]`); `q_pts` (['float32', 'bfloat16'], shape: `[B, N, H, P_q, 3]`); `k_pts` (['float32', 'bfloat16'], shape: `[B, N, H, P_q, 3]`); `v_pts` (['float32', 'bfloat16'], shape: `[B, N, H, P_v, 3]`); `pair_bias` (['float32', 'bfloat16'], shape: `[B, N, N, H]`); `pair_repr` (['float32', 'bfloat16'], shape: `[B, N, N, C_z]`); `rot` (['float32', 'bfloat16'], shape: `[B, N, 3, 3]`); `trans` (['float32', 'bfloat16'], shape: `[B, N, 3]`); `head_weights` (['float32', 'bfloat16'], shape: `[H]`); `mask` (['float32', 'bfloat16'], shape: `[B, N]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16'], shape: `[B, N, H*(D_s+4*P_v+C_z)]`)
  * **属性（Attrs）**：`eps` (default=`1e-08`); `inf` (default=`100000.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

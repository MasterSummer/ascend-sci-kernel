# `M4-L3-04`: `fape_rigid_frame_loss`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 28 `computeFAPE`)、OpenFold、华为 MindSPONGE

## 数学定义

蛋白质 3D 折叠监督训练核心损失 **Frame Aligned Point Error (FAPE)**：将每个预测/真实原子坐标逆变换到所有局部刚体坐标系（Rigid Frame）下计算截断 $L_2$ 距离并按有效掩码求均值，严格满足 **$\mathrm{SE}(3)$ 刚体不变性**（且对镜像反射敏感，保留手性）。

给定输入：
- 预测与真实刚体旋转矩阵 $R^{\text{pred}}, R^{\text{true}} \in \mathrm{SO}(3)^{B \times N_f \times 3 \times 3}$；
- 预测与真实刚体平移向量 $t^{\text{pred}}, t^{\text{true}} \in \mathbb{R}^{B \times N_f \times 3}$；
- 预测与真实 3D 点坐标 $x^{\text{pred}}, x^{\text{true}} \in \mathbb{R}^{B \times N_p \times 3}$；
- 有效刚体帧掩码 $m^f \in \{0, 1\}^{B \times N_f}$ 与有效点掩码 $m^p \in \{0, 1\}^{B \times N_p}$；
- 属性：截断距离 $d_{\text{clamp}} > 0$（默认 `10.0` Å）、归一化尺度 $Z > 0$（默认 `10.0` Å）、平滑项 $\epsilon > 0$（默认 `1e-4`）。

计算公式：
1. **刚体局部坐标逆变换**：
   $$x^{\text{pred}}_{b,i,j} = (R^{\text{pred}}_{b,i})^T \bigl(x^{\text{pred}}_{b,j} - t^{\text{pred}}_{b,i}\bigr), \quad x^{\text{true}}_{b,i,j} = (R^{\text{true}}_{b,i})^T \bigl(x^{\text{true}}_{b,j} - t^{\text{true}}_{b,i}\bigr)$$
2. **截断 $L_2$ 距离与缩放**：
   $$d_{b,i,j} = \sqrt{\bigl\|x^{\text{pred}}_{b,i,j} - x^{\text{true}}_{b,i,j}\bigr\|_2^2 + \epsilon}, \quad e_{b,i,j} = \frac{\min(d_{b,i,j},\, d_{\text{clamp}})}{Z}$$
3. **按样本加权平均损失**：
   $$\mathcal{L}_b = \frac{\sum_{i=0}^{N_f-1}\sum_{j=0}^{N_p-1} m^f_{b,i}\, m^p_{b,j}\, e_{b,i,j}}{\sum_{i=0}^{N_f-1}\sum_{j=0}^{N_p-1} m^f_{b,i}\, m^p_{b,j} + 10^{-8}}$$

## 契约与优化提示
- 对预测结构施加任意全局刚体变换 $(R_g, t_g) \in \mathrm{SE}(3)$，同时对真实结构施加独立刚体变换 $(R_h, t_h) \in \mathrm{SE}(3)$，输出 $\mathcal{L}$ 保持严格不变。
- 朴素反向会物化 $[B, N_f, N_p, 3]$ 全部帧-点局部差向量，融合分块归约可将该中间显存降至 $O(B \cdot (N_f + N_p))$。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M4-L3-04` · `fape_rigid_frame_loss`（CANN 原型名：`FapeRigidFrameLoss`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M4_HighDim_SciAttention` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`StructuralBio` · 潜在服务套件：`MindSPONGE` |
| **从哪来（代表论文 / 项目）** | AlphaFold 2 (Nature 2021) & 华为 MindSPONGE — SE(3) 不变刚体框架点误差损失，决定折叠 3D 精度 |
| **源模型与关联库 / Issues** | 源模型：`AlphaFold2, OpenFold, MindSPONGE` · 关联库/Issue：`OpenFold, MindSPONGE` |
| **遴选理由** | 蛋白结构训练核心损失, 朴素反向保存全部帧-点距离矩阵极耗显存 |
| **上游源码血统（Pinned SHA）** | 仓库：`aqlaboratory/openfold` · Commit：`be2ec1841f`（完整 SHA `be2ec1841f16c966c65ae0e7599ebbadc725757d`） · 源文件：`openfold/model/triangular_multiplicative_update.py`, `openfold/model/triangular_attention.py`, `openfold/model/outer_product_mean.py`, `openfold/model/structure_module.py` · 符号：— · 协议：`Apache-2.0` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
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
  * **输入（Inputs）**：`pred_rot` (['float32'], shape: `[B, N_f, 3, 3]`); `pred_trans` (['float32'], shape: `[B, N_f, 3]`); `pred_pos` (['float32'], shape: `[B, N_p, 3]`); `true_rot` (['float32'], shape: `[B, N_f, 3, 3]`); `true_trans` (['float32'], shape: `[B, N_f, 3]`); `true_pos` (['float32'], shape: `[B, N_p, 3]`); `frame_mask` (['float32'], shape: `[B, N_f]`); `pos_mask` (['float32'], shape: `[B, N_p]`)
  * **输出（Outputs）**：`loss` (['float32'], shape: `[B]`)
  * **属性（Attrs）**：`clamp_distance` (default=`10.0`); `length_scale` (default=`10.0`); `eps` (default=`0.0001`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

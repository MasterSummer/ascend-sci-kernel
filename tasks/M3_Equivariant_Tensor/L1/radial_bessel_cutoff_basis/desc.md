# `M3-L1-01`: `radial_bessel_cutoff_basis`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L1`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：DimeNet (*ICLR 2020*)、MACE (*NeurIPS 2022*)、NequIP (*Nat. Commun. 2022*)、EquiformerV2 (*ICLR 2024*)

## 数学定义

将 3D 原子图中的成对边距离 $r_e \ge 0$（$e = 0, \dots, E-1$）映射为带有 $C^2$ 光滑多项式截断包络的径向基展开（支持球贝塞尔基 `"bessel"` 与高斯径向基 `"gaussian"`），用于所有 3D 等变原子图网络的径向前置编码。

给定边距离向量 $r \in \mathbb{R}_{\ge 0}^{E}$、径向基参数 $\theta \in \mathbb{R}^{K}$（Bessel 模式下为频率 $b_k$，默认 $b_k = \frac{(k+1)\pi}{r_c}$；Gaussian 模式下为径向中心 $\mu_k \in [0, r_c]$），截断半径 $r_c > 0$，多项式阶数 $p \ge 2$：

1. **光滑多项式截断包络**（DimeNet / MACE $C^2$ 截断）：令 $x_e = \operatorname{clip}(r_e / r_c, 0, 1)$，掩码 $m_e = \mathbb{I}(r_e < r_c)$：
   $$
   f_{\text{env}}(r_e) = m_e \cdot \left(1 - \frac{(p+1)(p+2)}{2} x_e^p + p(p+2) x_e^{p+1} - \frac{p(p+1)}{2} x_e^{p+2}\right)
   $$
   该包络在 $r = 0$ 处满足 $f_{\text{env}}(0) = 1$，在截断处 $r = r_c$ 处满足 $f_{\text{env}}(r_c) = f'_{\text{env}}(r_c) = f''_{\text{env}}(r_c) = 0$，确保基于能量求导的原子力与应力在截断边界连续光滑。

2. **径向基函数 $B_k(r_e)$**：
   - `"bessel"`（零阶球贝塞尔径向基，使用 $\operatorname{sinc}$ 消除 $r=0$ 奇点）：
     $$
     B_k(r_e) = \sqrt{\frac{2}{r_c}} \cdot \frac{\sin(b_k r_e)}{r_e} = \sqrt{\frac{2}{r_c}} \, b_k \, \operatorname{sinc}\!\left(\frac{b_k r_e}{\pi}\right)
     $$
   - `"gaussian"`（高斯径向基，宽度系数 $\gamma > 0$）：
     $$
     B_k(r_e) = \exp\!\left(-\gamma (r_e - \mu_k)^2\right)
     $$

3. **融合输出** $\text{out} \in \mathbb{R}^{E \times K}$：
   $$
   \text{out}_{e, k} = B_k(r_e) \cdot f_{\text{env}}(r_e)
   $$

## 契约与优化提示
- $r_e \ge r_c$ 时输出严格为 $0$，且先截断 $x_e \le 1$ 可避免 $x_e^{p+2}$ 在半精度（FP16/BF16）下溢出。
- 将 `sinc` / `exp` 与多项式包络计算融合在单 Pass 向量核中，可避免中间 `[E]` 与 `[E, K]` 边张量的多次 HBM 往返。
- 需支持对 `r` 与 `basis_params` 的前向与反向梯度计算。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L1-01` · `radial_bessel_cutoff_basis`（CANN 原型名：`RadialBesselCutoffBasis`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L1`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Vector_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Materials;Chemistry;MD` · 潜在服务套件：`MindChemistry;MindSPONGE` |
| **从哪来（代表论文 / 项目）** | DimeNet (Gasteiger et al., ICLR 2020) & MACE (NeurIPS 2022) — 用贝塞尔径向基与平滑截断编码原子间距 |
| **源模型与关联库 / Issues** | 源模型：`MACE, NequIP, EquiformerV2, DeePMD` · 关联库/Issue：`e3nn, nvalchemiops` |
| **遴选理由** | 几乎所有3D原子图网络必经前端, 融合可消除大量边张量读写与碎片Launch |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `e3nn, nvalchemiops`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`r` (['float32', 'bfloat16', 'float16'], shape: `[E]`); `basis_params` (['float32', 'bfloat16', 'float16'], shape: `[K]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16', 'float16'], shape: `[E, K]`)
  * **属性（Attrs）**：`r_cutoff` (default=`5.0`); `p` (default=`6`); `basis_type` (default=`bessel`); `gamma` (default=`1.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.0005`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

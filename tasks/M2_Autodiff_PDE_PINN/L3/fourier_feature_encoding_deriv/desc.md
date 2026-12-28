# `M2-L3-08`: `fourier_feature_encoding_deriv`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：Fourier Features (*Tancik et al., NeurIPS 2020*)、Multi-Scale Fourier PINN (*Wang et al., CMAME 2021*)、PhysicsNeMo、DeepXDE

## 数学定义

多尺度傅里叶特征编码前端及其解析一阶/二阶空间导数单 Pass 融合算子。给定空间坐标 $X \in \mathbb{R}^{N \times D}$、随机/多尺度频率矩阵 $B \in \mathbb{R}^{M \times D}$ 与频率缩放因子 $s = \text{scale}$，记缩放频率矩阵 $W = s B \in \mathbb{R}^{M \times D}$、相位 $\Theta = X W^\top \in \mathbb{R}^{N \times M}$，同步计算：

1. **傅里叶特征编码**：
   $$
   \gamma(x) = \big[\cos(\Theta),\; \sin(\Theta)\big] \in \mathbb{R}^{N \times 2M}
   $$
2. **一阶空间雅可比导数**：
   $$
   \frac{\partial \cos(\Theta_{n, m})}{\partial x_{n, d}} = -\sin(\Theta_{n, m}) W_{m, d}, \qquad
   \frac{\partial \sin(\Theta_{n, m})}{\partial x_{n, d}} = \cos(\Theta_{n, m}) W_{m, d}
   $$
   拼接为 $\nabla_x \gamma \in \mathbb{R}^{N \times 2M \times D}$。
3. **二阶空间拉普拉斯（对角 Hessian 迹）**：
   $$
   \Delta_x \gamma_{n, m} = -\|W_m\|_2^2\, \gamma_{n, m} \in \mathbb{R}^{N \times 2M}
   $$

## 契约与优化提示
- 一次 `sincos` 向量化计算即可复用生成特征值、一阶雅可比与二阶拉普拉斯，完全避免在 PINN 前向/反向中重复计算三角函数与构建高阶 Autograd 图。
- 支持对坐标 `x` 与可学习频率矩阵 `B` 的反向梯度传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L3-08` · `fourier_feature_encoding_deriv`（CANN 原型名：`FourierFeatureEncodingDeriv`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L3`** · 优先级 `P1` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`2nd_Order_Autodiff` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Electromagnetics;GeneralPDE` · 潜在服务套件：`MindFlow;MindElec` |
| **从哪来（代表论文 / 项目）** | Fourier Features (Tancik et al., NeurIPS 2020) & Wang et al. (CMAME 2021) — 克服 PINN 低频谱偏差(Spectral Bias) |
| **源模型与关联库 / Issues** | 源模型：`Fourier-Feature PINN, Multi-scale PINN` · 关联库/Issue：`PhysicsNeMo, DeepXDE` |
| **遴选理由** | 现代多尺度PINN解决频谱偏差的标配前端, 解析一二阶导融合可消除大量三角计算冗余 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `PhysicsNeMo, DeepXDE`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`x` (['float32'], shape: `[N, D]`); `B` (['float32'], shape: `[M, D]`)
  * **输出（Outputs）**：`gamma` (['float32'], shape: `[N, 2*M]`); `d_gamma` (['float32'], shape: `[N, 2*M, D]`); `lap_gamma` (['float32'], shape: `[N, 2*M]`)
  * **属性（Attrs）**：`scale` (default=`1.0`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

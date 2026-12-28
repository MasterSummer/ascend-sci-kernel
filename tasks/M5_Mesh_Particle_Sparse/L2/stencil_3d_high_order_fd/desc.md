# `M5-L2-04`: `stencil_3d_high_order_fd`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L2`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Metal-Sci (*ICML DL4Code*)、Berkeley 13 Dwarfs、华为 `MindFlow` / `MindElec`（3D CFD、地震波 RTM 与 FDTD）

## 数学定义

对含 Halo 边界的三维均匀网格标量场 $u \in \mathbb{R}^{B \times D \times H \times W}$（网格步长 $h = \text{dx} > 0$）计算内部有效区域 $\text{lap} \in \mathbb{R}^{B \times (D - 2R) \times (H - 2R) \times (W - 2R)}$ 上的三维拉普拉斯算子 $\Delta_h u \approx \frac{\partial^2 u}{\partial z^2} + \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial x^2}$。

支持五种经典高阶轴向星型与各向同性紧致 3D 有限差分模板（由 `stencil_type` 指定）：

1. **`star_7`**（$R = 1$，经典 7 点 2 阶精度 $O(h^2)$）：
   $$\Delta_h u = \frac{1}{h^2}\left(-6 u_{0,0,0} + \sum_{\|\mathbf{d}\|_1 = 1} u_{\mathbf{d}}\right)$$
2. **`star_13`**（$R = 2$，13 点 4 阶精度 $O(h^4)$）：
   $$\Delta_h u = \frac{1}{h^2}\left(-\frac{15}{2} u_{0,0,0} + \frac{4}{3}\sum_{\|\mathbf{d}\|_1 = 1} u_{\mathbf{d}} - \frac{1}{12}\sum_{\mathbf{d} \in \{\pm 2\mathbf{e}_a\}} u_{\mathbf{d}}\right)$$
3. **`star_19`**（$R = 3$，19 点 6 阶精度 $O(h^6)$）：
   $$\Delta_h u = \frac{1}{h^2}\left(-\frac{49}{6} u_{0,0,0} + \frac{3}{2}\sum_{\|\mathbf{d}\|_1 = 1} u_{\mathbf{d}} - \frac{3}{20}\sum_{\mathbf{d} \in \{\pm 2\mathbf{e}_a\}} u_{\mathbf{d}} + \frac{1}{90}\sum_{\mathbf{d} \in \{\pm 3\mathbf{e}_a\}} u_{\mathbf{d}}\right)$$
4. **`iso_19`**（$R = 1$，Patra-Karttunen 19 点各向同性 Mehrstellen 模板）：
   $$\Delta_h u = \frac{1}{h^2}\left(-4 u_{0,0,0} + \frac{1}{3}\sum_{6\text{ 面邻}} u + \frac{1}{6}\sum_{12\text{ 棱邻}} u\right)$$
5. **`iso_27`**（$R = 1$，O'Reilly-Beck / Patra-Karttunen 27 点各向同性模板）：
   $$\Delta_h u = \frac{1}{h^2}\left(-\frac{64}{15} u_{0,0,0} + \frac{7}{15}\sum_{6\text{ 面邻}} u + \frac{1}{10}\sum_{12\text{ 棱邻}} u + \frac{1}{30}\sum_{8\text{ 角邻}} u\right)$$

## 契约与物理/数值性质
- **多项式精确性**：所有 5 种模板在任意 3D 二次多项式 $u(x,y,z)$ 上均精确还原解析拉普拉斯；`star_13` 对 5 次多项式精确，`star_19` 对 7 次多项式精确。
- **边界契约**：输入须满足 $D, H, W > 2R$，仅输出不含 Halo 的内部有效区域。
- **优化提示**：典型的内存带宽受限 Stencil 范式，重点考察 2.5D/3D Halo 分块缓存（SharedMem/UB）、Z 轴寄存器流水（Register Queue）与零冗余 HBM 读取。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L2-04` · `stencil_3d_high_order_fd`（CANN 原型名：`Stencil3dHighOrderFd`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L2`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Memory_Bound` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Electromagnetics;Heat` · 潜在服务套件：`MindFlow;MindElec` |
| **从哪来（代表论文 / 项目）** | Metal-Sci (ICML DL4Code) & 经典 3D 有限差分 CFD/地震波求解器 — 衡量 GPU/NPU 片上 Halo 缓存与带宽极限 |
| **源模型与关联库 / Issues** | 源模型：`MindFlow, Differentiable CFD/Seismic` · 关联库/Issue：`Metal-Sci, Berkeley Dwarf` |
| **遴选理由** | 科学计算最经典Stencil范式, 直接衡量片上缓存(UB/SharedMem)复用与带宽Roofline |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `Metal-Sci, Berkeley Dwarf`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`u` (['float32'], shape: `[B, D, H, W]`)
  * **输出（Outputs）**：`lap` (['float32'], shape: `[B, D - 2*R, H - 2*R, W - 2*R]`)
  * **属性（Attrs）**：`stencil_type` (default=`star_7`); `dx` (default=`1.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

# `M2-L3-06`: `mesh_cotangent_laplacian_gradient`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P2，硬核挑战 Batch2）
- **来源模型与代表工作**：NVIDIA `PhysicsNeMo-Mesh`（原 Modulus）、Meyer et al. (*VisMath 2003*) 离散外微分（DEC）

## 数学定义

三维非结构化三角网格上的离散微分算子。给定网格顶点坐标 $V \in \mathbb{R}^{N_V \times 3}$、三角形面片拓扑索引 $F \in \mathbb{Z}^{N_F \times 3}$ 及顶点标量/多通道场 $u \in \mathbb{R}^{N_V \times C}$，同步计算：

1. **逐面片离散梯度（Per-Face Discrete Gradient）**：
   对三角形 $(v_0, v_1, v_2)$，记边向量 $e_{01} = v_1 - v_0, e_{20} = v_0 - v_2$，面法向量 $N_f = e_{01} \times (v_2 - v_0)$，面积 $A_f = \frac{1}{2}\|N_f\|_2$，单位法向 $\hat{n}_f = N_f / (2 A_f)$：
   $$
   \nabla_f u = \frac{1}{2 A_f}\Big((u_1 - u_0)(\hat{n}_f \times e_{20}) + (u_2 - u_0)(\hat{n}_f \times e_{01})\Big) \in \mathbb{R}^{N_F \times C \times 3}
   $$

2. **余切权重顶点拉普拉斯-贝尔特拉米算子（Cotangent Laplace-Beltrami）**：
   对每个三角形 $(i, j, k)$ 计算三内角余切 $\cot \alpha_i, \cot \alpha_j, \cot \alpha_k$ 与重心质量矩阵 $M_v = \frac{1}{3}\sum_{f \ni v} A_f$：
   $$
   (\Delta_{\mathcal{M}} u)_v = \frac{1}{M_v + \epsilon} \sum_{f=(i,j,k) \ni v} \frac{1}{2}\Big(\cot \alpha_k (u_j - u_i) + \cot \alpha_j (u_k - u_i)\Big) \in \mathbb{R}^{N_V \times C}
   $$

## 契约与优化提示
- 属于典型的非结构化稀疏 Gather-Compute-Scatter 算子，桥接传统 FEM/DEC 与可微物理网络（MeshGraphNet / PhysicsNeMo）。
- 逐面片几何量（边向量、面积、余切权重）在离散梯度与余切拉普拉斯之间完全共享，融合单 Pass 可显著降低全局显存访存。
- 支持对顶点场 `u` 的反向梯度传播。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M2-L3-06` · `mesh_cotangent_laplacian_gradient`（CANN 原型名：`MeshCotangentLaplacianGradient`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_PINN`** · `M2_Autodiff_PDE_PINN` · **`L3`** · 优先级 `P2` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;SolidMechanics;GeneralPDE` · 潜在服务套件：`MindFlow` |
| **从哪来（代表论文 / 项目）** | NVIDIA PhysicsNeMo-Mesh (原 Modulus) — 直接在三角/四面体网格上定义离散微分算子 |
| **源模型与关联库 / Issues** | 源模型：`Unstructured Mesh PDE/FEM Surrogates` · 关联库/Issue：`PhysicsNeMo-Mesh` |
| **遴选理由** | 非结构化网格离散微分算子, 桥接传统FEM与可微物理网络 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `PhysicsNeMo-Mesh`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`verts` (['float32'], shape: `[V, 3]`); `faces` (['int64'], shape: `[F, 3]`); `u` (['float32'], shape: `[V, C]`)
  * **输出（Outputs）**：`grad_u` (['float32'], shape: `[F, C, 3]`); `lap_u` (['float32'], shape: `[V, C]`)
  * **属性（Attrs）**：`eps` (default=`1e-08`)
* **防作弊红线**：微分/PINN 类算子遵循 `SciKernelBench` 诚实度审计原则：候选实现严禁回退直接调用 `torch.autograd.grad` 偷懒绕过自定义融合导数核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

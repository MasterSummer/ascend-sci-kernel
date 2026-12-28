# `M1-L3-03`: `dct_dst_fast_poisson_solver`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：不可压缩 Navier-Stokes 压力投影法求解器、芯片热/静电场泊松求解、华为 `MindFlow` / `MindElec`

## 数学定义

在均匀网格（步长 $h = \text{dx}$）上，利用 2D / 3D 离散余弦变换（DCT-II）或离散正弦变换（DST-I）与谱特征值除法融合，以 $O(N \log N)$ 复杂度精确求解带非周期壁面边界的离散泊松方程：

$$
-\Delta_h \phi = f \qquad \bigl(f = \text{rhs} \in \mathbb{R}^{B \times H \times W}\;\text{或}\;\mathbb{R}^{B \times D \times H \times W}\bigr)
$$

其中 $-\Delta_h$ 为标准二阶中心差分 5 点（2D）/ 7 点（3D）负拉普拉斯算子：

1. **齐次 Neumann 边界**（`bc_type = "neumann"`，单元中心网格鬼点对称 $\phi_{-1}=\phi_0,\;\phi_{N}=\phi_{N-1}$）：
   - 各轴施加正交 **DCT-II** 变换得到 $\hat{f} = \mathcal{C}_2(f)$；
   - 特征值为 $\lambda_{\mathbf{k}} = \sum_{d} \frac{4}{h^2}\sin^2\!\left(\frac{\pi k_d}{2 N_d}\right)$（$k_d = 0, \dots, N_d - 1$）；
   - 零频模态 $\mathbf{k} = \mathbf{0}$ 处 $\lambda_{\mathbf{0}} = 0$，施加零均值规范 $\hat{\phi}_{\mathbf{0}} = 0$，其余模态 $\hat{\phi}_{\mathbf{k}} = \hat{f}_{\mathbf{k}} / \lambda_{\mathbf{k}}$；
   - 各轴施加正交 **IDCT-II（DCT-III）** 还原 $\phi = \mathcal{C}_2^{-1}(\hat{\phi})$。

2. **齐次 Dirichlet 边界**（`bc_type = "dirichlet"`，边界值 $\phi_{-1}=\phi_{N}=0$）：
   - 各轴施加正交自逆 **DST-I** 变换得到 $\hat{f} = \mathcal{S}_1(f)$；
   - 特征值为 $\lambda_{\mathbf{k}} = \sum_{d} \frac{4}{h^2}\sin^2\!\left(\frac{\pi (k_d + 1)}{2 (N_d + 1)}\right) > 0$（所有模态严格正定）；
   - 频域相除 $\hat{\phi}_{\mathbf{k}} = \hat{f}_{\mathbf{k}} / \lambda_{\mathbf{k}}$，再施加正交 **DST-I** 还原 $\phi = \mathcal{S}_1(\hat{\phi})$。

## 契约与优化提示
- 支持 2D `[B, H, W]` 与 3D `[B, D, H, W]` 实数输入，自动按张量维度区分 2D / 3D。
- **性能与内存优势**：实数 DCT/DST 仅需一半有效显存且无复数通道开销；将末轴变换、特征值缩放与逆变换在片上融合可减少 2D/3D 全局访存次数。
- 需支持对 `rhs` 的反向传播梯度（解算算子自伴对称）。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M1-L3-03` · `dct_dst_fast_poisson_solver`（CANN 原型名：`DctDstFastPoissonSolver`） |
| **主线归属（Track / 范式 / 级别）** | **`Flagship_FFT`** · `M1_Spectral_FFT` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Hybrid_Cube_Vector` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Fluid;Electromagnetics;GeneralPDE` · 潜在服务套件：`MindFlow;MindElec` |
| **从哪来（代表论文 / 项目）** | 不可压缩 Navier-Stokes 投影法求解器 / MindFlow — 在 Neumann/Dirichlet 壁面边界下 O(N log N) 解泊松方程 |
| **源模型与关联库 / Issues** | 源模型：`Incompressible CFD Pressure Projection, Electrostatics` · 关联库/Issue：`Fast Poisson Solvers, MindFlow` |
| **遴选理由** | 非周期物理边界泊松方程O(N log N)核心求解核, 比通用FFT省一半显存与算力, 极适配Cube/Vector |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `Fast Poisson Solvers, MindFlow`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`rhs` (['float32'], shape: `[B, H, W] or [B, D, H, W]`)
  * **输出（Outputs）**：`phi` (['float32'], shape: `[B, H, W] or [B, D, H, W]`)
  * **属性（Attrs）**：`bc_type` (default=`neumann`); `dx` (default=`1.0`)
* **防作弊红线**：底层谱变换/FFT 类算子严禁在候选实现中直接透传调用 `torch.fft.*` 或 `aclnnFft`（仅作性能基线参照），必须实现真实蝶形/矩阵化/融合谱算子核；禁止硬编码 case shape 或读取 `golden.py`。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

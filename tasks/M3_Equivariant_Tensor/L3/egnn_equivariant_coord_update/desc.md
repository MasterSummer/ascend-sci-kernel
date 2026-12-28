# `M3-L3-04`: `egnn_equivariant_coord_update`

- **主分类 / 级别**：`M3_Equivariant_Tensor` / `L3`（v1.1 源码落地）
- **来源模型与代表工作**：`vgsatorras/egnn` (`E_GCL.forward`, *Satorras, Hoogeboom & Welling, ICML 2021 — E(n) Equivariant Graph Neural Networks*)、EDM 3D 分子扩散模型、蛋白质结构图网络

## 数学定义

严格遵循 **`vgsatorras/egnn`** (`models/egnn_clean/egnn_clean.py`: `E_GCL.forward`) 实现单层 **$E(n)$ 等变图卷积层（Equivariant Graph Convolutional Layer）**。给定节点标量特征 $h \in \mathbb{R}^{N \times H_{\text{in}}}$、$n$ 维节点坐标 $x \in \mathbb{R}^{N \times D_x}$、有向边索引 $(i, j) \in \text{edge\_index} \in \mathbb{Z}^{2 \times E}$ 与边属性 $a_{ij} \in \mathbb{R}^{E \times D_e}$：

1. **相对位移与欧氏平方距离（`coord2radial`）**：
   $$
   \Delta x_{ij} = x_i - x_j, \qquad r_{ij}^2 = \|\Delta x_{ij}\|_2^2
   $$
   若 `normalize=True`，则对方向向量归一化（与原版保持 `detach()` 数值约定）：$\Delta \tilde{x}_{ij} = \Delta x_{ij} / (\sqrt{r_{ij}^2} + \epsilon)$。
2. **边消息网络（`edge_model`）**：
   $$
   m_{ij} = \phi_e\!\left([h_i \,\|\, h_j \,\|\, r_{ij}^2 \,\|\, a_{ij}]\right) \in \mathbb{R}^{H_{\text{hid}}}
   $$
   其中 $\phi_e$ 为两层 `Linear -> SiLU -> Linear -> SiLU`；若 `use_attention=True`，则乘以标量门控 $\sigma(W_{\text{att}} m_{ij} + b_{\text{att}})$。
3. **等变坐标更新（`coord_model`）**：
   $$
   w_{ij} = \phi_x(m_{ij}) \in \mathbb{R}^1, \qquad
   x_i' = x_i + \operatorname{Agg}_{j \in \mathcal{N}(i)}\!\left(\Delta \tilde{x}_{ij} \cdot w_{ij}\right)
   $$
   其中 $\phi_x$ 为 `Linear -> SiLU -> Linear(bias=False) -> [Tanh]`，聚合 $\operatorname{Agg}$ 支持 `unsorted_segment_mean`（`coords_agg="mean"`，空邻域分母钳位为 1）或 `unsorted_segment_sum`（`coords_agg="sum"`）。
4. **节点特征更新（`node_model`）**：
   $$
   m_i = \sum_{j \in \mathcal{N}(i)} m_{ij}, \qquad
   h_i' = \phi_h\!\left([h_i \,\|\, m_i]\right) + \mathbb{I}[\text{residual}]\, h_i
   $$
   其中 $\phi_h$ 为 `Linear -> SiLU -> Linear`。

## 契约与优化提示
- 严格满足 $E(n)$ 等变性：对任意正交变换 $Q \in O(D_x)$（含反射 $\det Q = -1$）与平移 $t \in \mathbb{R}^{D_x}$，输入 $x \mapsto x Q^\top + t$ 时，$h_{\text{out}}$ 严格不变且 $x_{\text{out}} \mapsto x_{\text{out}} Q^\top + t$。
- 融合实现可将 `coord2radial`、边 MLP、`coord_mlp` 与稀疏分段聚合（`scatter_add`）流水化，显著降低 $O(E \cdot H_{\text{hid}})$ 边级中间特征的 HBM 读写带宽。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M3-L3-04` · `egnn_equivariant_coord_update`（CANN 原型名：`EgnnEquivariantCoordUpdate`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M3_Equivariant_Tensor` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch1_NPU_Friendly` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Chemistry;StructuralBio;Physics` · 潜在服务套件：`MindChemistry;General_AI4Sci` |
| **从哪来（代表论文 / 项目）** | E(n) Equivariant Graph Neural Networks (Satorras et al., ICML 2021, 1,885 cites) |
| **源模型与关联库 / Issues** | 源模型：`EGNN, EDM (Equivariant Diffusion), GeoLDM` · 关联库/Issue：`vgsatorras/egnn` |
| **遴选理由** | 不依赖球谐/CG 的最经典轻量等变基线，边距离-MLP-坐标加权聚合极易融合消除 HBM 往返 |
| **上游源码血统（Pinned SHA）** | 仓库：`vgsatorras/egnn` · Commit：`e9ca6c0c3e`（完整 SHA `e9ca6c0c3e1d30a7598efbd66034121b4af8dccc`） · 源文件：`models/egnn_clean/egnn_clean.py` · 符号：`E_GCL.forward / coord2radial / edge_model / coord_model / node_model / unsorted_segment_sum / unsorted_segment_mean` · 协议：`MIT` |
| **上游 1:1 对齐状态** | **已通过 1:1 上游源码 FP64 对拍**（`max_abs_err = 0.000e+00`） |
| 开源仓库与活跃度 | `vgsatorras/egnn` · Stars: **552★** · 累计 Issue/PR: **15** · 最近提交: `2022-02-23` |
| 真实装机与学术引用 | PyPI 近 30 天下载: **—** · OpenAlex 实测引用: **1,885**（年均 377/年）· 验活分级: **`T2_Active`** |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`h` (['float32', 'bfloat16', 'float16'], shape: `[N, H_in]`); `coord` (['float32', 'bfloat16', 'float16'], shape: `[N, D_x]`); `edge_index` (['int64'], shape: `[2, E]`); `edge_attr` (['float32', 'bfloat16', 'float16'], shape: `[E, D_e]`); `w_edge1` (['float32', 'bfloat16', 'float16'], shape: `[H_hid, 2*H_in + 1 + D_e]`); `b_edge1` (['float32', 'bfloat16', 'float16'], shape: `[H_hid]`); `w_edge2` (['float32', 'bfloat16', 'float16'], shape: `[H_hid, H_hid]`); `b_edge2` (['float32', 'bfloat16', 'float16'], shape: `[H_hid]`); `w_coord1` (['float32', 'bfloat16', 'float16'], shape: `[H_hid, H_hid]`); `b_coord1` (['float32', 'bfloat16', 'float16'], shape: `[H_hid]`); `w_coord2` (['float32', 'bfloat16', 'float16'], shape: `[1, H_hid]`); `w_node1` (['float32', 'bfloat16', 'float16'], shape: `[H_hid, H_in + H_hid]`); `b_node1` (['float32', 'bfloat16', 'float16'], shape: `[H_hid]`); `w_node2` (['float32', 'bfloat16', 'float16'], shape: `[H_out, H_hid]`); `b_node2` (['float32', 'bfloat16', 'float16'], shape: `[H_out]`); `w_att` (['float32', 'bfloat16', 'float16'], shape: `[1, H_hid]`); `b_att` (['float32', 'bfloat16', 'float16'], shape: `[1]`)
  * **输出（Outputs）**：`h_out` (['float32', 'bfloat16', 'float16'], shape: `[N, H_out]`); `coord_out` (['float32', 'bfloat16', 'float16'], shape: `[N, D_x]`)
  * **属性（Attrs）**：`coords_agg` (default=`mean`); `normalize` (default=`False`); `use_tanh` (default=`False`); `residual` (default=`True`); `use_attention` (default=`False`); `epsilon` (default=`1e-08`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625`, `float16: 0.00390625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

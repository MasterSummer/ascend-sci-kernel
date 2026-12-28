# `M5-L3-02`: `fused_edge_graph_attention_sddmm_spmm`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P0，昇腾挑战型 Batch2）
- **来源模型与代表工作**：GraphCast (*Lam et al., Science 2023*)、MeshGraphNets (*Pfaff et al., ICLR 2021*)、AIFS、FusedGAT / DeepKernelBench

## 数学定义

在非结构化物理网格或二十面体气象网格的 CSR 邻接表示上，将 **SDDMM（边注意力打分）+ 分段边 Softmax + SpMM（加权消息聚合）** 融合为单算子，避免将巨型边特征张量 $[E, H, D]$ 物化到 HBM。

给定目标节点查询 $Q \in \mathbb{R}^{V \times H \times D}$、源节点键 $K \in \mathbb{R}^{V \times H \times D}$、源节点值 $V_{\text{feat}} \in \mathbb{R}^{V \times H \times D}$、边几何偏置 $B_{\text{edge}} \in \mathbb{R}^{E \times H}$，以及按目标节点分组的 CSR 图拓扑 `row_ptr` $\in \mathbb{Z}^{V+1}$ 与源节点索引 `col_idx` $\in \mathbb{Z}^{E}$：

对每个目标节点 $i \in \{0, \dots, V-1\}$ 的入边集合 $\mathcal{N}_{\text{in}}(i) = [\text{row\_ptr}[i],\, \text{row\_ptr}[i+1])$ 及注意力头 $h \in \{0, \dots, H-1\}$：

1. **SDDMM 边注意力打分**（缩放系数 $s = \text{scale}$，当 `scale <= 0` 时默认 $s = 1/\sqrt{D}$）：
   $$z_{e, h} = s \cdot \langle Q_{i, h},\, K_{\text{col\_idx}[e], h} \rangle + B_{\text{edge}}[e, h], \qquad e \in \mathcal{N}_{\text{in}}(i)$$
2. **分段数值稳定 Edge Softmax**：
   $$m_{i, h} = \max_{e \in \mathcal{N}_{\text{in}}(i)} z_{e, h}, \qquad \alpha_{e, h} = \frac{\exp(z_{e, h} - m_{i, h})}{\sum_{e' \in \mathcal{N}_{\text{in}}(i)} \exp(z_{e', h} - m_{i, h})}$$
3. **SpMM 加权消息聚合**：
   $$\text{out}_{i, h} = \begin{cases} \sum_{e \in \mathcal{N}_{\text{in}}(i)} \alpha_{e, h}\, V_{\text{feat}}[\text{col\_idx}[e], h], & |\mathcal{N}_{\text{in}}(i)| > 0 \\ \mathbf{0}, & |\mathcal{N}_{\text{in}}(i)| = 0 \end{cases}$$

## 契约与物理/数值性质
- **注意力归一化**：对任意非空目标节点 $i$ 与头 $h$，边权重严格满足 $\alpha_{e, h} > 0$ 且 $\sum_{e \in \mathcal{N}_{\text{in}}(i)} \alpha_{e, h} = 1$（当 $V_{\text{feat}} \equiv \mathbf{1}$ 时，非空节点输出严格全 $1$，孤立节点输出全 $0$）。
- **混合精度数值安全**：`bfloat16` 输入下 Softmax 与累加在 FP32 精度内完成，防止长邻域下指数溢出或累加舍入漂移。
- **优化提示**：重点考察类似 FlashAttention 的在线分段 Softmax（Online Softmax）与 SDDMM/SpMM 片上融合，彻底消除边注意力矩阵的全局显存读写。

<!-- ASK_STANDARD_SPEC_START -->

---

## ASK 统一算子规范、纯 PyTorch 契约、三分区精度与权威背景档案

### 1. 算子背景与权威来源（Track / 论文 / 开源库 / 量化验活）

| 维度 | 详细信息 |
| :--- | :--- |
| **算子编号 / 名称** | `M5-L3-02` · `fused_edge_graph_attention_sddmm_spmm`（CANN 原型名：`FusedEdgeGraphAttentionSddmmSpmm`） |
| **主线归属（Track / 范式 / 级别）** | **`Ecosystem_Core`** · `M5_Mesh_Particle_Sparse` · **`L3`** · 优先级 `P0` · 昇腾分批 `Batch2_NPU_Challenge` |
| **计算特征与求导需求** | 瓶颈模式：`Irregular_Sparse` · 求导要求：`Fwd_Bwd` · 主测精度：`BF16/FP32` |
| **适用科学域 & 业务需求映射** | 科学域：`Weather;Fluid;Materials` · 潜在服务套件：`MindEarth;MindFlow` |
| **从哪来（代表论文 / 项目）** | GraphCast (Lam et al., Science 2023) & MeshGraphNets (Pfaff et al., ICLR 2021) — 二十面体/非结构化网格边注意力消息传递 |
| **源模型与关联库 / Issues** | 源模型：`GraphCast, AIFS, MeshGraphNets` · 关联库/Issue：`FusedGAT, torch-sparse, PyG, DeepKernelBench` |
| **遴选理由** | GraphCast二十面体网格与MeshGraphNets消息传递主力, 经典GNN融合战例 |
| **上游源码血统（Pinned SHA）** | 仓库：`—` · Commit：— · 源文件：— · 符号：— · 协议：`—` |
| **上游 1:1 对齐状态** | 未单独登记 `provenance.yaml`（标准数值/物理原语，通过内置 `self_test()` 解析解/守恒律/gradcheck 验证） |
| 上游库与生态引用 | `FusedGAT, torch-sparse, PyG, DeepKernelBench`（经典数值/科学计算标准原语，详见 `docs/authority_quant_summary.md`） |

### 2. 纯 PyTorch 契约与昇腾 NPU 硬件约束

* **零第三方依赖红线**：`golden.py` 仅允许 `import torch`（含 `torch.nn.functional`）与 Python 标准库，严禁依赖 `numpy` / `scipy` / `torch_npu` / `triton` / `e3nn` 或离线 `.pt` 文件，确保 100% 兼容华为 `CANN Bench` 在线 `fp64_cpu` 评测机制。
* **双接口契约**：
  * **华为 `CANN Bench` / SEAM 接口**：`<op_name>(*inputs, **attrs)`（候选/原精度参考入口）与 `<op_name>_oracle(*inputs, **attrs)`（CPU IEEE-754 FP64 真值入口）；
  * **ASK 扩展接口**：`get_inputs(case_cfg, device, dtype)`、`golden_forward(inputs, compute_dtype)` 与内置自检 `self_test()`。
* **昇腾 910B3 适配约束**：全链路中间张量秩严格 **<= 8D**（避免触碰 CANN 8D 上限）；规避 `DT_COMPLEX64` `aclnnBatchMatMul`（复数矩阵乘拆分为实数 GEMM）；使用 `scripts/eval_candidate.py` 在 910B3 评测时默认关闭 HF32（`torch.npu.matmul.allow_hf32 = False` 与 `torch.npu.conv.allow_hf32 = False`）。
* **测例规模**：当前共 **50 条测例**（**20 Public** 正交压力矩阵同步于 `cases.csv` + **30 Hidden** 宽谱泛化测例含全局唯一 `uuid`）。

### 3. 候选算子功能要求与 `CANN Bench` §4.4 三分区精度口径

* **候选算子接口清单（自动同步自 `proto.yaml`）**：
  * **输入（Inputs）**：`q` (['float32', 'bfloat16'], shape: `[V, H, D]`); `k` (['float32', 'bfloat16'], shape: `[V, H, D]`); `v` (['float32', 'bfloat16'], shape: `[V, H, D]`); `edge_bias` (['float32', 'bfloat16'], shape: `[E, H]`); `row_ptr` (['int32'], shape: `[V + 1]`); `col_idx` (['int32'], shape: `[E]`)
  * **输出（Outputs）**：`out` (['float32', 'bfloat16'], shape: `[V, H, D]`)
  * **属性（Attrs）**：`scale` (default=`0.0`)
* **防作弊红线**：候选实现必须实现真实的自定义底层算子计算路径，严禁直接调用/透传 `golden.py` 或按测例形状查表硬编码输出。
* **三分区精度判定标准（`scripts/cann_precision.py` 完整对齐华为 `CANN Bench` §4.4）**：
  1. **真值与参照**：宿主机 CPU 上以 **FP64** 现场计算 `golden_fp64`，同精度下计算 `cpu_native` 参照；
  2. **Screen 1（快速通道）**：若全张量平均相对误差 `MERE < tau` 且最大相对误差 `MARE < 10 * tau`，直接判定 `PASS`；
  3. **Screen 2（三分区 + 三方比值判定）**：将有效元素按幅值划分为**正常区**、**小值区**（`|g| < tau_sv`）与**相消区**（`|g| < tau_cb` 且 `|a| < tau_cz`）——正常区若超直接阈值，启动官方三方比值检验（`MERE_NPU / max(MERE_CPU, eps) <= 1.5` 且 `MARE_NPU / max(MARE_CPU, eps) <= 5.0`）；小值区与相消区要求异常点数比值 `Err_NPU / max(Err_CPU, 1) <= 2`；
  4. **本算子精度配置**：本算子在 `proto.yaml` 中声明了专用 `precision_thresholds`：`float32: 0.001`, `bfloat16: 0.015625` 全部输出张量均参与严格数值/整数精度判定，且要求输出张量内存连续（`is_contiguous() == True`）。

<!-- ASK_STANDARD_SPEC_END -->

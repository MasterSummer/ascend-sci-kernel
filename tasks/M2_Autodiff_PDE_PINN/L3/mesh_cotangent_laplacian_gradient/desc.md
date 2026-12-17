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

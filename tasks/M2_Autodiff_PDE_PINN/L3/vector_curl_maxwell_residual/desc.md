# `M2-L3-05`: `vector_curl_maxwell_residual`

- **主分类 / 级别**：`M2_Autodiff_PDE_PINN` / `L3`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：华为 `MindElec`（昇思电磁仿真套件）、MaxwellNet、PhysicsNeMo

## 数学定义

三维时谐麦克斯韦方程（Time-Harmonic Curl-Curl Maxwell Equation）的 PINN 物理残差算子。给定三维电场网络 $E_\theta: \mathbb{R}^3 \to \mathbb{R}^3$ 与批量三维空间坐标 $X = (x, y, z) \in \mathbb{R}^{N \times 3}$，以及角频率 $\omega$、磁导率 $\mu$ 与介电常数 $\varepsilon$，同步计算电场 $E_\theta(X)$、一阶旋度 $\nabla \times E$ 与二阶双旋度麦克斯韦残差：

$$
\nabla \times E = \begin{pmatrix}
\partial_y E_z - \partial_z E_y \\
\partial_z E_x - \partial_x E_z \\
\partial_x E_y - \partial_y E_x
\end{pmatrix} \in \mathbb{R}^{N \times 3}
$$

$$
r_{\text{Maxwell}}(x) = \nabla \times (\nabla \times E) - \omega^2 \mu \varepsilon\, E \in \mathbb{R}^{N \times 3}
$$

## 契约与优化提示
- 结合了一阶 3D 矢量旋度与二阶双旋度算子 $\nabla \times (\nabla \times E) = \nabla(\nabla \cdot E) - \Delta E$，直接服务于 5G/6G 天线辐射、芯片封装 EMC 与光子谐振腔电磁场 PINN 求解。
- 推荐以 SIREN (`sin`) 作为高频电磁波场激活函数，并支持对网络权重 `(w_in, b_in, w_hid, b_hid, w_out, b_out)` 的反向梯度传播。

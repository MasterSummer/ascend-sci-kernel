# 旗舰主线 2：`M2_Autodiff_PDE_PINN`（PINN / ODE / PDE 高阶微分全阶梯设计）

> **主线定位**：直击 PyTorch 编译器核心盲区（`pytorch#91469` `torch.compile` 不支持 double backward、`#176077` `vmap+jvp` 编译断层），系统性覆盖 **ODE + 强形式 PDE + 变分/接触/反问题 + 现代 PINN 架构 + 高维 Forward Laplacian**，在深度与工程完整度上全面超越 `SciKernelBench`（ICML 2026 Workshop）。  
> **生态价值**：直接对接华为 `MindFlow`（流体仿真）与 `MindElec`（电磁仿真），填补 `CANN Bench` 在高阶自动微分与物理残差融合上的空白。

---

## 1. L1 $\rightarrow$ L5 进阶脉络（共 19 题，7 个 P0 + 10 个 P1 + 2 个 P2；按 `CANN Bench` 硬件口径：纯 Vector 激活导数归 L1，凡内嵌 MLP/投影矩阵乘 Cube 的算子统一归 L3–L5）

| 级别 | `op_id` | 算子名 | 细分族 | 优先级 | 硬件优化核心考察点 |
| :-: | :--- | :--- | :--- | :-: | :--- |
| **L1** | `M2-L1-01` | `pinn_activation_deriv_fused` | PINN_Primitive | **P0** | 纯 Vector 单次访存在寄存器同步算出光滑激活（`tanh`/`sin`/`SiLU`）的 $(y, y', y'')$ |
| **L3** | `M2-L3-01` | `batched_laplacian_autodiff` | 2nd_Order_Deriv | **P0** | 标量场二阶拉普拉斯 $\nabla^2 u$ 融合核（支持 MLP / SIREN），直击 `pytorch#91469` |
| **L3** | `M2-L3-02` | `batched_jacobian_autodiff` | 1st_Order_Deriv | P1 | 矢量场完整 Jacobian $\mathbf{J}_{ij}=\partial u_i/\partial x_j$ 单 Pass 融合，直击 `pytorch#176077` |
| **L3** | `M2-L3-03` | `vector_convection_divergence` | 1st_Order_Deriv | P1 | 流体散度 $\nabla\cdot\mathbf{u}$ + 非线性对流项 $(\mathbf{u}\cdot\nabla)\mathbf{u}$ 共享导数融合 |
| **L3** | `M2-L3-04` | `symmetric_gradient_matrix_divergence` | 2nd_Order_Deriv | P1 | 固体力学应变张量 $\boldsymbol{\varepsilon}$ 与应力散度 $\nabla\cdot\boldsymbol{\sigma}$ 耦合微分融合 |
| **L3** | `M2-L3-05` | `vector_curl_maxwell_residual` | PDE_Residual_Strong | **P0** | 3D 电磁旋度 $\nabla\times\mathbf{E}$ 与 Maxwell 方程残差融合（**直连华为 `MindElec`**） |
| **L3** | `M2-L3-06` | `mesh_cotangent_laplacian_gradient` | 2nd_Order_Deriv | P2 | 非结构化三角/四面体网格离散余切拉普拉斯与梯度（`PhysicsNeMo-Mesh`） |
| **L3** | `M2-L3-07` | `time_dependent_burgers_heat_residual` | PDE_Residual_Strong | **P0** | 时变 Burgers/热传导轻量时空混合残差（$\partial_t u + u\partial_x u - \nu\partial_{xx}u$），衔接原语与 NS |
| **L3** | `M2-L3-08` | `fourier_feature_encoding_deriv` | PINN_Primitive | P1 | 随机傅里叶特征投影 $Bx$（Cube）+ $[\cos(Bx),\sin(Bx)]$ 解析一/二阶导融合（Vector） |
| **L3** | `M2-L3-09` | `batched_spatial_gradient_jvp` | 1st_Order_Deriv | **P0** | MLP 前向（Cube）+ 一阶空间梯度 $\nabla_x u$ 解析/前向融合（Vector），消除 Autograd 建图 |
| **L3** | `M2-L3-10` | `normal_derivative_boundary` | 1st_Order_Deriv | P1 | MLP 前向（Cube）+ Neumann/Robin 物理边界法向导数 $\nabla u\cdot\mathbf{n}(x)$ 单次前向 JVP 融合 |
| **L3** | `M2-L3-11` | `stiff_ode_chemical_kinetics_residual` | Variational_Inverse_ODE | P1 | 刚性多组分化学/生物 ODE 残差 $\frac{d\mathbf{y}}{dt}-f(\mathbf{y},t)$ + 质量守恒（FP64 拓展，暂不做） |
| **L4** | `M2-L4-01` | `pinn_navier_stokes_residual` | PDE_Residual_Strong | **P0** | 端到端 2D/3D Navier-Stokes PINN 残差（MLP/SIREN + 1/2 阶导 + 动量/连续性方程 + 参数反向梯度，**直连 `MindFlow`**） |
| **L4** | `M2-L4-02` | `deep_ritz_contact_interface_residual` | Variational_Inverse_ODE | P1 | Deep Ritz 变分能量泛函、接触力学不等式与不连续界面跳跃残差 |
| **L4** | `M2-L4-03` | `inverse_pinn_param_identification_step` | Variational_Inverse_ODE | P1 | 反问题 PINN：同步计算 PDE 残差 + 稀疏观测损失对网络权重和未知物理参数（$\nu, c(x)$）的耦合梯度 |
| **L4** | `M2-L4-04` | `helmholtz_wave_pinn_residual` | PDE_Residual_Strong | P1 | 高波数 Helmholtz 波动方程（$\Delta u + k^2 u = f$），强耦合 SIREN/复数波场，直连 `MindElec` |
| **L4** | `M2-L4-05` | `multi_subdomain_xpinn_interface_residual` | Variational_Inverse_ODE | P1 | 多子域 XPINN 与参数化 PDE：多组变长点集（内部+交界面跳跃+边界）拼接融合调度 |
| **L5** | `M2-L5-01` | `forward_mode_laplacian_propagation` | 2nd_Order_Deriv | **P0** | **高维 Forward Laplacian**（$D=16\sim 128$）：单次前向推进 $(f,\nabla f,\nabla^2 f)$ 三元组，破除 $O(D)$ 反向循环灾难 |
| **L5** | `M2-L5-02` | `neural_ode_adjoint_rk4_step` | Variational_Inverse_ODE | P2 | 可微 Neural ODE 融合 RK4 步 + $O(1)$ 显存连续伴随敏感度反向 |

---

## 2. PINN 主线评测参考建议（非强制，预留对接华为 `CANN Bench`）

> 以下条目仅作为面向 PINN 场景的建议性补充（详见 [`evaluation_guidelines.md`](./evaluation_guidelines.md)），不绑定底层评测框架，未来接入华为 `CANN Bench` 时可按需选配：

1. **建议参考 `SciKernelBench` 的 `Raw-Solved` vs `Honest-Solved` 双轨审计**：
   * 静态/运行时可选排查 5 类常见捷径：① 回退调用 `torch.autograd.grad` / `torch.func`；② 转发参考路径；③ 省略高阶导数项；④ 编写不被执行的装饰性底层代码（Decorative Kernel）；⑤ 硬编码测试输入或常量。
2. **建议对 L3–L5 可选开启“参数反向梯度（Param Backward）”校验**：
   * 除验证前向 PDE 残差外，建议核验对网络权重 $\theta$（及反问题物理参数）的反向梯度正确性，防范类似 `pytorch#204825` 的静默丢项问题。
3. **建议保持纯 PyTorch Golden（去 `torchphysics` 重依赖）**：
   * 仅吸收 `TorchPhysics` / `SciKernelBench` 的方程与微分数学定义，参考实现用零外部依赖的纯 PyTorch 编写，便于平滑对接华为 `torch_npu` 与 `CANN Bench`。

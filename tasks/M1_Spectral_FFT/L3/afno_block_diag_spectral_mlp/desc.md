# `M1-L3-06`: `afno_block_diag_spectral_mlp`

- **主分类 / 级别**：`M1_Spectral_FFT` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：`NVlabs/FourCastNet` (`networks/afnonet.py`, class `AFNO2D`)、`AFNO` (*Guibas et al., ICLR 2022*)、`FourCastNet` (*Pathak et al., 2022*)、华为 `MindEarth`

## 数学定义

与上游 `NVlabs/FourCastNet`（`networks/afnonet.py` 中 `AFNO2D.forward`）逐行对齐的自适应傅里叶神经算子核心频域 Token 混合层。输入特征场 $x \in \mathbb{R}^{B \times H \times W \times C}$（$C = K \cdot D_b$ 划分为 $K$ 个对角块，每块通道数 $D_b$），经 2D 正交实数 FFT 后，在 FourCastNet 双轴模式窗口内执行共享权重的块对角双层复数 MLP 与软阈值收缩，最后逆 FFT 返回物理空间并叠加残差：

1. **2D 正交实数 FFT 与块重排**：
   $$
   \hat{x} = \operatorname{reshape}\!\bigl(\operatorname{RFFT2}_{\text{ortho}}(x, \text{dim}=(1, 2)),\; [B, H, \lfloor W/2 \rfloor + 1, K, D_b]\bigr)
   $$
   按 `AFNO2D` 原始切片规则计算 `total_modes = H // 2 + 1`、`kept_modes = int(total_modes * hard_thresholding_fraction)`，仅对双轴切片 $S = (:, [\text{total\_modes} - \text{kept\_modes} : \text{total\_modes} + \text{kept\_modes}],\; [:\text{kept\_modes}])$ 执行频域 MLP，其余频点置零。
2. **块对角复数双层 MLP**（权重/偏置前导维 `2` 存实部 `[0]` 与虚部 `[1]`，与 `AFNO2D.w1/b1/w2/b2` 布局一致）：
   $$
   \begin{aligned}
   o_{1,\text{re}}[S] &= \operatorname{ReLU}(\hat{x}_{\text{re}}[S] W_{1,\text{re}} - \hat{x}_{\text{im}}[S] W_{1,\text{im}} + b_{1,\text{re}}) \\
   o_{1,\text{im}}[S] &= \operatorname{ReLU}(\hat{x}_{\text{im}}[S] W_{1,\text{re}} + \hat{x}_{\text{re}}[S] W_{1,\text{im}} + b_{1,\text{im}}) \\
   o_{2,\text{re}}[S] &= o_{1,\text{re}}[S] W_{2,\text{re}} - o_{1,\text{im}}[S] W_{2,\text{im}} + b_{2,\text{re}} \\
   o_{2,\text{im}}[S] &= o_{1,\text{im}}[S] W_{2,\text{re}} + o_{1,\text{re}}[S] W_{2,\text{im}} + b_{2,\text{im}}
   \end{aligned}
   $$
3. **软阈值稀疏收缩（Soft-Thresholding Shrinkage）**：
   $$
   \tilde{y} = \operatorname{view\_as\_complex}\!\bigl(\operatorname{softshrink}(\operatorname{stack}([o_{2,\text{re}}, o_{2,\text{im}}], -1),\; \lambda = \text{sparsity\_threshold})\bigr)
   $$
4. **2D 正交逆实数 FFT 与残差连接**：
   $$
   \text{out} = \operatorname{cast}_{\text{dtype}}\!\bigl(\operatorname{IRFFT2}_{\text{ortho}}(\tilde{y}, s=(H, W), \text{dim}=(1, 2))\bigr) + \mathbb{I}[\text{residual}] \cdot x
   $$

## 契约与优化提示
- 输入采用 FourCastNet 标准 channel-last `[B, H, W, C]`，权重采用前导实虚轴 `[2, K, D_b, D_h]`，每个实/虚块内存完全连续，便于直接映射至昇腾 Cube 单元。
- 复数线性层全部拆分为 4 次实数 `torch.einsum`（零 `DT_COMPLEX64` BatchMatMul），100% 兼容昇腾 CANN 8.3。
- 支持 `float32` / `bfloat16` / `float16`（低精度输入时 FFT 与复数 MLP 在 FP32 累加后转回输入精度再加残差）。

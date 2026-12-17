# `M4-L3-04`: `fape_rigid_frame_loss`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L3`（P1，昇腾高适配 Batch1）
- **来源模型与代表工作**：AlphaFold 2 (*Jumper et al., Nature 2021*, Algorithm 28 `computeFAPE`)、OpenFold、华为 MindSPONGE

## 数学定义

蛋白质 3D 折叠监督训练核心损失 **Frame Aligned Point Error (FAPE)**：将每个预测/真实原子坐标逆变换到所有局部刚体坐标系（Rigid Frame）下计算截断 $L_2$ 距离并按有效掩码求均值，严格满足 **$\mathrm{SE}(3)$ 刚体不变性**（且对镜像反射敏感，保留手性）。

给定输入：
- 预测与真实刚体旋转矩阵 $R^{\text{pred}}, R^{\text{true}} \in \mathrm{SO}(3)^{B \times N_f \times 3 \times 3}$；
- 预测与真实刚体平移向量 $t^{\text{pred}}, t^{\text{true}} \in \mathbb{R}^{B \times N_f \times 3}$；
- 预测与真实 3D 点坐标 $x^{\text{pred}}, x^{\text{true}} \in \mathbb{R}^{B \times N_p \times 3}$；
- 有效刚体帧掩码 $m^f \in \{0, 1\}^{B \times N_f}$ 与有效点掩码 $m^p \in \{0, 1\}^{B \times N_p}$；
- 属性：截断距离 $d_{\text{clamp}} > 0$（默认 `10.0` Å）、归一化尺度 $Z > 0$（默认 `10.0` Å）、平滑项 $\epsilon > 0$（默认 `1e-4`）。

计算公式：
1. **刚体局部坐标逆变换**：
   $$x^{\text{pred}}_{b,i,j} = (R^{\text{pred}}_{b,i})^T \bigl(x^{\text{pred}}_{b,j} - t^{\text{pred}}_{b,i}\bigr), \quad x^{\text{true}}_{b,i,j} = (R^{\text{true}}_{b,i})^T \bigl(x^{\text{true}}_{b,j} - t^{\text{true}}_{b,i}\bigr)$$
2. **截断 $L_2$ 距离与缩放**：
   $$d_{b,i,j} = \sqrt{\bigl\|x^{\text{pred}}_{b,i,j} - x^{\text{true}}_{b,i,j}\bigr\|_2^2 + \epsilon}, \quad e_{b,i,j} = \frac{\min(d_{b,i,j},\, d_{\text{clamp}})}{Z}$$
3. **按样本加权平均损失**：
   $$\mathcal{L}_b = \frac{\sum_{i=0}^{N_f-1}\sum_{j=0}^{N_p-1} m^f_{b,i}\, m^p_{b,j}\, e_{b,i,j}}{\sum_{i=0}^{N_f-1}\sum_{j=0}^{N_p-1} m^f_{b,i}\, m^p_{b,j} + 10^{-8}}$$

## 契约与优化提示
- 对预测结构施加任意全局刚体变换 $(R_g, t_g) \in \mathrm{SE}(3)$，同时对真实结构施加独立刚体变换 $(R_h, t_h) \in \mathrm{SE}(3)$，输出 $\mathcal{L}$ 保持严格不变。
- 朴素反向会物化 $[B, N_f, N_p, 3]$ 全部帧-点局部差向量，融合分块归约可将该中间显存降至 $O(B \cdot (N_f + N_p))$。

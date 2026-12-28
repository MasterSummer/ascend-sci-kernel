# `M4-L4-05`: `earth_3d_shifted_window_attention`

- **主分类 / 级别**：`M4_HighDim_SciAttention` / `L4`（P0，昇腾高适配 Batch1）
- **来源模型与代表工作**：Microsoft Aurora (`microsoft/aurora`, `aurora/model/swin3d.py` :: `WindowAttention` / `Swin3DTransformerBlock`, *Bodnar et al., Nature 2025*)、Pangu-Weather、MindEarth

## 数学定义

全球三维大气（气压层 $P \times$ 纬度 $H \times$ 经度 $W$）**3D 移位窗口多头自注意力（3D Shifted-Window Attention）**，严格对齐 `microsoft/aurora` `aurora/model/swin3d.py`（`roll` → `pad_3d` → `window_partition_3d` → `WindowAttention` → `window_reverse_3d` → `crop_3d` → 反向 `roll`），精确刻画地球球面物理拓扑：
1. **经度周期环绕（`warped=True`）**：通过 `get_3d_merge_groups()` 合并经度方向跨界区域编号，沿经度轴 $W$ 移位 `-shift_w` 后跨越 $0^\circ / 360^\circ$ 本初子午线的窗口不施加跨界掩码；
2. **气压层与纬度非周期屏蔽**：高空/地表与南北两极并非周期连通，移位后落入同一窗口但来自相对边界或填充区域的 Token 通过 `-100.0` 加性注意力掩码屏蔽；
3. **双侧对称填充与裁切（`pad_3d` / `crop_3d`）**：先循环移位再对不足窗口整倍数的 $(P, H, W)$ 维做前后/上下/左右双侧对称零填充，并将填充区域分配独立分组号防止真实 Token 注意到填充位置。

给定输入：
- 3D 大气网格查询、键、值 $Q, K, V \in \mathbb{R}^{B \times P \times H \times W \times H_{\text{heads}} \times D}$；
- 属性：窗口尺寸 `(wp, wh, ww)`、移位量 `(shift_p, shift_h, shift_w)`、缩放系数 `scale`（`<= 0` 时自动取 $1/\sqrt{D}$）。

计算流程（全过程合并 $(H_{\text{heads}}, D) \to C_{\text{total}}$，严格保证中间张量秩 $\le 8$ 以适配 Ascend CANN 8.3）：
1. 若存在非零移位，先沿 $(P, H, W)$ 循环移位 `(-shift_p, -shift_h, -shift_w)` 并由 `compute_3d_shifted_window_mask(P, H, W, ws, ss, warped=True)` 生成形状 $[n_W, M, M]$ 的加性掩码（有效同组为 `0.0`，跨组/填充为 `-100.0`）。
2. 对 $(P, H, W)$ 执行 `pad_3d` 双侧对称零填充至窗口整倍数 $(P_{\text{pad}}, H_{\text{pad}}, W_{\text{pad}})$，并通过 8D `window_partition_3d` 切分为 $B \cdot n_W$ 个尺寸为 $M = w_p w_h w_w$ 的 3D 窗口。
3. 在每个窗口内执行多头缩放点积注意力：
   $$P = \mathrm{softmax}\!\bigl(\text{scale} \cdot (Q_w K_w^T) + M_{\text{attn}}\bigr),\qquad O_w = P V_w$$
4. 通过 8D `window_reverse_3d` 反拼装、`crop_3d` 裁回 $(P, H, W)$、反向循环移位 `(+shift_p, +shift_h, +shift_w)`，恢复形状 $[B, P, H, W, H_{\text{heads}}, D]$。

## 契约与优化提示
- 禁止构造 9D 张量（昇腾 CANN 8.3 限制张量最大维度为 8 维）；窗口切分与反拼装阶段必须将 `(NumHeads, D)` 合并为单通道维 `C_total`。
- 沿经度轴平移 $k \cdot w_w$ 时输出严格等变；当 `shift_w > 0` 时东经末列与西经首列存在非零梯度耦合，而北极首行与南极末行被 `-100.0` 掩码隔离。

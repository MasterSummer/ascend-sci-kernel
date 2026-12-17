# `M5-L3-05`: `tridiagonal_batched_thomas_cr_solver`

- **主分类 / 级别**：`M5_Mesh_Particle_Sparse` / `L3`（P2，昇腾挑战型 Batch2）
- **来源模型与代表工作**：Berkeley 13 Dwarfs、cuSPARSE `gtsv`、华为 `MindFlow` / `MindEarth`（隐式 ADI 气象/海洋与紧致有限差分求解器）

## 数学定义

并行求解 $B$ 组相互独立的 $N \times N$ 严格对角占优三对角线性方程组 $A^{(b)} x^{(b)} = d^{(b)}$（$b = 0, \dots, B-1$）：

$$
a_{b, i} x_{b, i-1} + b_{b, i} x_{b, i} + c_{b, i} x_{b, i+1} = d_{b, i}, \qquad i = 0, 1, \dots, N-1
$$

其中边界满足 $a_{b, 0} = 0$、$c_{b, N-1} = 0$（输入 `lower[:, 0]` 与 `upper[:, -1]` 均按零处理），主对角元满足严格对角占优 $|b_{b, i}| > |a_{b, i}| + |c_{b, i}|$，保证无需选主元即唯一可解且数值稳定。

参考实现采用适用于任意正整数维度 $N \ge 1$（含奇数与质数）的**奇偶并行循环规约（Odd-Even Cyclic Reduction, CR）**：
1. **前向规约（$\lceil \log_2 N \rceil$ 层）**：利用奇数行 $x_{2k+1} = (d_{2k+1} - a_{2k+1} x_{2k} - c_{2k+1} x_{2k+2}) / b_{2k+1}$ 消去偶数行中的奇数未知量，得到规模减半（$M_e = \lceil M/2 \rceil$）且保持严格对角占优的新三对角系统；
2. **反向回代（$\lceil \log_2 N \rceil$ 层）**：求得偶数分量 $x_{\text{even}}$ 后，并行回代所有奇数分量 $x_{\text{odd}}$。

## 契约与物理/数值性质
- **残差精度**：FP64 精度下严格满足 $\|A x - \text{rhs}\|_\infty < 10^{-12}$，与稠密求解 `linalg.solve` 及串行 Thomas 追赶法结果一致。
- **任意长度支持**：支持 $N = 1, 2, 3$ 及非 2 幂次/质数长度（如 $63, 97, 127, 255, 513$）。
- **优化提示**：经典串行 Thomas 追赶法在维度 $N$ 上存在强数据依赖；硬件核需结合 Cyclic Reduction（CR）、Parallel Cyclic Reduction（PCR）或 Hybrid CR-Thomas 与跨 Batch 向量化（Vector Lane 映射 Batch 维）以打满计算单元与带宽。

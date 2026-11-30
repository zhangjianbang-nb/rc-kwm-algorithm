# RC-KWM 设计笔记（2026-11-30）

> 2026-11-30 外部评审后，本文的 v1 结论已被 `rc-kwm-design.md` v2 取代；本文保留最初的缺口扫描与 v1 决策记录。

## 前沿缺口（本地 14,374 篇 + arXiv 114 篇定向扫描）
- 标题含 world model 615 篇，但 Koopman 仅 7 篇、renormalization 0 篇；Fisher 4 篇中仅 1 篇用于世界模型。
- 现有 Koopman 世界模型全是**单尺度**：Koopman Dreamer（谱约束+误差界）、K-PWM（双线性+部分观测）、μMPC（线性化预编译）。
- 多尺度 Koopman：Hierarchical Koopman Diffusion（图像生成，尺度特异子空间）、Time Scale Separation（控制理论，非学习）、KoopmanFlow（宏观/瞬态双分支）。
- 重整化：A Spectral RG View of Learning、Grokking RG、RG-guided lattice upscaling——全部是训练/生成/物理场，**没有"跨尺度算符交换"约束的潜变量动力学**。
- 反例必须正面回应：Why Koopman Structure Does Not Help Differentiable World Models（人形跟踪）——强制全线性会伤精度。

## 算法：RC-KWM（Renormalization-Commuting Koopman World Model）
- 潜变量 z，粗化映射 C（满行秩）。线性核 K，动作 B，残差 r。
- **硬交换**：K_c = C K C⁺，B_c = C B。粗层不独立学习，由细层导出。
- **RG 闭包**：惩罚 ||C r||²，残差留在被积掉的快子空间；细层保留非线性（回应反例）。
- **谱 RG**：ρ(K_c) ⊆ ρ(K)，谱隙比随尺度单调不减，β_s ≥ 0。
- **目标一致引导**：MSA（半松弛 OT）把当前帧作为反事实目的地，在目标处引导归零。
- 规划：粗层线性 MPC（决策变量 H·n_u，与 d 无关）+ 细层残差校正。

## 原型实验（CPU，numpy）
- A 数据效率：细数据充足、粗数据稀缺（M=5），独立粗 DMD vs RG 导出，200 步开环 MSE。
- B 长时稳定：独立粗模型在稀缺数据下谱半径>1 漂移，RG 导出继承细层 ρ≤1。
- C 谱嵌套：粗层谱是细层谱子集。
- D 残差闭包：C r 投影后粗层误差不放大。
- E 引导无偏：MSA 在目标处梯度归零，朴素排斥有偏。

## 自担风险（待 ChatGPT 评审）
1. 交换在非线性残差下只是近似，粗层误差界依赖 ||C r||。
2. C 的选择（固定池化 vs 学习）影响谱嵌套；学习 C 可能破坏不变子空间。
3. 合成实验不能证明真实机器人任务收益；需声明"机制验证"而非 SOTA。
4. 与负结果的边界：细层保留非线性，但粗层线性规划仍可能丢失动作曲率。
5. 样本复杂度命题只是估计量方差论证，不是完整 PAC 界。

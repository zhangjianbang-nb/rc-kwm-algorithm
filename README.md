# RC-KWM v2：重整化一致的多尺度潜变量动力学

> 2026-11-30 · 从 14,374 篇本地论文的前沿缺口出发，设计一个新算法，并用 CPU 原型与 ChatGPT 外部评审验证/修正。
>
> 在线报告：<https://zhangjianbang-nb.github.io/rc-kwm-algorithm/>

## 交付物

| 路径 | 内容 |
|---|---|
| `site/index.html` | 单页 HTML 报告：前沿地图、缺口、数学推导、架构图、原型结果、评审全文 |
| `notes/rc-kwm-design.md` | 算法设计文档 v2（完整推导、命题、实验计划、修改清单） |
| `proto/rckwm_proto.py` | v1 机制原型（12 维三尺度系统，10 项断言） |
| `proto/rckwm_v2_proto.py` | v2 决定性实验（慢快耦合扫描，5 项断言） |
| `results/results.json` | v1 全部结果与断言 |
| `results/v2_results.json` | v2 全部结果与断言 |
| `results/*.png` | 两张实验图 |
| `research/arxiv_scan.json` | 114 条定向扫描记录 |
| `research/chatgpt-review-question.md` | 发给 ChatGPT 的评审问题 |
| `research/chatgpt-review-full.txt` | 评审全文（12,908 字符） |
| `results/visual/` | 桌面/移动端视觉验收截图 |

## 一句话

粗层动力学必须由细层**导出**；但“导出”要成立，需要两个分开检验的条件：

1. **交换**：`K ker(C) ⊆ ker(C)` ⇔ `CK = K_c C`，缺陷 `D_comm = ||CK − K_cC||_F`；
2. **闭包**：`C r(z) = g_θ(y,a)`，误差 `D_close = E||Cr − g_θ||²`；失败时用 ARX(L) 记忆核兜底。

## 验证

```bash
PYTHONPATH=/home/whu/workspace/ai_workspace/multimodal-algorithms-deep-survey-20261020/.venv-libs \
  python3 proto/rckwm_proto.py      # 10/10 PASS
python3 proto/rckwm_v2_proto.py     # 5/5 PASS
```

关键结果：

- v1：200 步粗层 MSE，RG 导出 0.0175 vs 独立 DMD 0.1192（6.8×），且零粗数据仍优于 M=32 的独立拟合。
- v2：耦合 α=1 时，v1 误差 0.0863；ARX(6) 记忆核降到 0.0294（约 1/3）；细层 oracle 0.0067。
- 视觉验收：1440/390 两档，KaTeX 45 个、0 error，body 无横向溢出，控制台 0 error。

## 外部评审

ChatGPT（2026-11-30）判定 v1“不建议投稿”，指出 P1 对任意 C 不成立、粗化后非 Markov（Mori–Zwanzig 记忆核）、RG 只是残差惩罚的别名。v2 已逐条落地：交换改充要条件、闭包单独建模、RG 改半群/固定点、删除 MSA 与 P4 定理、线性 MPC 降为基线。评审全文见 `research/chatgpt-review-full.txt`。

## 边界

合成实验只证明机制，不证明 SOTA；真实任务需 MuJoCo/ManiSkill 对照，并做相同数据预算/相同模型容量的公平比较。A1/A2 不成立时，方法会退化或失效。

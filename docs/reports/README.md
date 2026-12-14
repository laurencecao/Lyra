# Lyra 326M 训练复盘

- [预训练全程复盘](pretrain-review.html)覆盖 194,396 步，包含分阶段收益、词嵌入与逐层梯度分析、系统开销和实验优先级。
- [SFT 全程复盘](sft-review.html)覆盖 8,883 步，包含回答掩码、三轮泛化差异、六个长度桶、行为样本与检查点选择。

两页均可直接用浏览器离线打开。曲线与逐层表使用仓库中 [预训练](../../audit/pretrain/data/) 和 [SFT](../../audit/sft/data/) 的完整时序快照。原始日志和代码链接使用仓库相对路径。

## 运行记录

| 阶段 | Comet 实验 ID | 训练日志 | SHA-256 前缀 |
|---|---|---|---|
| Pretrain | `a32d85842e914404b92c369d63a85f80` | [train.log](../../logs/train.log) | `8904f0c2` |
| SFT | `75e55f773c38496bbec1375e4b9bd619` | [sft-1207-1853.log](../../logs/sft-1207-1853.log) | `820362a8` |

## 历史报告

[2026-12-07 训练曲线逐图分析](lyra-training-curves-20261207.html)记录了预训练前半程，曲线截至第 95,300 步。其末值预测可与全程实测对照。

`work/` 仅用于生成这份历史报告。`data.json` 包含 22 条主曲线和 8 条逐层曲线，另有 `layers.json` 快照。运行以下命令前，需要备齐 `common.py` 引用的本地 CSV 并检查其路径。

```bash
cd work && python3 build.py
```

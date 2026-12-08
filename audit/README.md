# Lyra 326M · 训练审计（预训练 + SFT）

> 一次把两个 run 的全部指标拉下来、按模型结构来源分组、逐组分析。  
> 数据：**988 条指标 / 500,185 个点**（Comet 全量 `get-all`，不是面板截图）；预训练 194,396 步跑完，SFT 8,883 步跑完。  
> 生成：`python3 audit/tools/build.py && python3 audit/tools/analyze.py && python3 audit/tools/render.py`

---

## 0 · 一句话结论

- **预训练健康，跑满 6.370B token / 28.4 h**：val 5.9805 → **2.3262（best @189,500）**，末点 2.3301，ppl 10.28；末 5,000 步是平台，不是过拟合。
- **最值得处理的机制问题**：全局梯度从 0.279（@7.1k）涨到 0.875（@194.3k，+214%），与 `wte` 被 weight decay 压小（峰值 169.9 → 96.4）、`ln_f` 放大 3.33× 同步（相关 −0.958 / +0.993）。下一次实验先做“wte 移出 wd”的 A/B。
- **SFT 机制成功、但 3 epoch 过量**：val_base 2.29596 → **best 1.83859 @2,800（epoch 0.95）**；第 2 epoch 起点（≈5,922）train 30 步内 1.44→1.04、val 200 步内 1.8418→1.9193，之后 val 停在 1.94。**发行用 best.pt，不要 final.pt**（1.9462，比 best 差 0.108）。
- **v1 的外推被证伪**：94.5k 时判断“还能买 0.08 nats”，实际买到 **0.254 nats**（2.5801→2.3262）。不是训练异常，是“幂律 + 固定地板”在 lr 衰减段失效。
- **两个口径坑**：`vram_live` 恒 5.0059 GB（backward 前采样）、`vram_peak` 恒 25.16 GB（启动峰值）——用它们判断 batch 容量会得到相反结论。

---

## 1 · 分析模式复盘：v1 → v2

### 1.1 v1 是怎么做的（2026-12-07 报告）

| 要素 | v1 做法 | 结果 |
|---|---|---|
| 数据 | 22 条曲线的冻结导出，止于 95,300（49%） | 只能判“前半程健康” |
| 每图 | 固定四问：归谁 / 怎么算 / 是否正常 / 正常与异常机制 | **有效**，本次沿用 |
| 恒等式 | 11 条，在 93,400 单点核对 | **有效**，本次扩到全序列 |
| 逐层 | 只有 b0 的 8 条完整曲线 + 216 条 last/min/max | 不足以判“哪一层在漂” |
| 外推 | 幂律 + 固定地板，预测跑满 2.50 | **失效**（实际 2.3262） |
| 文本 | 未分析 | 缺一类证据 |

### 1.2 保留的四件事

1. **四问**：任何面板先问“归谁”，再问“怎么算”，再问“是否正常”，最后问“正常/异常机制”。缺一条就不算分析完。
2. **恒等式**：`ppl=exp(loss)`、`tokens=step×batch`、`best=cummin(val)`、`√ΣL2²=grad_norm`——用它们判断“读数是训练问题还是导出问题”。
3. **跨类不比 L2**：`q_norm` 64 维、`mlp.w1` 2.88M，L2 差 56 倍；跨类用 `L2/√numel` 或“梯度平方和占比”。
4. **写边界**：哪些是观测、哪些是推断、哪些没验证，逐条写。

### 1.3 改掉的五件事

| v1 的缺陷 | v2 的做法 |
|---|---|
| 只看前半程（49%） | **全量拉取** 481/507 条、到最后一个 step |
| 只有 b0 有完整曲线 | **219 个张量 × grad/weight = 438 条完整序列** |
| 单张总图，不分阶段 | **五段**（warmup/early/mid/late/tail），每段首末/均值/斜率 |
| 没有跨 run 对照 | SFT 与 base（189,500）逐张量比范数/梯度 |
| 用面板末点下结论 | 先做 **step 对齐**，再引用 best/极值 |

### 1.4 这次新增的三件事

1. **按结构分组**：A 目标 / B 优化 / C 嵌入 / D 归一化 / E Attention / F MLP / G 进度 / H 吞吐 / I 显存 / J 系统 / K 收尾。每组有独立的“参数占比、梯度占比、正常形态”。
2. **逐张量轨迹**：不只 last/min/max，能看到 b0.ln1 先崩后回升、b1 持续降、b16 持续升。
3. **文本轨迹**：389 条 `sample@step` 的长度/重复度，用来证明“单条样本不能判质量”。

---

## 2 · 目录

```
audit/
├── README.md                     ← 本页
├── lyra-audit.html               ← 可视化报告（28 张内联 SVG，1.2 MB）
├── cross_run.json                ← 219 个张量的跨 run 对照
├── raw/
│   ├── comet_pretrain.json.gz    ← 原始 get-all dump（388,746 点，9.3 MB）
│   ├── comet_sft.json.gz         ← 原始 dump（111,439 点，2.5 MB）
│   ├── logs/{train.log, sft-1207-1853.log}
│   └── samples_{pretrain,sft}/   ← 436 条文本样本原文
├── tools/
│   ├── build.py                  ← 原始 dump → series/inventory/layers/log/samples
│   ├── analyze.py                ← 分组、阶段、剖面、热力图、恒等式
│   ├── render.py                 ← 生成 HTML
│   └── charts.py                 ← 零依赖 SVG
├── pretrain/
│   ├── analysis.md               ← 376 行全周期分析
│   └── data/
│       ├── series.json.gz        ← 481 条指标的完整 (step,value)
│       ├── inventory.csv         ← 481 行逐指标清单
│       ├── layers.csv            ← 219 张量 × grad/weight
│       ├── analysis.json         ← 分组/阶段/剖面/热力图/恒等式
│       ├── log_metrics.csv       ← stdout 9,720 行（20 步粒度）
│       ├── samples.jsonl         ← 389 条样本 + 重复度
│       └── meta/params/assets
└── sft/
    ├── analysis.md               ← 357 行全周期分析
    └── data/（同上，506 条指标 / 1,777 行日志 / 47 条样本）
```

---

## 3 · 关键读数

### 预训练

| 项 | 值 |
|---|---|
| 步数 / token / 时长 | 194,396 / 6,369,968,128 / 28.40 h |
| val（首 / best / 末） | 5.9805 / **2.3262@189,500** / 2.3301 |
| ppl（末） | 10.28 |
| train loss（首 / 末） | 7.8781@100 / 2.3266@194,300 |
| grad_norm（min / max / 末） | 0.2785@7,100 / 2.4644@121,300 / 0.8751@194,300 |
| 裁剪次数（>1.0） | 4 / 194,396 |
| 吞吐 / step | 63.9k tok/s / 0.514 s |
| 显存（设备 / 峰值 / live） | 27.04 / 25.16 / 5.006 GB |
| GPU 利用率 / 温度 | 97.1% / 70.2°C（max 74） |

### SFT

| 项 | 值 |
|---|---|
| 步数 / token / 时长 | 8,883 / 72,769,536 / 0.583 h |
| epoch | 2.996 |
| val_base / best / final | 2.29596 / **1.83859@2,800** / 1.94625 |
| val_delta（best / final） | −0.4574 / −0.3497 |
| grad_norm（中位 / max） | 2.61 / 7.91@1,690 |
| 吞吐（槽位 / 有效 / 监督） | 48k / 35.7k / 18.3k per s |
| 显存（峰值 / live） | 6.288 / 4.20 GB |
| 权重变化（wte / wpe / ln_f） | −4.46% / +7.30% / +1.74% |

---

## 4 · 怎么复现

```bash
cd /Users/laurence/working/projects/Lyra

# 1) 原始数据已在 audit/raw/；若要从 Comet 重拉（需要 key）：
#    curl -H "Authorization: $COMET_API_KEY" \
#      "https://www.comet.com/api/rest/v2/experiment/metrics/get-all?experimentKey=<id>" \
#      -o audit/raw/comet_<run>.json

# 2) 构建派生数据
python3 audit/tools/build.py

# 3) 分组统计 + 恒等式 + 热力图矩阵
python3 audit/tools/analyze.py

# 4) 生成 HTML
python3 audit/tools/render.py
```

所有脚本只读 `audit/raw/`，输出只写 `audit/*/data/` 与 `audit/lyra-audit.html`；不连生产、不写 163、不改训练代码。

---

## 5 · 边界

1. **范数不是方向**：只有权重 L2，没有余弦/投影/有效秩；SFT 的“只动 embedding”是范数层面的观察。
2. **逐层是抽样**：梯度每 200 步、权重每 500 步；200 步以内的尖峰看不到。
3. **末步 194,396 的逐层和 0.8454 vs 全局 0.8751**（差 3.4%）是采样边界；其余 30 个抽样点误差 <1e-6。
4. **因果未证**：wte 缩小 ↔ grad_norm 上升是强相关，不是 A/B；b8 的“记忆层”、epoch 2 的“记忆”都是机制解释。
5. **文本样本是单次采样**（temperature 0.8 / top_k 40 / 120 token）；末步重复循环不等于模型末期退化。
6. **SFT 没有独立指令评测集**：45 个 eval 点 + 4 条轮转探针；“行为是否变好”只能手判。
7. **Comet 的 `sys.*` 是后台采样**，与 step 不对齐；0 值多为启动/结束，不是训练异常。

# Lyra-326M 后训练调研：RLHF / GRPO 的可行方案与数据

> 2026-12-09 · 面向 `/Users/laurence/working/projects/Lyra`
> 结论基于仓库实测（模型结构、SFT 结果、生成接口）与 2025–2026 公开文献；所有"估算"均已标注，未在本机跑过任何 RL 训练。

## 0 · 结论先行

**做 RLVR（可验证奖励的 GRPO），不做经典 RLHF（奖励模型 + PPO）；风格、边界与人格用 DPO/APO 收尾。**

五条判断：

1. **经典 RLHF 不划算。** PPO 需要 actor、critic、reward model、reference 四套模型和大量 on-policy rollout；326M 的策略很容易把 300M 级的奖励模型刷穿。同样的偏好数据，DPO 一次前向就能训，稳定得多。
2. **主算法用 Dr. GRPO 的无偏形式 + DAPO 的三个工程件。** 组内减均值、**不除标准差**、**不做长度归一**；加 dynamic sampling（丢掉全对/全错的组）、token-level loss、clip-higher（0.2/0.28）。这是目前对"小模型 + 短上下文"最稳的一组公开配方。
3. **上下文 1024 是硬约束。** completion 上限按 512 算，长链 CoT 的 RL 不可行；数据必须短，奖励也必须短。16384 词表的 logits 是显存大头：一次 98k token 的全量 logits 约 3.2 GB（bf16），必须分块算 logprob。
4. **第一步不是写算法，是任务探针。** 用 SFT-best 在候选任务上每题采样 8 条，测 pass@1 与组内方差；只保留 pass@1 ∈ [0.1, 0.9] 且零方差组 < 50% 的任务。326M 直接上 GSM8K 很可能全 0；零方差 = 零梯度，跑再久也不会动。
5. **数据走三层课程。** L0 格式/简单算术 → L1 GSM8K（先 cold-start CoT SFT）→ L2 抽取式 QA / Countdown；偏好阶段用 UltraFeedback/Tulu-3 mix，外加 1–2k 条自建人格对。

**推荐路线图（约两周，5090 单卡）**

```text
任务探针(1d) → cold-start CoT SFT(0.5d) → RFT 基线(0.5d)
→ L0 GRPO(1d) → L1 GRPO(2d) → DPO(0.5d) → 统一评测(1d)
```

如果探针显示**所有**任务 pass@1 < 5%，说明 326M 还接不住 RLVR：先做 cold-start SFT / 蒸馏，或直接转 DPO，不要硬上 GRPO。

---

## 1 · 项目现状与硬约束

| 项 | 实测值 | 出处 |
|---|---|---|
| 参数量 | 326,160,384（24 层 / 1024 维 / 16 头） | `audit/pretrain/data/summary_stats.json` |
| 词表 / 上下文 | 16,384 / 1,024 | 同上 |
| 预训练 | 6.37B token，best val 2.3262 | `audit/pretrain/analysis.md` |
| SFT | 215,064 例 / 8,883 步 / 2.996 epoch，best val **1.8386@2,800**，final 1.9463 | `audit/sft`、白板 |
| SFT 过拟合 | 第 3 个 epoch 起 val 由 1.84 回升到 1.94 | 同上 |
| 对话格式 | `<|user|>`=3, `<|assistant|>`=4, `<eos>`=2 | [sft_data.py](sft_data.py#L33-L36) |
| 生成接口 | 逐 token 重算全前缀，**无 KV cache** | [model.py](model.py#L164-L199) |
| 默认采样 | temp 0.7 / top_k 40 / top_p 0.9（RL 要改） | [chat.py](chat.py#L38-L40) |
| 算力 | 原 5090 pod 已做释放前归档（是否可重租需确认）；现有 160 = 4×A2 15GB | 白板 / 12-08 日志 |
| 许可 | 权重 CC-BY-NC-4.0（SFT 混入非商用数据） | README |

由这些事实推出的六条设计约束：

- **短**：prompt ≤ 256 token、completion ≤ 512 token；任何超过 1024 的样本直接丢。
- **难度的甜区很窄**：326M 的容量决定它只能学"一步到两步"的任务；GSM8K 原题对它是天花板，不是起点。
- **logits 要分块**：不能对整批 completion 一次算 `[B, T, 16384]` 的 logits；按 4k–8k token 分块，边算边 gather。
- **低 lr、短训练**：SFT 已经在第 3 个 epoch 过拟合，RL 的 lr 要比 SFT 低 1–2 个数量级，只跑 1–2 个 epoch。
- **必须能采样**：GRPO 要组内多样性，temperature 0.9–1.0、top_p 0.95、不要 repetition penalty（它会扭曲 logprob，改用奖励里的重复惩罚）。
- **先有评测集**：白板已把"50–100 条固定指令集"列为下一步缺口；没有它，RL 的收益无法判定。

---

## 2 · 先把三个词分开

| 范式 | 需要什么 | 信号 | 算力 | 能否提升"推理" | 326M 适配 |
|---|---|---|---|---|---|
| **经典 RLHF**（PPO + RM） | 偏好数据 → 训 RM → PPO 采样 | 标量奖励 | 4 套模型 + 大量 rollout | 间接 | 低：RM 易被刷，调参敏感 |
| **RLVR**（GRPO/RLOO） | 可验证的规则奖励 | 0/1 或稠密规则分 | 策略 + 参考模型 | 是（在 base 覆盖内） | 中：取决于任务难度 |
| **偏好优化**（DPO/ORPO/SimPO/APO） | 成对偏好数据 | 离线对数概率 | 策略 + 参考模型（ORPO/SimPO 可省） | 否（主要改风格/边界） | 高：稳定、便宜 |

**为什么 326M 不适合经典 RLHF：**

1. 奖励模型至少要 300M–1B 才有分辨力，和策略同量级；训练 RM 的数据与算力不比 DPO 少。
2. PPO 的 critic 要从头训，326M 的 value 估计噪声很大，GAE 的优势估计不稳。
3. 小策略的分布很窄，RM 的盲区很快就会被找到（长度、格式、谄媚）。
4. 同样的目标（有用、不跑偏、该拒就拒），DPO 用 5k–10k 对就能做，且可复现。

> 例外：如果目标是一个**无法用成对比较表达**的标量（例如"平均回答长度控制到 40 字"、"人格一致性打分"），才考虑 RM + PPO/GRPO。即便那时，也先用规则奖励近似。

---

## 3 · 算法选型

### 3.1 目标函数

**GRPO**（[DeepSeekMath](https://arxiv.org/abs/2402.03300)）：对每个 prompt 采 G 条回答，组内归一化优势，不做 critic：

```text
A_i = (r_i − mean(r_1..G)) / (std(r_1..G) + ε)
L   = −(1/Σ|o_i|) Σ_i Σ_t min(ρ_{i,t} A_i, clip(ρ_{i,t}, 1−ε, 1+ε) A_i) + β·KL(π_θ ‖ π_ref)
ρ_{i,t} = π_θ(o_{i,t} | q, o_{i,<t}) / π_old(o_{i,t} | q, o_{i,<t})
```

**Dr. GRPO**（[2503.20783](https://arxiv.org/abs/2503.20783)）指出两个偏差并去掉：

- **除标准差**会让"同一 prompt 内难度不同"的题被放大/缩小；全对或全错的组 std=0，除以 ε 等于把数值噪声放大成优势。改为 `A_i = r_i − mean(r)`。
- **除 |o_i|** 会让长回答（往往是错的）获得更大权重，训练中回答越写越长。改为除以一个常数（如 batch 内最大长度或总 token 数）。

**DAPO**（[2503.14476](https://arxiv.org/abs/2503.14476)）的四个工程件：

| 件 | 做法 | 对本项目的意义 |
|---|---|---|
| Clip-Higher | ε_low=0.2, ε_high=0.28 | 小模型需要更大的上界探索，防熵塌缩 |
| Dynamic Sampling | 丢弃全对/全错的组，补采到 batch 满 | **最关键**：326M 上大量组零方差，不丢就是白算 |
| Token-level Loss | 全 batch 的 token 求平均，而非每条序列先平均 | 避免长回答主导梯度 |
| Overlong Shaping | 超长/截断给惩罚 | 抑制长度爆炸（本项目 completion 上限 512，天然截断多） |

**GSPO**（[2507.18071](https://arxiv.org/abs/2507.18071)）：把重要性比从 token 级换成**序列级**（长度归一后的几何平均），序列级裁剪。对长序列和 MoE 更稳；326M 上可作为第二轮 A/B。

**RLOO**（[2402.14740](https://arxiv.org/abs/2402.14740)）：`A_i = r_i − mean(r_{j≠i})`，留一法基线，不需要 std。G 小（4–8）时比 GRPO 更简单，值得作为对照。

**REINFORCE++**（[2501.03262](https://arxiv.org/abs/2501.03262)）：全局（batch 级）优势归一化，无 critic，适合 batch 很大的场景；本项目 batch 不大，优先级低。

**Lite PPO**（[2508.08221](https://arxiv.org/abs/2508.08221)）：组内均值 + **batch 级**标准差 + token-level PPO loss，论文报告优于 GRPO/DAPO。它的关键结论是"归一化的层级"比算法名字更重要，值得在 L0 上做一次消融。

**偏好优化**：

- **DPO**（[2305.18290](https://arxiv.org/abs/2305.18290)）：`L = −log σ(β[log π(y_w|x)/π_ref(y_w|x) − log π(y_l|x)/π_ref(y_l|x)])`。
- **ORPO**（[2403.07691](https://arxiv.org/abs/2403.07691)）：把 SFT 与偏好合成一个损失，不需要参考模型；显存最省。
- **SimPO**（[2405.14734](https://arxiv.org/abs/2405.14734)）：无参考模型，长度归一奖励；对长回答偏差更稳。
- **APO**（Anchored Preference Optimization，SmolLM3 配方）：给奖励差设一个目标 margin，低数据量下抑制"似然位移"；3B 级的公开配方用它而不是 RLVR。

### 3.2 对比与取舍

| 算法 | 核心 | 优点 | 风险 | 本项目用法 |
|---|---|---|---|---|
| PPO | actor-critic + GAE | 理论成熟 | 4 模型、调参难、易崩 | 不做 |
| GRPO | 组内均值/标准差 | 无 critic、实现简单 | std 偏差、零方差组 | 基线 |
| **Dr. GRPO** | 去 std、去长度归一 | 修掉两个偏差、更省 token | 优势尺度随 batch 变 | **主算法** |
| DAPO | clip-higher + 动态采样 + token loss | 大规模可复现 | 组件多、依赖实现 | **采纳其中三件** |
| GSPO | 序列级重要性比 | 稳、适合长序列 | 实现复杂 | 第二轮 A/B |
| RLOO | 留一法基线 | 简单、G 小友好 | 方差略大 | 第一轮对照 |
| Lite PPO | 组均值 + batch std | 报告优于 GRPO/DAPO | 依赖 batch 组成 | L0 消融 |
| DPO | 离线成对 | 稳定、便宜 | 长度偏差、容量不足 | 风格/边界 |
| ORPO/SimPO | 无参考模型 | 省显存 | 效果略逊 DPO | 显存不够时 |
| APO | 目标 margin | 低数据稳 | 实现少 | 自建人格对 |

### 3.3 推荐组合

```text
主配置: Dr. GRPO
  G = 8, temperature = 0.95, top_p = 0.95, top_k = 0
  A_i = r_i − mean(r)                    # 不除 std
  loss = token-level PPO clip            # ε_low 0.2, ε_high 0.28
  dynamic sampling: 丢弃 std=0 的组
  β (KL) = 0.005（L0）/ 0.001（L1 纯数学）
  lr = 2e-6（L0）/ 1e-6（L1）, warmup 3%, cosine
  epochs = 1（L0）/ 1–2（L1）
```

**先跑 RFT 作为零成本基线**：每题采样 8 条，保留 reward=1 的样本做 SFT（拒绝采样微调，ReST/STaR 系）。它不需要 RL 数学，一天能出结果；如果 RFT 完全找不到正确样本，GRPO 也不会有梯度——这是一个便宜的先验判据。

---

## 4 · 奖励设计（RLVR 的核心）

"可验证"指**确定性解析器**，不是 LLM judge。326M 用不起 judge，也不该用。

| 奖励 | 实现 | 适用 | 失败模式 |
|---|---|---|---|
| `exact_match` | 归一化（小写、去标点、数字统一）+ 全等 | 算术、短答、分类 | 答案格式差异被判错 |
| `numeric_match` | 抽最后一个数，容差 1e-4 | 数学应用题 | 抽到中间步骤的数 |
| `f1` | token 级 F1 | 抽取式 QA | 复读题干也能拿分 |
| `json_schema` | `json.loads` + 键/类型检查 | 结构化输出 | 只对格式、不对内容 |
| `regex/format` | 正则、行数、词数、结尾标记 | 指令跟随 | 模型学会只输出格式壳 |
| `unit_test` | 执行测试用例（沙箱） | 代码 | 超时、逃逸、脏输入 |
| `length` | 超出区间扣分 | 抑制啰嗦 | 与正确性冲突时模型弃答 |
| `repeat` | 3-gram 重复率 > 0.2 扣分 | 326M 的复读 | 误伤列表/公式 |
| `eos` | 未以 EOS 结束扣分 | 防截断 | 模型学会乱停 |
| `refusal` | 关键词/分类器 | 边界 | 过度拒答 |

**组合建议（先用最简的）：**

```text
R = 1.0 · correct
  + 0.1 · format_ok
  − 0.2 · max(0, len/512 − 0.8)      # 超过 80% 上限开始扣
  − 0.1 · repeat_penalty
  − 0.1 · (not ended_with_eos)
```

**三条硬规矩：**

1. **正确性必须占主导**（≥ 0.8 的权重）。格式分一旦接近正确性分，模型会去刷格式。
2. **不要给"看起来对"的部分分**。326M 会把任何稠密信号学成捷径；要么对，要么错。
3. **奖励函数要有单测**。用 20–50 条人工标注的 (回答, 期望分) 做回归，改奖励前先跑一遍。

**反作弊监控**（每次评测都记）：

- 训练奖励 ↑ 但 held-out pass@1 不动 → 在刷奖励；
- 空回答率、复读率、平均长度突增；
- pass@1 ↑ 但 pass@8 ↓ → 多样性塌缩；
- 同一 prompt 的 8 条回答高度同质（distinct-3 < 0.5）。

---

## 5 · 数据方案

### 5.1 先做任务探针（1 天，必须先做）

对每个候选任务抽 200 题，用 SFT-best 采样 G=8（temp 1.0 / top_p 0.95 / max_new 384），记录：

```text
pass@1        = mean(reward)
pass@8        = mean(any(reward == 1))
zero_std_frac = fraction(groups with std(r) == 0)
mean_len, eos_rate, repeat_rate
```

入选条件（同时满足）：

- `0.1 ≤ pass@1 ≤ 0.9`
- `zero_std_frac ≤ 0.5`
- `eos_rate ≥ 0.9`
- `repeat_rate ≤ 0.2`

不满足就降难度（换更简单的数据集）或先做 cold-start SFT；**不要**靠调大 G 硬凑方差。

> 这一步与白板"下一步 ② 建 50–100 条固定指令评测集"是同一件事的两面：探针用的 200 题/任务可以裁出评测集，评测集必须与训练集按模板/来源切分，避免泄漏。

### 5.2 三层课程

| 层 | 任务 | 数据（HF id / 来源） | 规模 | 奖励 | 为什么放在这 | 风险 |
|---|---|---|---|---|---|---|
| **L0-1** | 指令跟随 | `google/IFEval` | 541 题 / 25 类 | 官方 instruction-level checker | 纯规则、零歧义，最容易出信号 | 题型太少，会过拟合 |
| **L0-2** | 格式/结构 | 自建（JSON、词数、列表、结尾标记） | 3k–5k | schema/regex | 把"听话"变成可验证 | 只学格式壳 |
| **L0-3** | 一步算术 | AddSub 395 / MultiArith 600 / SingleEq 508 | ~1.5k | numeric_match | 最可能稳的数学起点 | 太简单，方差小 |
| **L0-4** | 简单应用题 | ASDiv 2,305 / SVAMP 1,000 | ~3.3k | numeric_match | 从一步过渡到两步 | 仍可能全对 |
| **L1-0** | cold-start CoT | `microsoft/orca-math-word-problems-200k` 过滤 | 3k–5k | SFT（不是 RL） | 先教会"写步骤再答" | 教师答案太长 |
| **L1-1** | GSM8K | `openai/gsm8k`（main, train） | 7,473 | numeric_match + format | 主战场 | 326M 可能 < 5% |
| **L2-1** | 抽取式 QA | `rajpurkar/squad_v2` 过滤短答 | 20k–50k | F1 / EM | 稠密奖励、答案在文中 | 复读题干拿分 |
| **L2-2** | 算法拼数 | `Jiayi-Pan/Countdown-Tasks-3to4` 或自合成 | 2 万–5 万 | exact_match | 可自验证、TinyZero 验证过 | 搜索空间大 |
| **L2-3** | 代码 | `google-research-datasets/mbpp`（sanitized） | 974 | unit_test | 有条件再做 | 326M 大概率 < 5% |
| **P-1** | 通用偏好 | `HuggingFaceH4/ultrafeedback_binarized` | ~6 万对（清洗后 4.16 万） | DPO | 有用性/指令跟随 | 长度偏差 |
| **P-2** | 精选偏好 | `allenai/tulu-3-pref-mixture` | 8B 混合（UltraFeedback-cleaned 41,635 为主） | DPO/APO | Tulu 3 验证过的配比 | 许可需逐项核对 |
| **P-3** | 有用/无害 | `Anthropic/hh-rlhf` | 16.1 万对 | DPO | 拒答与边界 | 风格偏英文/长 |
| **P-4** | 摘要 | `CarperAI/openai_summarize_tldr` | 11.7 万 | DPO | 长度控制 | 摘要对 326M 偏难 |
| **P-5** | 属性偏好 | `nvidia/HelpSteer2` | 1 万 | DPO（按分数构造对） | 可控属性 | 需要构对 |
| **P-6** | 自建人格 | 用 SFT 模型对 1k prompt 采样 4 条，规则+人工排序 | 1k–2k 对 | DPO/APO | 最贴合 Lyra 的身份/边界 | 标注成本 |

**规模建议**：L0 合计 8k–10k prompt；L1 5k–8k；L2 2w–5w；偏好 5k–10k 对。RL 阶段每题只过 1–2 次，不需要百万级。

### 5.3 数据构造规范

统一成 Lyra 的对话格式（`<|user|>…<|assistant|>…<eos>`），存 JSONL：

```json
{"id":"gsm8k-0001","task":"gsm8k","prompt":"...","answer":"42",
 "reward":"numeric_match","split":"train","src":"openai/gsm8k","license":"MIT"}
```

管线六步：

1. **长度过滤**：prompt ≤ 256 token，completion ≤ 512 token（用 `datasets/pretrain/tok.model` 实测，不按字符估）。
2. **答案抽取**：数学题统一抽最后一个 `####` 后的数；QA 保留 answer_start 原文；代码保留测试用例。
3. **去重**：MinHash/精确哈希；GSM8K 与 Orca-Math 有重叠，按题目文本去重。
4. **切分**：按**模板/来源**切 train/val，不随机切；同一模板的变体不能跨集。
5. **污染检查**：GSM8K 题面可能出现在 FineWeb 预训练语料里；用 13-gram 重叠抽查，评测集另建 50 题手写集。
6. **奖励单测**：每个 reward 函数配 20 条正负例，CI 里跑。

### 5.4 许可提醒

- 权重已是 CC-BY-NC-4.0（SFT 混入 DailyDialog / Tulu-3 非商用子集），研究用途无新增障碍；**商用仍不行**。
- Tulu-3 数据是 ODC-BY；UltraFeedback 是 MIT；HH-RLHF 是 MIT；SQuAD 是 CC BY-SA 4.0；MBPP/IFEval 是 Apache-2.0。逐项以数据集卡片为准，报告里不要凭记忆写死。
- 用教师模型合成 cold-start 数据时，先看教师模型的输出条款；Orca-Math 已经是公开合成数据，优先用它，省掉这一层。

---

## 6 · 训练配方

### 6.1 分阶段超参

| 阶段 | 初始化 | 数据 | G | batch(prompt) | max_new | lr | β | epoch | 5090 估算 |
|---|---|---|---|---|---|---|---|---|---|
| cold-start SFT | SFT-best | Orca-Math 过滤 3–5k | — | 8k tokens/step | 512 | 1e-5 | — | 1 | ~20 min |
| RFT 基线 | SFT-best | L0 8k | 8 | 16 | 256 | 5e-6 | — | 1 | ~30 min |
| L0 GRPO | SFT-best | L0 8k | 8 | 16 | 256 | 2e-6 | 0.005 | 1 | 1–2 h |
| L1 GRPO | L0 模型 | GSM8K 7.5k | 8 | 16 | 384 | 1e-6 | 0.001 | 1–2 | 3–5 h |
| DPO | L1 模型 | 5–10k 对 | — | 8 | 512 | 5e-7 | 0.1 | 1 | ~1 h |

> `batch(prompt)` 指每步的**不同 prompt 数**；实际序列数 = batch × G。显存不够就降 batch，不要降 G（G 小于 4 时组内基线噪声太大）。

### 6.2 显存与吞吐（估算，需实测）

设 N=326e6，每步训练 token 数 T（prompt + completion）：

- 训练 FLOPs ≈ 6·N·T；生成 FLOPs ≈ 2·N·T_gen。
- 以 16 prompt × (256 + 8×384) ≈ 53k token/步：训练 ≈ 1.0e14 FLOPs，生成 ≈ 3.2e13。
- 5090 有效算力按 60 TFLOPS 估：训练 ~1.7 s + 生成 ~0.5 s + 采样/通信开销 → **3–5 s/步**；1,000 步约 1–1.5 h。
- 160 四卡 A2：单卡约 1/3–1/2 于 5090，DDP 后整体**慢 2–3 倍**；G=8、batch=8 更稳。

显存拆解（bf16）：

| 项 | 大小 |
|---|---|
| 权重 | 0.65 GB |
| fp32 master + Adam m/v | 1.3 + 2.6 GB |
| 梯度（bf16） | 0.65 GB |
| 参考模型 | 0.65 GB |
| 激活（53k token，全 checkpoint） | 4–8 GB |
| logits（分块 8k） | 0.5 GB |
| **合计** | **10–14 GB** |

结论：5090 32GB 宽裕；A2 15GB 要 checkpoint + 分块，batch 减半。**不做分块 logits 会直接 OOM**（全量 53k×16384×2B ≈ 1.7 GB，再加 backward 的临时量）。

### 6.3 监控指标与"四问"

按项目既有规矩，每张 RL 曲线都按四问写：

| 指标 | 归谁 | 怎么算 | 正常 | 异常机制 |
|---|---|---|---|---|
| `reward/mean` | 策略 | batch 内 reward 均值 | 先升后平台 | 平 = 无信号；跌 = 过优化/崩 |
| `reward/std` | 数据+策略 | 组内 std 的均值 | 0.1–0.5（二值） | ≈0 = 零方差；>0.5 = 任务太乱 |
| `zero_std_frac` | 数据 | 全对/全错组占比 | < 0.5 | 高 = 题太难/太易，动态采样在空转 |
| `kl` | 策略 vs 参考 | 每 token KL 均值 | 0.001–0.05 | 爆炸 = lr 高/off-policy |
| `clip_ratio` | 优化 | 被裁 token 占比 | 0.05–0.3 | >0.5 = 步长太大 |
| `entropy` | 策略 | token 熵 | 缓降 | 骤降 = 熵塌缩 |
| `completion_len` | 策略 | 平均生成长度 | 平稳/微升 | 暴涨 = 长度 hack |
| `pass@1`（held-out） | 模型 | greedy，固定 200 题 | 升 | 不升而 reward 升 = 刷分 |
| `pass@8`（held-out） | 模型 | 采样 8 条 | 不降 | 降 = 多样性丢失 |

**选模只用 held-out pass@1**，不用训练奖励；每次 eval 同时存 greedy 与 sampled 两组，避免"采样好看、上线拉胯"。

### 6.4 早停与回滚

- 连续 3 次 eval pass@1 不升 → 停；
- pass@8 相对峰值降 > 10% → 回滚；
- KL > 0.1 或 clip_ratio > 0.5 连续 50 步 → 降 lr / 加 β；
- 每阶段只保存 best 与 last 两个 checkpoint，附 config + 数据 hash。

### 6.5 失败模式

| 症状 | 原因 | 处理 |
|---|---|---|
| reward 全 0，不动 | 任务太难 / 零方差 | 降难度、加 cold-start、换 L0 |
| reward 升，pass@1 不动 | 奖励可刷（格式/长度） | 提高 correctness 权重、加 holdout |
| 长度爆炸 | 长度奖励/无 EOS 惩罚 | 去长度奖励、加超长惩罚、查 EOS |
| KL 爆炸 | lr 太大 / 参考模型没 eval() | 降 lr、加 β、`ref.eval()` |
| pass@8 掉 | 熵塌缩 | 升温度、降 lr、减 epoch |
| DPO 后更啰嗦 | 长度偏差 | length-normalized DPO / SimPO / 提 β |
| 训练集好、评测差 | 模板泄漏 | 按模板切分、手写评测集 |

---

## 7 · 工程落地

### 7.1 现状：没有 KV cache，RL rollout 不可行

[model.py](model.py#L164-L199) 的 `generate` 每生成一个 token 都把整段前缀重算一遍。按 512 token、128 条序列估：朴素实现约 6.5 万次前向，单步要几百秒；有 KV cache 后前向次数降到 512 次（每 token 一次），快 **~100 倍**。**这是上 RL 前必须先解决的第一件事**，无论走哪条路。

### 7.2 三条路

| 路径 | 工作量 | 优点 | 风险 | 建议 |
|---|---|---|---|---|
| **A. HF wrapper + TRL** | 2–4 天 | `generate`/logprob/GRPO/DPO 全是现成的；GRPOConfig 已支持 Dr. GRPO、DAPO clip、动态采样等 | 要把自定义模型注册成 `PreTrainedModel`；tokenizer 要包一层；依赖 transformers/trl | **先做，拿基线** |
| **B. 自研 loop** | 4–7 天 | 零依赖、可解释、顺手给 `chat.py` 加 KV cache；与本仓库风格一致 | mask/position/logprob 手写易错；要自己实现采样与裁剪 | 长期主线，A 的配方可直接搬 |
| **C. verl / OpenRLHF** | 1 周+ | 工业级、支持大规模 | Ray/重依赖，326M 用不上 | 不推荐 |

**A 的关键工作**（如果选 A）：

1. `LyraConfig(PretrainedConfig)`：`n_layer→num_hidden_layers` 等字段映射；
2. `LyraForCausalLM(PreTrainedModel)`：`forward(input_ids, attention_mask, labels, past_key_values, use_cache)` + `prepare_inputs_for_generation`；权重名保持 `wte/wpe/blocks.N/ln_f/lm_head`，直接 load；
3. tokenizer：包一层 sentencepiece，暴露 `eos_token_id=2`，**pad 复用已有 id（如 0），不要新增 token**（新增会破坏预训练 embedding），实现 `_tokenize`/`_convert_token_to_id`；
4. `AutoConfig.register("lyra", LyraConfig)` + `AutoModelForCausalLM.register`；
5. 用 20 步 smoke 对齐：同 prompt 下 HF 生成与 `chat.py` greedy 输出逐 token 一致，logprob 与手算一致（这是最重要的正确性判据）。

**B 的关键工作**：

1. `model.py` 加 `past_kv`：每层缓存 `k,v` `(B,H,T,hd)`，增量 forward 只算新 token；`wpe` 用绝对 position offset；
2. 批量采样：prefill 一次，KV 沿 batch 维 expand G 份；左 padding + attention mask；
3. 分块 logprob：completion token 按 8k 分块，gather target logprob，避免 `[B,T,V]` 峰值；
4. GRPO loss：token-level、clip-higher、KL、dynamic sampling；
5. 奖励函数独立成 `rl/rewards.py`，纯函数 + 单测。

**文件清单（两条路共用）**：

```text
rl/
  __init__.py
  data.py          # 读 jsonl → prompt/answer/reward_spec；长度过滤
  rewards.py       # exact/numeric/f1/json/repeat/length/eos
  rollout.py       # 采样（KV cache / HF generate）
  grpo.py          # 优势、loss、dynamic sampling
  dpo.py           # 偏好阶段
scripts/rl/
  probe_tasks.py   # 5.1 的探针
  build_rl_data.py # 5.3 的管线
  train_grpo.sh
  train_dpo.sh
docs/rl/
  datasets.md      # 数据卡与许可
  runs.md          # 每次 run 的配置/读数
```

### 7.3 TRL 配置草案（字段名以安装版本为准）

```python
from trl import GRPOConfig, GRPOTrainer

cfg = GRPOConfig(
    output_dir="checkpoints/rl/l0",
    num_generations=8,
    max_completion_length=256,
    temperature=0.95,
    top_p=0.95,
    learning_rate=2e-6,
    beta=0.005,                 # KL 系数
    loss_type="dr_grpo",        # 去 std / 去长度归一；若版本无此值，用 scale_rewards=False 近似
    scale_rewards=False,
    epsilon=0.2,
    epsilon_high=0.28,          # DAPO clip-higher
    mask_truncated_completions=True,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,   # 16 prompt/step
    num_iterations=1,
    logging_steps=5,
    save_steps=200,
    eval_strategy="steps",
    eval_steps=50,
)
trainer = GRPOTrainer(model=model, reward_funcs=[correct, format_ok, repeat_pen],
                      args=cfg, train_dataset=ds, processing_class=tok)
```

> 动态采样：如果安装版本的 TRL 没有内置"丢弃零方差组"，在 `reward_funcs` 里返回 `None` 让 trainer 跳过，或先用自己的 sampler 过滤 batch。**这一条不能省**，否则 326M 上大半算力会花在全对/全错的组上。

### 7.4 两周计划

| 天 | 事项 | 产出 |
|---|---|---|
| D1 | 探针：L0/L1/L2 各 200 题，G=8 | `probe.json`：pass@1 / zero_std / len / eos |
| D2 | 建 50–100 条固定评测集；定奖励单测 | `eval/lyra-eval.jsonl`、`rl/rewards.py` + tests |
| D3–5 | HF wrapper + TRL smoke（20 步，160 上） | 逐 token 对齐报告；一次 20 步 run |
| D6–7 | cold-start CoT SFT（Orca-Math 过滤） | `checkpoints/rl/cot`，GSM8K pass@1 复测 |
| D8–9 | RFT 基线 + L0 GRPO | 两条 reward 曲线 + 对比表 |
| D10–11 | 消融：std on/off、dynamic sampling、clip-higher | 3 组对照，选主配置 |
| D12–13 | L1 GSM8K GRPO | best checkpoint + 评测 |
| D14 | DPO（UltraFeedback 5k + 自建 1k） | 100 对人工 A/B；总结报告 |

**如果 5090 不重租**：D3 起全部在 160 上跑，batch 减半、时间 ×2–3；D12–13 的 L1 可能压缩到 3k prompt。

---

## 8 · 风险与反例

1. **Spurious Rewards**（[2506.10947](https://arxiv.org/abs/2506.10947)）：在 Qwen2.5-Math 上，随机奖励也能让 MATH-500 涨 21 个点；但换成 Llama3/OLMo2 就失效。Lyra 不是 Qwen，**不要指望"随便给个奖励就能涨"**；奖励必须真、评测必须独立。
2. **RLVR 不创造新能力**（[2504.13837](https://arxiv.org/abs/2504.13837)）：大 k 的 pass@k 上，base 往往不输 RL 后的模型；RL 主要是在 base 的覆盖里重新加权。326M 的上限由 SFT 决定，RL 只能把已有的正确样本"提上来"。
3. **零方差是常态**：326M 在 GSM8K 上可能 95% 的组全 0；dynamic sampling 会把它们全丢掉，于是"一步训练"变成"一步采样"。探针必须先回答"这个任务有没有可学的信号"。
4. **奖励 hacking**：格式分、长度分、EOS 分都可以被单独刷；正确性权重必须压倒一切，且每次 eval 都要看空答率/复读率。
5. **DPO 的长度偏差**：DPO 倾向于选更长的回答；用 length-normalized DPO（Tulu 3 的做法）或 SimPO，并监控平均长度。
6. **过拟合**：SFT 已经在第 3 个 epoch 过拟合；RL 只跑 1–2 个 epoch，KL 不能设为 0（纯数学任务除外），每 50 步看一次 held-out。
7. **评测污染**：GSM8K 题面可能出现在 FineWeb 预训练语料里；用 13-gram 抽查 + 手写 50 题做第二评测集。
8. **许可**：权重已是非商用；新增数据（Tulu-3、HH-RLHF、SQuAD）逐项核对，别把 NC 数据带进"可商用"的叙事。

---

## 9 · 验收判据与需要拍板的问题

**验收（建议值，按探针基线调整）**

- L0：held-out pass@1 相对 SFT **+15–25 pt**；zero_std < 30%；EOS > 95%；复读 < 10%。
- L1：GSM8K pass@1 **+5 pt**（仅当基线 > 5%）；pass@8 不低于基线。
- DPO：100 对人工/规则 A/B **win rate ≥ 55%**；平均长度增幅 < 15%。
- 回归：50 条通用指令 + 8 条固定 persona 探针不退化（win rate ≥ 45%）。
- 可复现：同 seed、同数据、同配置，reward 曲线在噪声内重合；配置进 git。

**需要拍板（按影响排序）**

1. **目标优先级**：推理/数学、人格/边界、代码，先做哪一个？（决定 L0 之后走 L1 还是 P6）
2. **是否允许引入 HF/TRL 依赖**？允许 → 两周内出数；不允许 → 先补 KV cache，工期 +3–4 天。
3. **是否接受 cold-start 合成数据**（Orca-Math 过滤）？不接受 → GSM8K 大概率无法起步。
4. **算力**：重租 5090，还是 160 四卡慢跑？前者一天出 L0 结果，后者三天。
5. **是否要做 RM + PPO**？（不建议；若要做，先准备 1 万对以上的领域偏好数据和独立的 RM 评测。）

---

## 10 · 参考

**算法**

- GRPO / DeepSeekMath — <https://arxiv.org/abs/2402.03300>
- DAPO — <https://arxiv.org/abs/2503.14476>
- Dr. GRPO（R1-Zero 批判）— <https://arxiv.org/abs/2503.20783>
- GSPO — <https://arxiv.org/abs/2507.18071>
- RLOO — <https://arxiv.org/abs/2402.14740>
- REINFORCE++ — <https://arxiv.org/abs/2501.03262>
- Lite PPO（Tricks or Traps）— <https://arxiv.org/abs/2508.08221>
- DPO — <https://arxiv.org/abs/2305.18290>
- ORPO — <https://arxiv.org/abs/2403.07691>
- SimPO — <https://arxiv.org/abs/2405.14734>
- KTO — <https://arxiv.org/abs/2402.01306>

**证据与配方**

- Spurious Rewards — <https://arxiv.org/abs/2506.10947>
- Does RL Really Incentivize Reasoning — <https://arxiv.org/abs/2504.13837>
- Tulu 3（含偏好混合与 length-normalized DPO）— <https://arxiv.org/abs/2411.15124>
- TinyZero（3B / Countdown / GRPO 复现）— <https://github.com/Jiayi-Pan/TinyZero>
- SmolLM3 后训练（SFT → APO → merging）— <https://huggingface.co/blog/smollm3>
- TRL GRPO 文档 — <https://huggingface.co/docs/trl/grpo_trainer>

**数据**

- `openai/gsm8k`、`hendrycks/competition_math`、`ChilleD/SVAMP`、`google/IFEval`
- `microsoft/orca-math-word-problems-200k`、`Jiayi-Pan/Countdown-Tasks-3to4`
- `rajpurkar/squad_v2`、`google-research-datasets/mbpp`
- `HuggingFaceH4/ultrafeedback_binarized`、`allenai/tulu-3-pref-mixture`、`Anthropic/hh-rlhf`、`nvidia/HelpSteer2`、`CarperAI/openai_summarize_tldr`

---

## 附录 A · 本报告的边界

- **已核实**：模型结构/参数量/词表/上下文（`audit/pretrain`）；SFT 步数、best step、过拟合（`audit/sft` + 白板）；生成无 KV cache（`model.py`）；采样默认值（`chat.py`）；上列论文的标题与摘要（arXiv 实读）。
- **未核实（估算/待实测）**：显存与步时（按 FLOPs 估算，未跑）；各数据集的精确条数与许可（以 HF 卡片为准）；326M 在各任务上的 pass@1（必须用探针测）；160 四卡的实际吞吐。
- **未做**：没有下载任何数据、没有改代码、没有跑训练、没有连 160/5090。

## 附录 B · 探针伪代码

```python
# scripts/rl/probe_tasks.py（示意，未执行）
for task, prompts in tasks.items():
    rows = []
    for p in sample(prompts, 200):
        outs = model.sample(p, n=8, temperature=1.0, top_p=0.95, max_new=384)
        r = [reward(task, o) for o in outs]
        rows.append(dict(pass1=sum(r)/8, pass8=float(any(x == 1 for x in r)),
                         std=statistics.pstdev(r), eos=..., repeat=...))
    summary = aggregate(rows)
    keep = (0.1 <= summary.pass1 <= 0.9 and summary.zero_std_frac <= 0.5
            and summary.eos_rate >= 0.9 and summary.repeat_rate <= 0.2)
    print(task, summary, "KEEP" if keep else "DROP")
```

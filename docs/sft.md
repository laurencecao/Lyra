# Phase 2 · SFT 运行手册

预训练结束后的第一步是把 base 变成一个助手。这份手册记录**已经验证过什么**、**怎么启动**、
**Comet 上会看到什么**，以及切换那一刻的检查清单。

## 0 · 状态（2026-12-08 00:30）

| 项 | 状态 | 证据 |
|---|---|---|
| 语料构建代码 | ✅ | `sft_data.py` + `scripts/build_sft.sh`；新增 `--only` / `--max-examples` 两条快速路径 |
| 语料校验 | ✅ | `scripts/check_sft.py`，冒烟语料 **31 passed / 0 failed** |
| 训练代码 | ✅ 已改 | `instruct.py` 接 Comet（此前**完全没有**记录），并补 3 处判据 |
| 冒烟（160，4×A2） | ✅ | 20 步：loss 8.34→8.09、val 8.40→8.06、best/final/last + summary 落盘 |
| Comet 记录 | ✅ 已验证 | 实验 `sft-comet-smoke` = **239 条曲线**（含 75 条逐层梯度 + 75 条逐层权重 + 2 条分桶 loss）|
| tokenizer 一致性 | ✅ | `tok.model` sha256 `fb2034fc…` 在本机 / 160 / 5090 **三处相同** |
| 全量语料 | ⏳ 构建中 | 160 上 tmux `sft-build`，6 源 ~70k 条 |
| 定时切换 | ⏳ 已登记 | 02:23 起每 10 分钟检查一次（预训练预计 02:38 结束）|

## 1 · 语料

```bash
# 全量（六个源，~70k 条，按 sft_data.py 的 per-source cap 截断）
./scripts/build_sft.sh

# 冒烟：300 条，只走本地 persona 集，秒级完成，不碰网络
python sft_data.py --out datasets/sft_smoke --pretrain-dir datasets/pretrain \
  --only lyra --max-examples 300
```

产物是四个文件加一份 meta：`train_ids.bin` / `train_mask.bin` / `train_index.bin`（int64 的
offset+len 对）/ `meta.json`。**tokenizer 从预训练复制，永不重训**——新 piece id 会让预训练
的 embedding 行全部失效，这也是 `instruct.py` 启动时会比对 vocab 的原因。

```bash
python scripts/check_sft.py --data-dir datasets/sft --sample 2000 --decode 1
```

校验的是**改不动嘴的判据**，不是"跑起来没崩"：

1. meta 与二进制一一对上（示例数、token 数、index 连续覆盖、末位对齐）；
2. **mask 可以从 token 流独立重算**——marker 记 0、assistant 内容与结尾 EOS 记 1、user 文本记 0；
3. 每条都以 `<|user|>` 开头、以 `<eos>` 结尾（EOS 是被监督的，模型才学会停）；
4. **没有任何被监督的位置把 `<|user|>` 当目标**（label shift 之后 y=ids[1:] 仍不能教它抢话）；
5. train / val 无完全相同的样本；
6. 每个长度桶都够铺满一个 micro-batch（语料太小时跳过，不误报）。

冒烟语料的读数：1164 训练行 / 9 验证行、supervised 占比 **0.728**（16,763/23,016）——persona 集
提问短、回答长，这个比例合理；换到 tulu3 混合语料会掉到 0.4–0.6。

## 2 · 启动

```bash
# 训练机上，tmux 里（关笔记本不影响）
tmux new -s sft
WAIT_FOR_PRETRAIN=1 ./scripts/launch_sft.sh
```

`launch_sft.sh` 做两件 `train_sft_5090.sh` 不做的事：

1. **等预训练真的结束**：`final.pt` 存在**且** `train.py` 进程消失才开。先用 SFT 去抢卡，
   轻则两边都慢，重则把 34 小时的预训练 OOM 掉。
2. **显存阶梯**：`8192×1 → 4096×2 → 2048×4`，三档都是 **8192 tokens/step**，所以 lr 5e-5
   的含义不变、两次运行的曲线可比。只有 OOM 才往下一档走，别的错误直接退出（不掩盖真 bug）。

梯队判据：第 1 档在第 1 步就要 `vram_peak` < 30 GB。官方 sheet 给的估计是 full checkpointing
下 20 GB 左右，但那是**没有 masked-CE 临时量**的数——第一次必须实测。

## 3 · Comet 上会看到什么

一次 SFT 实验里有 **239 条序列**，按"能回答什么问题"分四组。

### 3.1 训练窗口（每 `--comet-every` 步一个点，默认 10）

| 指标 | 定义 | 不要当成 |
|---|---|---|
| `loss` | 窗口内 **masked CE** 的均值（只有 assistant token 计分） | 全序列 CE；它天然比预训练 loss 高 |
| `loss_ema` | 上者的 0.9-EMA | 平滑过的"真值" |
| `ppl` | `exp(min(loss,20))` | 可比的语言模型困惑度（分母只有 assistant token）|
| `lr` / `lr_frac` | 当前 lr、占峰值比例 | — |
| `grad_norm` | **裁剪前**全局梯度范数 | 稳定性的唯一指标（要看逐层）|
| `step_s` / `data_ms` | 每优化步墙钟秒数、其中等 batch 的毫秒 | 纯前向速度 |
| `tok_per_s` / `valid_tok_per_s` / `sup_tok_per_s` | 含 padding 的槽位 / 真实 token / 被监督 token 的吞吐 | 三者不可混用，差 2–4 倍 |
| `examples_per_s` | 每秒样本数 | — |
| `tokens` / `sup_tokens` / `examples` | 累计（tokens = step × micro × accum）| — |
| `epoch` / `progress` / `wall_h` | 语料轮次、进度、墙钟小时 | — |
| `vram_gb` / `vram_live` / `vram_reserved` / `vram_peak` / `vram_frac` | 设备级 / 本进程分配 / 保留 / 峰值 / 占比 | `vram_gb` 含其他租户 |
| `batch_width` / `batch_rows` | 当前窗口最后一桶的宽度与行数 | 平均桶宽 |
| `pad_frac` / `sup_frac` | 槽位里 padding 与被监督 token 的比例 | 语料质量；这是**批几何** |
| `best_val` / `best_step` | 到当前为止最好的验证值与它的步 | 当前点的 val |

### 3.2 分桶 loss

`loss_by_bucket_128` … `loss_by_bucket_1024`（前缀 `loss_by_bucket`，后缀是桶宽）。
**必须分开看**：长度桶混合比例一变，窗口均值就自己动了；只有同一桶内的下降才算学习。

### 3.3 逐层（每 `--comet-layer-every` 步，默认 50）

`grad_norm_by_layer_*`（75 条：b0–b23 的 qkv/proj/q_norm/k_norm/mlp.w1-3 + ln1/ln2 + wte/wpe/ln_f）、
`weight_norm_by_layer_*`（75 条）、`grad_norm_layers`（3D 直方图）。

读法与预训练同一套：**L2 不能跨张量类型比**（q_norm 64 个元素 vs mlp.w1 2.88M），
要跨类比较就换成 `L2/√numel`；wte 会因为共享词表占掉大半梯度平方和，判断"某层是否异常"
只能看逐层图。

### 3.4 验证点（每 `--eval-every` 步，默认 200，**永不抽样**）

`val_loss` / `val_ppl` / `val_delta`（相对 base 的变化）/ `best_val` / `val_gap`（val − 窗口训练 loss）/
`eval_ms` / `eval_examples` / `eval_sup_tokens` / `improved`（0/1）。

`val_base` 是**开训前用 base checkpoint 在同一批固定验证 batch 上算的**，同时写进参数表。
没有它，"SFT 有没有用"就只能靠印象；有它，`val_delta` 是一个数，第一根验证点就能看出
"这轮把模型训坏了"。

### 3.5 文本与产物

- `sample@<step>`：每次验证用当前权重回答一条探针（4 条轮转），提示词与回答一起存；
- `corpus_preview@0`：3 条训练样本**按模型看到的样子**打印（marker 具名 + loss 区间），
  mask 写错在第一天就看得见，不用等到三天后从曲线反推；
- `final_probes`：收尾时 4 条探针一起存；
- 资产：`instruct.py`（log_code）、`meta.json`、`tok.model`、`sft_summary.json`（收尾一行一项）。

## 4 · 切换时序

```
02:23  第 1 次检查（预训练预计 02:38 结束，提前 15 分钟开始盯）
02:33  第 2 次
02:43  第 3 次 —— 大概率在这里确认 final.pt 已落盘、train.py 已退出
       → rsync 语料到 5090 → check_sft → tmux 里 launch_sft.sh
```

每次检查只跑四条只读命令：

```bash
ssh -p 25149 root@cpod-... 'pgrep -af train.py; ls -l /root/lyra/checkpoints/pretrain/'
# Comet：val_loss 最后一点是否停在 total step；run 是否还在
# 160：tail 语料构建日志，确认 ready
# 5090：nvidia-smi 确认显存已释放
```

**go 判据（四条同时成立）**：① `final.pt` 存在且大小 ≈ best.pt；② `pgrep train.py` 为空；
③ Comet 上该 run 的最后一步 = total，且最后一条 `val_loss` 已写入；④ `nvidia-smi` 显存回落到
< 1 GB（否则是 eval/落盘还在跑）。

## 5 · 失败模式

| 症状 | 原因 | 处理 |
|---|---|---|
| `vocab mismatch` | 语料用了别的 tokenizer | 重新用 `datasets/pretrain/tok.model` 建语料；**不要**去改 vocab |
| `missing pretrain tokenizer` | 只拷了 bin 没拷 tok.model | 拷 `tok.model`+`tok.vocab`（516 KB）|
| 第一步就 OOM | masked CE 的临时量 | 阶梯自动降到 4096×2；仍 OOM 再手动 `LADDER="2048 4"` |
| `no full batches` | micro-tokens 比最小桶还大，或语料太小 | 降 `--micro-tokens`，或换全量语料 |
| 验证集为空 | `--val-frac` 太小 + 语料小 | 冒烟用 `--max-examples ≥ 200` |
| Comet 上一片空白 | 没有 key / 没装包 | `[comet] no API key` 会明说；key 放在 `~/.comet.config`（注意 160 上 HOME=`/home/laurence`）|
| Comet 中途断 | 网络 | 追踪器只打印一次 `disabled after error`，训练继续；曲线会断但不影响权重 |

## 6 · 160 这台机器

4×A2（15 GB，sm_86）+ 40 核，`/data` 508 GB 可用；python 在
`/data/home/laurence/miniconda3/envs/py310`（torch 2.9.1+cu128，datasets 4.6.0）。

- **它不是训练机**：只用来建语料、跑校验、做冒烟；真正的 SFT 在 5090 上。
- pip 走 `https://mirrors.aliyun.com/pypi/simple`（tuna/pypi.org 在这台上解析到 IPv6，装不动）。
- `HOME=/home/laurence`，而工作目录在 `/data/home/laurence`——写配置别只写一处。
- 冒烟脚本 `scripts/smoke_sft_160.sh`：建语料 → 校验 → 20 步训练，一条命令复现。

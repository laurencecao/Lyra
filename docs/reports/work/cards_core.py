# -*- coding: utf-8 -*-
"""Cards 01-10: loss family, optimisation dynamics."""
import charts, common as K

def L(name, **kw):
    s = K.S(name)
    return charts.line_chart([a for a, _ in s], [b for _, b in s], **kw)


def Z(name, xmin, **kw):
    s = [(a, b) for a, b in K.S(name) if a >= xmin]
    return charts.line_chart([a for a, _ in s], [b for _, b in s], **kw)


CAP = '<div class="cap">{}</div>' 


def build():
    out = []

    # 01 loss
    svg = L("loss", ylabel="nats / token", color=charts.ACCENT) + CAP.format(
        "上图：全程 2–8 nats（早期下降占满纵轴）。下图：砍掉前 5,000 步，纵轴收到 2.45–2.75——尾段仍在降，且没有台阶。") + Z(
        "loss", 5000, ylabel="nats / token", color=charts.ACCENT, h=200)
    out.append(K.card(
        "c-loss", "loss", "训练损失 · 窗口均值交叉熵", "ok",
        "整个前向栈唯一的优化目标。图上这条线就是“模型现在能把下一个 token 猜得多准”，其余所有指标都是它的解释变量或环境变量。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>它不属于某一个层，而是<strong>整条前向链</strong>的联合产物：<code>wte + wpe → 24 × [RMSNorm → Attention(qkv/proj/q_norm/k_norm) → RMSNorm → SwiGLU(w1/w2/w3)] → ln_f → lm_head</code>（与 <code>wte</code> 权重共享），再叠上语料分布本身。它是唯一被反传的量：所有其它曲线的变化，最终都要解释成“它为什么这样走”。</p>"
             "<p>核心作用有两个：<em>质量判据</em>（降不下去就是模型/数据/超参之一有问题）和<em>预算判据</em>（还要不要继续烧 GPU）。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>ce_loss</code>（train.py:475–486）对一个 microbatch 内 32×1024＝32,768 个位置求平均 CE；<code>masked=false</code>，所以走 <code>reduction=&#39;mean&#39;</code>，没有掩码加权。一个日志窗口＝20 个 optimizer step，窗口值＝<code>running / (nwin × accum_steps)</code>（train.py:907），即 20 个 microbatch 的<strong>算术平均</strong>；由于 block_size 固定、无掩码，算术平均≈token 加权平均，不引入偏差。它<strong>不是</strong> <code>comet_every=100</code> 的 100 步平均——导出点只是从 20 步窗口里每 100 步取一个。</p>"
             "<p>预期：从均匀分布的 <code>ln(16384)=9.70</code> 附近起步 → 前几千步陡降（学分词频率、常见搭配）→ 拐点后进入幂律慢降，斜率逐段变缓但<strong>不归零</strong>；末段应与 <code>val_loss</code> 大致平行。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>7.878@100 → 5.05@1k → 3.24@5k → 2.739@30k → 2.705@50k → 2.571@90k，末点 2.569@94.8k，最低 2.502@92.7k。首点 7.88 低于 9.70，说明前 100 步（含 warmup 斜坡）已经把 unigram 统计吃掉了，这是对的。</p>"
             "<p>三段形状清晰：0–5k 陡降、5k–50k 拐点区、50k 后平稳衰减。与滑动 EMA 的残差标准差 0.099，但超过 3σ 的点只占 1.4% 且<strong>全部落在前 2,000 步</strong>——也就是说后 90% 的训练里这条线没有一次“回不去”的跃升。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常形态是<strong>幂律</strong>：<code>L(T) ≈ A·T^-α + L∞</code>。α 会随训练变小（学容易的先、难的在后），所以在 log-token 横轴上斜率变缓是必然，只要不为 0。</p>"
             "<p>异常有四种，且各有明确机制：<strong>(a) 过早平台</strong>（2.5 之前就压不动）⇒ 容量不足、数据重复率过高、或 lr 早已衰减到位；<strong>(b) 单点抬升 +0.5 以上且不回落</strong>⇒ 坏批次、bf16 溢出、或 lr 尖峰把参数推出盆地；<strong>(c) 缓慢上升而 val 不降</strong>⇒ 过拟合（此处 val 仍在降，排除）；<strong>(d) 振幅随训练变大</strong>⇒ lr 相对 batch 过大，梯度噪声主导。四种在图上都没有出现。</p>"),
        ]))

    # 02 loss_ema
    svg = L("loss_ema", ylabel="nats / token", color="#2b7a78")
    out.append(K.card(
        "c-loss-ema", "loss_ema", "训练损失 · 0.9 指数平滑", "ok",
        "同一条 loss 的低通版本，用来回答“趋势还在不在降”，而不是“这一步发生了什么”。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>不是模型的一部分，是<strong>日志层的滤波器</strong>。它的唯一职责是把 20 步窗口的采样噪声压掉，让人眼和早停规则看到趋势。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>ema_loss = 0.9·ema_loss + 0.1·shown</code>（train.py:910），每个日志窗口（20 步）更新一次，时间常数 10 个窗口 ≈ <strong>200 步 ≈ 6.5M token</strong>。两个常见的误读要排除：它不是对 Comet 导出点（每 100 步）做 EMA，也不是面板上 smoothing 滑块的平滑（那只影响显示）。</p>"
             "<p>预期：形状与 loss 相同、滞后约 200 步、噪声约为原来的 1/3。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常，但起点需要解释。</strong>首点 9.151@100 比同点 raw loss 7.878 高 1.27——因为它在 step 20/40/60/80 就已经在累积，而那几个窗口的 loss 本身在 9.3–9.6。随后走到 2.553@95k 后与 raw 的差稳定在 +0.02 内。</p>"
             "<p>把 9.15 当“初始 loss”会高估起步质量差；真实起点在 9.5 附近（对 16,384 词表的均匀分布 9.70 只低一点点）。</p>"),
            ("④ 正常与异常的机制",
             "<p>EMA 的滞后由 α 唯一决定：α=0.1 时 90% 响应需要 22 个窗口。因此<strong>“EMA 拐头”必然晚于真实拐点</strong>——用它判断“是否进入平台”可靠，用它定位“哪一步出事”不可靠（那要看 raw loss 与逐点残差）。</p>"
             "<p>异常信号：raw 与 EMA 的差持续变大（说明窗口噪声在涨，通常是 lr 或数据问题）；EMA 走平而 raw 仍在下（平台是错觉，只是噪声被压掉了）。</p>"),
        ]))

    # 03 ppl
    svg = L("ppl", ylabel="perplexity（log 轴）", log=True, color="#4a6fa5")
    out.append(K.card(
        "c-ppl", "ppl", "训练困惑度 exp(loss)", "info",
        "同一个数字换了一把尺子。信息量与 loss 完全相同，但视觉上会放大早期进步、压缩后期进步。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>与 loss 同源（整条前向链 + 输出分布）。作用是<strong>可读性</strong>：12.2 的直觉是“模型平均在约 12 个候选里挑”，比 2.5 nats 好懂。诊断上它不提供任何新信息。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>math.exp(min(loss, 20.0))</code>（train.py:944）。clamp 到 20 是为了防止 loss 异常时 ppl 溢出成 inf、把坐标轴拉坏——它只影响“坏步”的显示，不影响正常区间。</p>"
             "<p>预期：与 loss 一一映射，同升同降；因为是指数变换，早期看起来掉得极快，后期看起来几乎不动。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常，但读数要换算。</strong>2,638.9@100 → 12.19@95.2k；val 侧 395.6 → 13.20。前 1,000 步 ppl 掉 94%（2639→152），而同一段 loss 只掉 36%（7.88→5.02）——这不是“模型突然变聪明 26 倍”，是 exp 放大了早期区间。</p>"),
            ("④ 正常与异常的机制",
             "<p>ppl 与 loss 是一一映射，所以“ppl 有台阶”等价于“loss 有台阶”，不必两处分别判断。真正需要注意的是<strong>比较口径</strong>：ppl 的差值在不同量级不可比——14→13 是 −0.074 nats，而 3→2 是 −0.405 nats。跨实验比较要用 nats 或 bits/token（<code>loss/ln2</code>），不要用 ppl 的百分比。</p>"),
        ]))

    # 04 val_loss
    svg = L("val_loss", ylabel="nats / token", color="#7a4b8f") + CAP.format(
        "上图：全程。下图：5,000 步之后（纵轴 2.55–3.10），斜率缓慢但持续，没有平台段。") + Z(
        "val_loss", 5000, ylabel="nats / token", color="#7a4b8f", h=200)
    out.append(K.card(
        "c-val-loss", "val_loss", "固定验证集损失", "ok",
        "唯一衡量“没见过的话能不能接得上”的读数，也是 best.pt 的判据。这条线的斜率决定这次训练值不值得跑完。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>模型整体 + 一份<strong>固定的</strong>验证切片：8 批 × 32 窗口 × 1024 token＝262,144 token。它不参与梯度，因此是泛化的读数；也是早停、checkpoint 选择、以及“要不要加数据”的唯一依据。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>evaluate()</code>（train.py:830–843）用 <code>fixed_starts(seed=1234)</code> 抽一次窗口起点，此后每 500 步都测同一批文本，按有效 token 数加权。⇒ 逐点可比，代价是它只覆盖语料的 0.004%，单点噪声约 ±0.005 来自采样而非模型。</p>"
             "<p>预期：与 train loss 平行下降、略高；噪声 ±0.01；斜率先陡后缓，末段约 −0.4 nats/decade。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常且仍在改善。</strong>5.980@500 → 3.934@2k → 2.877@20k → 2.678@60k → 2.615@80k → 2.580@94.5k。189 个点里 31 次上升，<strong>最大单点回升 +0.008</strong>；最长连续不改善是 5 个点（2,500 步 ≈ 82M token），且那一段的累计涨幅也只有 +0.007——没有出现“平台”。</p>"
             "<p>用 20k 以后的数据拟合 <code>L=3.1e4·T^-0.53+2.30</code>，rmse 0.0057（拟合优度很好），外推到 6.37B token 得 <strong>2.50</strong>：剩余一半预算大约再买 0.08 nats（ppl 13.2 → 12.2）。这个收益不大但成本也低，属于“可以跑完”的量级。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常＝与 train 平行、噪声 ≤ ±0.01、段斜率 −0.4 nats/decade 量级。异常分三类：<strong>分叉</strong>（gap 单调扩大⇒过拟合，见 val_gap）；<strong>台阶</strong>（某点突然掉 0.1 以上⇒验证切片与训练集重叠，或数据管线换了）；<strong>平坦</strong>（train 还在降、val 不动⇒容量用尽或验证分布与训练不一致，此时加数据比加步数有用）。</p>"
             "<p>一个口径提醒：训练窗口是<em>有放回随机采样</em>，val 是固定切片，两者样本口径不同，gap 的绝对值（+0.03）不能直接与“无放回 epoch”实验对比。</p>"),
        ]))

    # 05 val_ppl
    svg = L("val_ppl", ylabel="perplexity（log 轴）", log=True, color="#8a5a9e")
    out.append(K.card(
        "c-val-ppl", "val_ppl", "验证困惑度 exp(val_loss)", "info",
        "验证侧的同义读数。它的价值只有一个：把“13.2”这个终值放进可比的历史坐标里。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>同 val_loss；用于对外沟通与跨模型对比（ppl 是文献里最常见的报数口径，且必须注明词表大小，因为 ppl 随词表变化）。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>math.exp(min(val, 20.0))</code>（train.py:933），每个评估点算一次，不做平滑。预期与 val_loss 同步。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>395.6@500 → 51.1@2k → 17.8@20k → 14.6@60k → 13.7@80k → <strong>13.20@94.5k</strong>。曲线形状与 val_loss 完全同构。</p>"),
            ("④ 正常与异常的机制",
             "<p>这里唯一值得记的是<strong>报数规范</strong>：ppl 13.2 对应 16,384 词表；换算成 bits/token 是 <code>2.5801/ln2 = 3.72</code>，与词表无关，跨模型比较应该用这个。如果看到“ppl 从 13.2 降到 12.9 就是重大突破”这类说法，先换算成 nats 再判断——0.023 nats 大约等于把 1 万条验证样本的均值再测一遍的噪声量级。</p>"),
        ]))

    # 06 best_val
    svg = L("best_val", ylabel="nats / token", color="#1d6b45")
    out.append(K.card(
        "c-best-val", "best_val", "历史最佳验证损失", "watch",
        "一条只升不降的阶梯（数值上只降不升）。它决定 best.pt 是哪一步，但面板上的末值这次比真实最佳晚了两个点。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>不属于模型，属于<strong>这次运行的记账</strong>：<code>best</code> 变量。它决定 <code>best.pt</code> 保存的是哪一步的权重，也是“要不要早停”的判据。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>if val &lt; best: best = val; save(best.pt)</code>（train.py:925–927）。⇒ 纯阶梯、单调不增、只在创新低时抬一格。预期：早期台阶密、幅度大，后期台阶稀、幅度小（因为噪声 ±0.005 已经接近真实改善速度）。</p>"),
            ("③ 图上是否正常",
             "<p><strong>形态正常，但读数有缺口（需注意）。</strong>阶梯从 5.98 一路到 2.586@93k；最后 10k 步只更新 2 次（2.586@91k → 2.582@93.5k）。</p>"
             "<p>问题在末尾：面板的 best_val 序列<strong>只到 step 93,500</strong>，而 val_loss 在 94,000 / 94,500 已经是 <strong>2.5801</strong>。若逻辑无误，真实 best 应为 2.5801。对照 metrics.csv，best_val 的 <code>LAST_STEP=93000</code>、<code>LAST_TIME=03:55:11Z</code>，而 val_loss 的曲线已到 94500 —— 这是<strong>导出/快照时间不一致</strong>，不是训练逻辑错。引用“best_val=2.5859”会低估 0.006 nats。</p>"),
            ("④ 正常与异常的机制",
             "<p>阶梯变浅、间隔变长是收敛的正常形状：当真实改善速率（~0.005 nats / 1k step）落进噪声（±0.005）时，best 自然停在原地。这正是“该考虑早停或换数据配比”的信号点，而不是故障。</p>"
             "<p>异常两种：<strong>best 长期不动但 val 明明创了新低</strong>⇒ 导出丢点（本次就是，属于可观测性缺陷）；<strong>best 更新后 loss 又持续上升</strong>⇒ 真过拟合，应回滚到 best.pt 并检查数据重复。</p>"),
        ],
        note="口径：本卡的“末值”取面板序列末点（93,500）；真实最佳见 val_loss（2.5801@94,000）。"))

    # 07 val_gap
    svg = L("val_gap", ylabel="val − train (nats)", color="#a8690f")
    out.append(K.card(
        "c-val-gap", "val_gap", "泛化间隙 val − train", "ok",
        "唯一直接告诉你“有没有开始背答案”的曲线。现在它在 +0.03 附近小幅震荡，没有系统性抬升。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>不是模型的一部分，是<strong>两套评估口径的差</strong>：固定验证切片减去同期训练窗口。核心作用是区分“还在学规律”与“开始记样本”。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>val_gap = val − shown</code>（train.py:934），其中 <code>shown</code> 是该 step 所在 20 步窗口的训练 loss。两者都无掩码，可直接相减；但训练窗口是随机采样、验证是固定切片，所以差里含 ±0.01 量级的采样噪声。</p>"
             "<p>预期：训练早期略负或接近 0（验证集更容易时），随后稳定在 0 到 +0.05 的小区间；<strong>单调上升才是过拟合</strong>。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>−0.018@500，最低 −0.056@2.5k，最高 +0.091@5.5k（早期窗口噪声），之后长期在 +0.01 ~ +0.05，均值 +0.027，末点 +0.041@94.5k。</p>"
             "<p>分段均值几乎不动：前 40k 为 <strong>+0.025</strong>、最后 34k 为 <strong>+0.030</strong>、全期 +0.027。“缓慢扩大”只有 0.005，远小于噪声带（±0.01），<strong>不足以判过拟合</strong>。真正的判据是“连续 20 个评估点都在上升”，这里最长只有 5 个。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：gap 围绕一个小正数震荡，因为它主要由“固定切片 vs 随机采样”的口径差和窗口噪声构成。异常三种：<strong>单调爬升</strong>（每次评估都创新高，斜率稳定）⇒ 过拟合，机制是模型开始记住具体 n-gram 而不是分布；<strong>长期大幅为负</strong>⇒ 训练侧被人为加难（dropout、掩码、增强），本例 <code>masked=false</code>，不会出现；<strong>突然跳到 +0.5</strong>⇒ 验证集与训练分布脱节（数据换了、或验证切片被污染）。</p>"),
        ]))

    # 08 grad_norm
    svg = L("grad_norm", ylabel="L2（裁剪前）", color="#a3342b", clips=[1100])
    out.append(K.card(
        "c-grad-norm", "grad_norm", "全局梯度范数（裁剪前）", "ok",
        "数值健康度的第一读数，也是“clip 到底有没有起作用”的判据。500 个点里只有 1 个越过阈值 1.0。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>所有可训练参数的梯度 L2 合成（219 个张量）。它既衡量<em>数值稳定性</em>，也衡量<em>当前处于损失曲面的什么位置</em>：大＝陡峭/不稳，小＝平坦/接近收敛或饱和。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>clip_grad_norm_(params, 1.0)</code> 的返回值＝裁剪<strong>之前</strong>的全局 L2（train.py:893）；记录的是该窗口<strong>最后一个</strong> step 的值，不是窗口平均。阈值 1.0：返回 &gt;1 说明这一步真的被裁了。</p>"
             "<p>我做过一次独立核对：把 219 条逐层 L2 的平方和开方，@93,400 得 <strong>0.42602845</strong>，同一 step 的全局值 <strong>0.42602819</strong> —— 完全吻合，证明两者读的是同一批梯度，逐层图与全局图可以互相解释。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>0.765@100 → 峰值 1.059@1,100（唯一一次 &gt;1，落在 warmup 里）→ 谷值 0.279@7,100 → 之后单调回升：0.322（20–30k）→ 0.354（50–60k）→ 0.391（70–80k）→ 0.438（90–94k）。p50 0.35、p99 0.72。</p>"
             "<p>一个必须知道的分解：<strong>wte（共享的 embedding/lm_head）一张张量就占平方和的 65.6%</strong>，24 个 block 合计只有 33.7%。所以这条“全局”线的走势主要是在讲 embedding 表，而不是“每层都健康”。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：平滑、量级 0.1–1、尖峰孤立且能自行回落。异常：<strong>尖峰 &gt;5–10 且 loss 同步抬升</strong>⇒ 爆炸前兆（lr 过高、bf16 溢出、坏批次）；<strong>长期 &lt;0.01</strong>⇒ 梯度消失或饱和；<strong>持续单调上升 + loss 平台</strong>⇒ 曲率变大（参数进入更尖锐的区域，常见于 lr 衰减期）。</p>"
             "<p>本例后期 0.32→0.44（+37%）属于第三类的良性版本：lr 在余弦下降，参数在收敛到更窄的盆地，梯度范数回升是常见伴生现象，只要 <code>val_loss</code> 仍在降就不是问题。真正的风险点在“回升 + val 走平”同时出现。</p>"),
        ],
        note="红线标出唯一越过裁剪阈值 1.0 的点（step 1,100）。"))

    # 09 lr
    svg = L("lr", ylabel="learning rate", color="#0f6d6a")
    out.append(K.card(
        "c-lr", "lr", "学习率", "ok",
        "2000 步线性 warmup 到 6e-4，再用 192,396 步余弦退到 6e-5。图上每一点都能用公式复算出来。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>优化器（AdamW）的超参，不属于模型。它决定“每一步能走多远”，因此也决定了 loss 曲线的形状：warmup 段决定早期是否炸，衰减段决定末段能否收敛到细结构。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>get_lr(step, warmup=2000, mx=194396, hi=6e-4, lo=6e-5)</code>（train.py:489–493）：<code>step&lt;warmup</code> 时 <code>hi·(step+1)/warmup</code>；否则 <code>lo + 0.5(hi−lo)(1+cos(π·p))</code>，<code>p=(step−warmup)/(mx−warmup)</code>。</p>"
             "<p>注意 <code>step</code> 是 0 基：日志点 100 对应内部 99，于是 lr＝6e-4×100/2000＝3e-5，与图上完全一致。我逐点核了 8 个点（含末点 95,100），<strong>复算误差为 0</strong>。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常，形状与公式严格一致。</strong>3e-5@100 → 峰值 6e-4@2,000 → 3.437e-4@95.1k（峰值的 57.3%）。</p>"
             "<p>有一个容易误读的地方：<strong>lr 走到 57% 不代表预算花掉 57%</strong>。对整条曲线积分，95.1k 时已花掉 <strong>74.6%</strong> 的“步长预算”——cosine 的前半段走得远、后半段走得短。评估“还要不要继续”时应该看这个积分，不是看 lr 的比例。</p>"),
            ("④ 正常与异常的机制",
             "<p>warmup 的作用是等 AdamW 的二阶矩估计稳定；2000 步（占 1%）对 195k 步是标准量级。本例唯一一次 <code>grad_norm&gt;1</code>（1.059@1,100）正好落在 warmup 内、lr 才 3e-4 的时候，属于预期内的小扰动。</p>"
             "<p>异常形态：warmup 期就出现 loss 尖峰（warmup 太短或 lr 太高）；cosine 走完但 loss 仍在明显下降（预算不足，应延长或提高 min_lr）；末段 lr 已接近 0 而 loss 震荡（min_lr 太低导致“冻结在半路”）。</p>"),
        ]))

    # 10 lr_frac
    svg = L("lr_frac", ylabel="lr / 峰值", color="#2b7a78")
    out.append(K.card(
        "c-lr-frac", "lr_frac", "学习率占峰值比例", "info",
        "一条与超参无关的“进度尺”。它的用处是：把 loss 的拐点对齐到 cosine 的相位，而不是对齐到步数。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>优化器状态的归一化视图，不是新的物理量。作用是让不同 lr 规模的实验可以在同一根轴上比较“现在处于调度表的哪个位置”。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>lr / args.lr</code>（train.py:945）。预期：0.05 起步（第一步 3e-7/6e-4，图上首点因采样在 step 100 所以是 0.05）→ 1.0@2,000 → 0.1@19.4 万步。是一条与 lr 完全同构、只是纵轴换成比例的曲线。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>0.05 → 1.000@2k → 0.573@95.1k。这条线本身没有诊断价值，但它说明一件事：<strong>本次训练的“有效学习”已经过去约 3/4</strong>（按 lr 积分算 74.6%），而 token 只用了 48.9%。后半程的边际收益会明显低于前半程。</p>"),
            ("④ 正常与异常的机制",
             "<p>把它当“温度计”用：如果 loss 的拐点出现在 lr_frac≈0.9（还在高 lr），说明模型容量或数据已经先到瓶颈；如果出现在 lr_frac≈0.2（lr 已经很低），说明是 lr 衰减本身带来了改善，可以考虑更长的 warmup 或更慢的衰减。本例 train loss 的拐点大致在 5k–20k 步（lr_frac 1.0→0.95），属于“高 lr 期就基本定型”的常见形态。</p>"),
        ]))

    return "\n".join(out)

# -*- coding: utf-8 -*-
"""Cards 11-22: throughput, pipeline, progress, VRAM."""
import charts, common as K

def L(name, **kw):
    s = K.S(name)
    return charts.line_chart([a for a, _ in s], [b for _, b in s], **kw)


def build():
    out = []

    # 11 tok_per_s
    svg = L("tok_per_s", ylabel="tok/s（EMA）", color="#0f6d6a")
    out.append(K.card(
        "c-ton", "tok_per_s", "平滑吞吐", "ok",
        "把 step 换算成 token/秒的 EMA 版本。它决定 ETA，也决定“这张卡到底跑到几成功力”。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>不属于模型，是<strong>硬件 × 实现</strong>的读数：batch、block、compile、checkpoint 策略、显存带宽共同决定它。它不随训练进展变化，除非实现或环境变了。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>ema_inst = nwin·32768/dt</code>，再 <code>ema = 0.9·ema + 0.1·ema_inst</code>（train.py:902–903）。<code>dt</code> 是上一个日志边界到这一个边界的墙钟；<strong>eval、save、采样都不计在内</strong>（<code>last_t</code> 在 eval 之前就更新了），所以这条线是“纯训练循环”的吞吐，不会被每 500 步的评估拖出锯齿。</p>"
             "<p>预期：torch.compile 的前几十步有 autotune 抖动，之后稳定在硬件上限，波动 &lt;5%。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>30.6k@100（compile 还没热）→ 52.8k@300 → 63.8k@1k，之后进入 62.0–64.5k 的平台；最后 10k 步均值 <strong>63.55k</strong>、末点 62.5k。全程极差 30.6–64.5k，去掉前 300 步后只有 61–65k。</p>"
             "<p>与理论值对得上：32,768 token/step ÷ 0.5146 s/step ＝ <strong>63.7k tok/s</strong>，三条吞吐/耗时曲线互相自洽。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：一条快速上升的暖机段 + 一条 &lt;2% 波动的平台。异常三种：<strong>阶梯下移</strong>（显存碎片触发 allocator 重排、或降频/温度墙）；<strong>周期性锯齿</strong>（数据加载或评估被算进来了）；<strong>持续缓慢下滑</strong>（内存泄漏、page cache 抖动、或另一进程抢卡）。</p>"
             "<p>注意口径：这个数是“处理的 token 数”，包含被掩码的位置（本例无掩码，所以等于有效 token）。做成本估算时要再乘上“有效 token 占比”，否则会低估单位成本。</p>"),
        ]))

    # 12 tok_per_s_inst
    svg = L("tok_per_s_inst", ylabel="tok/s（窗口瞬时）", color="#4a6fa5")
    out.append(K.card(
        "c-toni", "tok_per_s_inst", "窗口瞬时吞吐", "ok",
        "未平滑版本。EMA 告诉你“平均水平”，它告诉你“有没有卡顿”。两者之差就是稳定性的度量。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>同上，但用途不同：它是<strong>stall 探测器</strong>。EMA 会掩盖 1–2 个窗口的停顿，瞬时值不会。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>ema_inst = nwin × 32768 / dt</code>（train.py:902），即这个 20 步窗口的真实吞吐，不做平滑。预期与 EMA 同量级、抖动略大、无孤立深坑。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>64.8k@100 → 平台 62.6–62.8k；最小值 61.1k@3.6k，没有低于 61k 的点。与 EMA 的最大偏离 &lt;2.5%，说明<strong>没有长时 stall</strong>——如果有，EMA 与瞬时值会拉出可见的喇叭口。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：两条线贴合。异常：瞬时值出现 &lt;50% 的孤立深坑 ⇒ 该窗口被某个非训练任务占用（编译、checkpoint 落盘、评估残留、其他进程）；瞬时值长期低于 EMA ⇒ 吞吐在下降，EMA 只是还没跟上。这两种情况都应该去 <code>data_ms</code> 与 <code>eval_ms</code> 找对应窗口。</p>"),
        ]))

    # 13 step_s
    svg = L("step_s", ylabel="秒 / optimizer step", color="#7a4b8f")
    out.append(K.card(
        "c-steps", "step_s", "每步墙钟耗时", "ok",
        "tok/s 的倒数形式（×32,768）。看它比看吞吐更直观：0.51 秒一步，19.4 万步就是 27.8 小时。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>实现与硬件的综合读数，用于<strong>工期与成本</strong>：<code>剩余步数 × step_s</code> 就是 ETA。它也是发现“训练变慢”的第一现场。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>dt / max(nwin,1)</code>（train.py:908），窗口内平均。预期：暖机后一条 0.50–0.52 的平坦带；因为 eval 被排除在 dt 之外，不应该出现“每 500 步一个尖峰”。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>0.5055@100 → 0.536@3.6k（唯一的小台阶，compile 二次编译/autotune 的尾巴）→ 之后 0.506–0.515；全程序均值 0.5146。</p>"
             "<p>换算：95,000 × 0.5146 ＝ 48,887 s ≈ <strong>13.6 小时</strong>；跑满 194,396 步约 <strong>27.8 小时</strong>。这个数字与 tok/s 推出的 63.7k 完全一致。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：平坦、暖机后无台阶。异常：台阶式跳升（配分器碎片、页回收、降频）；周期性尖峰（若把 eval 算进来就会出现，本例没有）；缓慢爬升（显存泄漏导致 allocator 变慢、或数据文件被换页）。</p>"
             "<p>一个易错点：<code>step_s</code> 的分母是 optimizer step 数，所以改 <code>accum_steps</code> 会同时改 <code>step_s</code> 和“步数”，工期估算必须用 token 口径而不是步数口径。</p>"),
        ]))

    # 14 data_ms
    svg = L("data_ms", ylabel="毫秒 / step", color="#a8690f")
    out.append(K.card(
        "c-datams", "data_ms", "数据加载等待耗时", "ok",
        "判断“GPU 在等数据，还是数据在等 GPU”的唯一直接证据。中位数 0.76 ms，占步时的 0.15%。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>数据管线（memmap 随机读 + pinned 拷贝 + H2D）与 GPU 计算之间的等待。它是<strong>瓶颈归属</strong>的判据：如果它接近 <code>step_s</code>，说明是 host-bound，加卡没用。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>1000 × t_data_win / nwin</code>（train.py:909），其中 <code>t_data</code> 只包住 <code>get_batch()</code>（train.py:873–874），即 <code>np.random.randint</code> 取起点 + <code>np.copyto</code> 从 memmap 拷到 pinned 缓冲。预期：远小于 <code>step_s</code>（几毫秒 vs 几百毫秒），偶发尖峰来自 page cache 冷启动。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>均值 1.76 ms、中位 0.76 ms，占 0.5146 s 步时的 <strong>0.34%</strong>；最大 35.3 ms 出现在 step 600（首个窗口，memmap 冷读），第二个大点 13.1 ms@5,100，其余全部 &lt; 8 ms。只有 2 个点超过 10 ms。</p>"
             "<p>结论明确：这是一个 <strong>GPU-bound</strong> 的 run，数据侧不是瓶颈，也没有必要上多进程 loader。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：稳定在步时的几个百分点内，尖峰只在开头。异常：持续上升（存储变慢、memmap 被换出、pinned 内存竞争）；与 <code>tok_per_s</code> 反向同步（GPU 在等数据，典型是 loader 的 Python 开销或随机访问落到了慢盘）；周期性尖峰（内存压力触发的回收）。</p>"),
        ]))

    # 15 eval_ms
    svg = L("eval_ms", ylabel="毫秒 / 次评估", color="#1d6b45")
    out.append(K.card(
        "c-evalms", "eval_ms", "验证阶段耗时", "watch",
        "不是“前向一次要多久”，而是“每次评估一共花了多久”——它把保存 checkpoint 和生成样本文本也算进去了。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>评估流程的总成本（8 批前向 + 2 次 <code>torch.save</code> + 120 token 采样），用于算“评估吃掉多少预算”。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p>计时范围是 <code>_t_eval</code> 到采样结束（train.py:923–935），因此<strong>包含三件事</strong>：① <code>evaluate()</code> 的 8 批 forward；② <code>save(best)</code> 与 <code>save(last)</code> 两次落盘；③ <code>sample()</code> 的 120 步自回归。后两项才是方差的主要来源。</p>"
             "<p>预期：5–15 s 区间波动，均值约 9 s；不应随时间趋势性上升（除非 checkpoint 变大或磁盘变慢）。</p>"),
            ("③ 图上是否正常",
             "<p><strong>数值正常，口径需注意。</strong>均值 8,979 ms，最小 4,852@45k，最大 16,644@1k；190 次评估合计约 <strong>28.5 分钟</strong>，占 13.6 小时的 <strong>3.5%</strong>。</p>"
             "<p>波动 3.4 倍不是“验证变慢了”，而是落盘 I/O 与采样的抖动：单次 <code>save</code> 要写 326M 参数的 state_dict（bf16 约 0.65 GB）＋ AdamW 两个 fp32 矩（约 2.6 GB），合计 3.3 GB 量级，在 page cache 压力下会明显变慢。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：在一个区间内抖动、无趋势。异常：<strong>趋势性上升</strong>⇒ 磁盘写放大/空间不足/checkpoint 目录跨网络；<strong>同时出现 tok/s 下降</strong>⇒ 评估的 <code>empty_cache()</code> 之后重新分配导致碎片；<strong>尖峰与 val_loss 同步</strong>⇒ 说明卡在采样上（模型输出了超长/异常 token）。</p>"
             "<p>要把“纯评估耗时”与“保存+采样”分开，应该在代码里再切一个计时器；现在这个数只能回答“评估一共花多少”，不能回答“8 批前向要多久”。</p>"),
        ]))

    # 16 tokens
    svg = L("tokens", ylabel="累计 token", color="#0f6d6a")
    out.append(K.card(
        "c-tokens", "tokens", "累计处理 token", "ok",
        "横轴的物理单位。它把“步数”翻译成“看了多少字”，也是所有 scaling 比较的分母。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>不属于模型；是<strong>训练预算</strong>的计量。所有关于“这个 loss 值不值得”的判断，最终都要落到 token/参数比上。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>step × tps_step</code>，<code>tps_step = batch 32 × accum 1 × block 1024 = 32,768</code>（train.py:949）。预期：严格线性，斜率恒定；任何弯折都说明记账错了。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常，且可验证。</strong>3.28M@100 → 3.12B@95.2k；我逐点核对了全部 470 个点，<code>tokens == step × 32768</code> 无一例外。</p>"
             "<p>换算到模型规模：6.37B / 326M ＝ <strong>19.5 token/param</strong>，几乎正好落在 Chinchilla 的 20 附近；当前已用 3.12B（约 9.6 token/param）。也就是说这次 run 的设计目标是“算力最优”，不是“过训练”。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：直线。异常：在 eval 点出现平台（说明 tokens 只在 eval 时记，训练点没记）；斜率变化（batch/accum 中途改了）；末点与 <code>step×32768</code> 不符（记账 bug）。</p>"
             "<p>一个口径：这里的 token 是<strong>处理过的位置数</strong>，不是去重后的语料量。因为训练窗口有放回采样，同样的 token 数对应的“不同文本量”会小于它。</p>"),
        ]))

    # 17 epoch
    svg = L("epoch", ylabel="等效语料轮次", color="#4a6fa5")
    out.append(K.card(
        "c-epoch", "epoch", "等效语料轮次", "ok",
        "不是“把语料读了几遍”，而是“按 token 预算折合几遍”。在有放回采样下，这两个数不是一回事。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>数据侧读数：离“过一遍语料”还有多远，用来判断“加数据 / 加步数”哪个更划算。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>step·32768 / train_tokens</code>（train.py:950），<code>train_tokens = 6,367,743,703</code>。预期：线性，0 → 1.0（跑到 max_steps 时）。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>0 → 0.4899@95.2k，即不到半轮。但训练窗口是<strong>有放回</strong>随机采样（train.py:449），所以 0.49 轮并不等于“看过 49% 的语料”：按生日问题，覆盖比例约 <code>1−e^-0.49 ≈ 38.7%</code>。剩下 61% 的语料这次 run 完全没见过。</p>"
             "<p>这正是“跑满一轮”还有意义的理由之一：末尾 50% 的预算会覆盖大量新文本，而不是重复看同样的东西。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：线性、与 tokens 同构。异常：超过 1.0 还在跑（配置里 <code>epochs=1.0</code> 与 <code>max_steps</code> 不一致）；曲线出现台阶（train_tokens 被改写）。</p>"
             "<p>机制提醒：<strong>重复度</strong>是这条线唯一真正重要的东西。有放回采样下，同一段文本在 0.49 轮里被抽中多次的概率不低；如果某段文本重复率异常高（数据清洗问题），loss 会“看起来很好”而 val 不动——本例没有这个现象（val 同步下降）。</p>"),
        ]))

    # 18 vram_gb
    svg = L("vram_gb", ylabel="GB（设备级）", color="#7a4b8f")
    out.append(K.card(
        "c-vram", "vram_gb", "设备级显存占用", "ok",
        "整张卡的占用，含其它进程。它主要被 PyTorch 的缓存池占据，不是“模型真的需要这么多”。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>设备（GPU）级读数，回答“这张卡还剩多少给别人”和“batch 能不能再大”。它不是模型的属性，是<strong>进程 + 分配器 + 其它进程</strong>的合成。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>(total − free)/1e9</code>，用 <code>torch.cuda.mem_get_info()</code> 取（train.py:916–917），每 ≥5 秒采样一次。所谓“设备级”就是 <code>nvidia-smi</code> 看到的数，包含别的进程。</p>"
             "<p>预期：启动后快速到平台，之后只在 compile/eval 时出现小台阶；随 batch 线性。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常。</strong>26.12@100 → 27.04@95.2k，最大 27.10@7.8k；台阶出现在 7.8k–8.2k（+0.9 GB），之后完全平坦。</p>"
             "<p>反推总量：26.117 / 0.774725 ＝ <strong>33.71 GB</strong>（5090 级别的卡，可用约 33.7 GB）。所以这条线现在的含义是：<strong>整卡 80% 被本进程的缓存池占着</strong>。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：平台 + 小台阶，因为 PyTorch 的 caching allocator 只增不减。异常：持续爬升（泄漏：图未释放、逐层 norm 未 detach、eval 没 no_grad）；周期性上下（<code>empty_cache()</code> 被反复调用）；与 <code>vram_live</code> 同幅上升（真的多用了，不是缓存）。</p>"
             "<p>判断“能不能加 batch”必须同时看三条：<code>vram_peak</code>（真实需求）、<code>vram_live</code>（稳态占用）、<code>vram_reserved</code>（缓存池）。只看 <code>vram_gb</code> 会得出错误结论——见后面三张图。</p>"),
        ]))

    # 19 vram_frac
    svg = L("vram_frac", ylabel="占用比例", color="#a3342b")
    out.append(K.card(
        "c-vramfrac", "vram_frac", "显存占用比例", "watch",
        "决定“batch 48 放不放得下”的那个数。现在 80%，但其中只有 15% 是真正活着的张量。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>把 <code>vram_gb</code> 除以卡的总量，得到与硬件无关的百分比，用来做<strong>容量决策</strong>（加 batch、加长度、加并行）。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>vram_gb / vtotal</code>（train.py:952），<code>vtotal</code> 来自 <code>get_device_properties(0).total_memory</code>。预期：与 <code>vram_gb</code> 完全同构，只是纵轴换单位。</p>"),
            ("③ 图上是否正常",
             "<p><strong>数值正常，但不能直接拿它推 batch。</strong>77.5%→80.2%，峰值 80.4%@7.8k。80% 是常见的“安全线附近”，但这条线的 80% 里：稳态活跃张量只有 5.0 GB（14.8%），缓存池 26.4 GB，其中约 20 GB 是<strong>空闲块</strong>。</p>"
             "<p>用激活峰值反推：<code>(25.16 − 5.01) / 32 ≈ 0.63 GB/batch</code>。batch 48 需要 <code>5.01 + 48×0.63 ≈ 35.2 GB &gt; 33.7 GB</code> ⇒ <strong>放不下</strong>；batch 40 约 30.2 GB（90%）⇒ 风险偏高。结论：<strong>batch 32 + checkpoint selective 是这张卡的合理上限</strong>。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：平台略高于 live 与 reserved 的差，因为分配器留了余量。异常：接近 100% 且 <code>tok_per_s</code> 抖动（allocator 在反复 cudaMalloc/cudaFree，会同步设备）；OOM 前的典型征兆是 <code>vram_reserved</code> 已经顶到 <code>vram_gb</code> 而 <code>live</code> 还在涨。</p>"
             "<p>机制：决定“能不能加 batch”的不是当前占用，而是<strong>激活峰值随 batch 的斜率</strong>。这个斜率在本 run 里可以从 <code>vram_peak − vram_live</code> 估出来，比看比例可靠。</p>"),
        ]))

    # 20 vram_live
    svg = L("vram_live", ylabel="GB（allocated）", color="#1d6b45")
    out.append(K.card(
        "c-vramlive", "vram_live", "本进程活跃张量", "watch",
        "参数 + 梯度 + 优化器状态 + 当前工作区。它恒等于 5.0059 GB —— 这个“太整齐”本身就是信息。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>PyTorch 分配器口径的“真正在用”：<code>memory_allocated()</code>。它回答“抛开缓存，这个 run 需要多少显存”。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>torch.cuda.memory_allocated()/1e9</code>（train.py:918），在日志边界采样。理论值可以对出来：bf16 权重 0.65 GB + bf16 梯度 0.65 GB + AdamW 的 fp32 一阶/二阶矩 2.61 GB ≈ 3.9 GB，再加 logits/工作区约 1 GB ⇒ <strong>5.0 GB</strong>，与读数吻合。</p>"),
            ("③ 图上是否正常",
             "<p><strong>值是对的，但曲线没有信息量。</strong>500 个点全部等于 5.005904896，连浮点尾数都不变。原因是采样点永远落在同一个相位（<code>opt.step()</code> 之后、<code>zero_grad</code> 之后、下一次 forward 之前），此时只剩参数+状态+工作区，必然恒定。</p>"
             "<p>⇒ 它无法反映“峰值需求”。想知道 batch 上限，得看 <code>vram_peak</code>，或者把采样点挪到 forward 之后。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：稳态恒定（这是应为的）。异常：<strong>随 step 缓慢上升</strong>⇒ 泄漏（最常见是逐层 norm 没有 detach、或 eval 漏了 <code>no_grad</code>）；<strong>在 eval 点出现台阶</strong>⇒ 采样/保存的张量没释放。</p>"
             "<p>建议：把 <code>vram_live</code> 的采样挪到 <code>loss.backward()</code> 之前，才能同时看到“稳态”和“峰值”；现在这条线只能用来确认“没有泄漏”，不能用来做容量规划。</p>"),
        ]))

    # 21 vram_reserved
    svg = L("vram_reserved", ylabel="GB（reserved）", color="#a8690f")
    out.append(K.card(
        "c-vramresv", "vram_reserved", "分配器缓存池", "watch",
        "25.4 → 26.4 GB 的“预留但不一定在用”。它比 live 高 20 GB，这是本 run 显存看起来吃满的直接原因。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p>caching allocator 的池子大小（<code>memory_reserved()</code>）。它决定了“下次需要大块时会不会要新 malloc”，也决定了设备级占用。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p><code>torch.cuda.memory_reserved()/1e9</code>（train.py:919）。预期：≈ 历史峰值 + 碎片，单调不减（除非调 <code>empty_cache</code>）。</p>"),
            ("③ 图上是否正常",
             "<p><strong>正常，但暴露了一个 20 GB 的空转。</strong>25.447@100 → 26.370@95.2k，峰 26.433@7.8k；与 <code>vram_live</code>（5.01）相差约 <strong>21 GB</strong>。也就是说：卡上 80% 的占用里，有 60% 是<strong>空闲的缓存块</strong>。</p>"
             "<p>前 2,000 步它还在 25.4 / 26.4 之间来回跳两次（compile 每次 graph capture 都要一遍池子），8k 之后完全稳定，只剩一次 26.43 的抬升。这些块来自 compile/autotune 与首次 forward 的大块申请（见 <code>vram_peak</code>），之后被保留复用。代码在每次 eval 后调了 <code>empty_cache()</code>（train.py:942），但训练窗口会立刻把它们重新要回来，所以净效果为零。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：单调、略高于峰值。异常：明显高于峰值（碎片化：大量小块无法合并，常见于变长序列——本例 block 固定，所以风险低）；在 <code>empty_cache</code> 之后不回落（有张量被外部引用持有，典型是 Python 侧保留了 graph）。</p>"
             "<p>实操含义：如果目的是“腾出显存给别人”，<code>empty_cache()</code> 只在两个窗口之间有效；如果目的是“让 batch 48 跑起来”，光靠清缓存没用，必须改 checkpoint 策略或减小 block。</p>"),
        ]))

    # 22 vram_peak
    svg = L("vram_peak", ylabel="GB（max allocated）", color="#4a6fa5")
    out.append(K.card(
        "c-vrampeak", "vram_peak", "峰值活跃显存", "watch",
        "从第 100 步起就恒为 25.16 GB——说明峰值发生在训练开始<em>之前</em>，它描述的是启动开销，不是稳态训练。",
        svg,
        [
            ("① 归谁 · 核心作用",
             "<p><code>max_memory_allocated()</code>：进程启动以来的最高活跃分配。它是“这个 run 至少要多少显存”的<strong>唯一</strong>正确读数，也是 batch 上限的判据。</p>"),
            ("② 怎么算 · 预期怎么走",
             "<p>（train.py:920）。预期：前几步随体积分/优化器状态建立而快速抬升，之后随激活（forward 中间张量）到达平台，并且<strong>单调不减</strong>。</p>"),
            ("③ 图上是否正常",
             "<p><strong>形态正常，含义被误读的风险很高。</strong>它在第一个采样点（step 100）就已是 25.160736256，此后 500 个点<strong>一个数都没变</strong>。说明峰值由“启动阶段”的一次性分配决定：<code>torch.compile(mode=&#39;default&#39;)</code> 的 autotune + 首次 forward/backward 的激活峰值。</p>"
             "<p>关键换算：激活峰值 ≈ 25.16 − 5.01 ＝ <strong>20.15 GB / 32 batch ≈ 0.63 GB/batch</strong>。这是 batch 上限的唯一硬约束，也是“vram_frac 80% 但 live 只有 15%”的原因。</p>"),
            ("④ 正常与异常的机制",
             "<p>正常：早期一次抬升后恒定。异常：随 step 继续抬升（序列变长、或缓存了不该缓存的东西）；在 eval 点跳升（评估用了 graph）；比 <code>vram_reserved</code> 还大（不可能，说明读数口径被改了）。</p>"
             "<p>这次要记住的教训是<strong>指标口径</strong>：<code>vram_peak</code> 衡量的是一次性的启动峰值，<code>vram_live</code> 衡量的是稳态占用，<code>vram_gb</code> 衡量的是含缓存的设备占用。三张图放在一起才回答得了“还能不能加 batch”，任何一张单独看都会误导。</p>"),
        ]))

    return "\n".join(out)

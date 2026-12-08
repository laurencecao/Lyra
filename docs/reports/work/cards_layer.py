# -*- coding: utf-8 -*-
"""Section 3: per-tensor / per-layer analysis."""
import json, math, statistics as st
import charts, common as K

LA = json.load(open(__file__.rsplit("/", 1)[0] + "/layers.json"))
GRAD, WGHT = LA["grad"], LA["weight"]
SIZES = {"attn.qkv": 3 * 1024 * 1024, "attn.proj": 1024 * 1024, "attn.q_norm": 64,
         "attn.k_norm": 64, "mlp.w1": 1024 * 2816, "mlp.w2": 1024 * 2816,
         "mlp.w3": 2816 * 1024, "ln1": 1024, "ln2": 1024}
ORDER = ["attn.qkv", "attn.proj", "attn.q_norm", "attn.k_norm", "mlp.w1", "mlp.w2", "mlp.w3", "ln1", "ln2"]
TENSOR_CN = {
    "attn.qkv": "注意力 Q/K/V 合并投影（1024→3072）",
    "attn.proj": "注意力输出投影（1024→1024）",
    "attn.q_norm": "Q 的 RMSNorm 增益（64 维，每头一份）",
    "attn.k_norm": "K 的 RMSNorm 增益（64 维，每头一份）",
    "mlp.w1": "SwiGLU 门控矩阵 w1（1024→2816）",
    "mlp.w2": "SwiGLU 上投影 w2（1024→2816）",
    "mlp.w3": "SwiGLU 下投影 w3（2816→1024）",
    "ln1": "注意力前 RMSNorm 增益（1024 维）",
    "ln2": "MLP 前 RMSNorm 增益（1024 维）",
}
TYPE_NOTE = {
    "attn.qkv": "中段最陡（b9–b13 是峰值），两端明显更小，是一条“驼峰”。这是最常见的形状：中层负责语义组合、需要最多的 Q/K/V 更新；首末层分别贴着词表与输出，更新量小。b0 的 0.0066 是整个驼峰的最低点，与它注意力被压掉（见 3.5）一致。",
    "attn.proj": "与 qkv 几乎同形（深度相关 −0.31），峰值提前到 b8、幅度更小。proj 直接写回残差，梯度天然比 qkv 略大；峰值比 qkv 早 2–3 层，说明“写回残差”的动作更靠前。",
    "attn.q_norm": "只有 64 维，绝对值小、噪声大。b1（4.2×）与 b9（3.4×）两个尖峰很显眼——b1 的异常与“b1.ln1 仍在下坠”是同一件事：QK 增益在替被压掉的注意力做重新标定。其余层平坦，说明 QK-Norm 整体没有被强烈需要。",
    "attn.k_norm": "与 q_norm 逐层重合，因为 Q 与 K 在同一个 SDPA 里对称出现。任何 q/k 不同步（只有一边尖）才是异常信号——本例没有，说明 QK-Norm 在对称工作。",
    "mlp.w1": "随深度单调上升（相关 +0.80），b23 最大 0.0312。机制清楚：残差流越深、特征越抽象，MLP 承担的变换越重；深层单层贡献被 <code>resid_scale</code> 压小后，梯度反而更大以补偿。这是健康的方向。",
    "mlp.w2": "同样随深度上升（+0.65），b23 达 0.0387，是 24 层里第二高的非 ln 张量。w1 与 w2 同步说明门控与上投影在成对工作；若只有 w1 涨而 w2 不涨，才是 SwiGLU 内部失衡。",
    "mlp.w3": "其余 23 层挤在 0.015–0.035 的窄带里，<b>b8 单独 0.1003（4.71×）</b>。这是全表最扎眼的一个点：一个中层 block 的下投影梯度是同类的 4–5 倍，且从 9k 到 92.8k 一直在涨（不是尖峰）。机制见 3.5。",
    "ln1": "<b>b0 的 0.0216 是 12.9× 中位</b>，其余层落在 0.001–0.006。注意方向：b0 的 ln1 权重已经坍缩到 0.019 RMS，梯度却是最大——参数接近 0 而梯度很大，是“未定型参数”的典型特征，AdamW 会持续推动它。",
    "ln2": "整体最小（中位 0.0018），只有 b23 偏大到 0.0064（3.6×）。ln2 是 MLP 前的增益，深层偏大与 w1/w2 的深度上升是同一趋势的三个面。b0 的 0.0033 反而偏小，再次说明 block 0 被压的是注意力、不是 MLP。",
}


def vals(kind, t):
    d = GRAD if kind == "grad" else WGHT
    return [d[t][str(i)]["last"] for i in range(24)]


def stat(kind, t):
    v = vals(kind, t)
    med = st.median(v)
    pk = max(range(24), key=lambda i: v[i])
    return dict(v=v, med=med, peak=pk, pv=v[pk], b0=v[0], b23=v[-1],
                maxr=max(v) / med, size=SIZES[t], rms=max(v) / math.sqrt(SIZES[t]))


def corr(v):
    xs = list(range(24)); mx = st.mean(xs); my = st.mean(v)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, v))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in v))
    return num / den


def mini(cid, name, en, svg, verdict, body):
    return '''<article class="mini" id="%s">
  <h4><code>%s</code><span>%s</span></h4>
  %s
  <p class="verdict">%s</p>
  <div class="mini-body">%s</div>
</article>''' % (cid, name, en, svg, verdict, body)


def heat(kind, caption):
    d = GRAD if kind == "grad" else WGHT
    heads = "".join("<th>%s</th>" % t.replace("attn.", "").replace("mlp.", "") for t in ORDER)
    rows = []
    for i in range(24):
        tds = []
        for t in ORDER:
            v = d[t][str(i)]["last"]
            med = st.median(vals(kind, t))
            r = v / med
            if r > 3:
                bg, fg = "#f6ddd6", "#8f2f22"
            elif r > 1.6:
                bg, fg = "#fbebd6", "#8a5a10"
            elif r < 0.5:
                bg, fg = "#e2eef0", "#0d5b58"
            else:
                bg, fg = "transparent", "inherit"
            tds.append('<td style="background:%s;color:%s" title="%s b%d = %.5g（%.2f× 同类中位）">%.4g</td>'
                       % (bg, fg, t, i, v, r, v))
        rows.append('<tr><th class="lay">b%d</th>' % i + "".join(tds) + "</tr>")
    return ('<div class="tablewrap"><table class="tbl heat"><caption>%s</caption>'
            '<thead><tr><th></th>%s</tr></thead><tbody>%s</tbody></table></div>'
            % (caption, heads, "".join(rows)))


def build():
    out = []

    # ---------- 3.1 ----------
    out.append('<h3 class="sub" id="layer-b0">3.1 唯一有完整曲线的 8 条：block 0 逐张量</h3>')
    out.append('''<p class="lead2">Comet 只导出了 <code>b0</code> 的 8 条完整序列（其余 430 条只有 last / min / max 三个数）。这 8 条因此是“看动态”的唯一窗口：它们能区分一个张量是<em>一开始就大</em>、<em>中途长起来</em>，还是<em>逐渐熄火</em>。</p>''')
    notes = {
        "attn.qkv": ("ok", "<b>归属</b>：注意力把残差流投影成 Q/K/V 的那一个矩阵（1024×3072，3.15M 参数），是 block 0 里最大的张量。<b>动态</b>：0.196@200 → 0.0047@25% → 0.0058@95.4k，早期掉 34 倍后完全走平，峰值 0.270@400 属于 warmup 瞬态。<b>判读</b>：正常。它和 b0.ln1 增益坍缩（0.019 RMS）是一件事的两面——输入被压到近零，梯度自然小。"),
        "attn.proj": ("ok", "<b>归属</b>：注意力输出投影（1024×1024）。<b>动态</b>：0.197@200 → 0.0067@95.4k，轨迹与 qkv 几乎重合（共享同一条输入路径）。<b>判读</b>：正常；末值略高于 qkv，因为它直接接残差。"),
        "attn.q_norm": ("ok", "<b>归属</b>：每个注意力头一份的 64 维 RMSNorm 增益，用来压住 attention logits。<b>动态</b>：0.0020@200 → 0.00014@95.4k，峰值 0.0069@4,600。<b>判读</b>：正常。<b>它是最好的“口径陷阱”教材</b>：L2 只有 0.00025，看着比 <code>mlp.w1</code> 的 0.014 小 56 倍，换成 RMS 只小 3.9 倍（64 个元素 vs 2.9M 个）。"),
        "attn.k_norm": ("ok", "<b>归属</b>：K 侧同款 64 维增益。<b>动态</b>：与 q_norm 逐点重合（0.0020 → 0.00014），因为两者在同一个 SDPA 里对称出现。<b>判读</b>：正常；同步说明 QK-Norm 没有单侧失衡。"),
        "ln1": ("watch", "<b>归属</b>：block 0 注意力之前的 RMSNorm 增益——它决定“喂给 block 0 注意力的信号有多强”。<b>动态</b>：0.0044@200 起步，一路<em>上升</em>到 0.021@50%（峰 0.049@32.2k），末点 0.0158，是同类 24 层的 <b>12.9 倍</b>。<b>判读</b>：<b>注意</b>。它的权重范数从初始 31.8 崩到 0.54（RMS 0.019），梯度却最大——参数接近 0、梯度仍然很大。"),
        "ln2": ("ok", "<b>归属</b>：block 0 MLP 之前的 RMSNorm 增益。<b>动态</b>：0.0048 → 0.0038，全程平稳，峰值仅 0.0087@400。<b>判读</b>：正常。它和 ln1 的分化很关键：<b>block 0 被压掉的是注意力支路，不是 MLP 支路</b>。"),
        "mlp.w1": ("ok", "<b>归属</b>：SwiGLU 的门控矩阵（1024→2816）。<b>动态</b>：0.150@200 → 0.0141@95.4k，与注意力同款“早期掉 10 倍然后走平”。<b>判读</b>：正常；w1 与 w2 几乎重合，说明门控与上投影被同等强度地使用。"),
        "mlp.w2": ("ok", "<b>归属</b>：SwiGLU 的上投影（1024→2816），与 w1 一起构成 <code>silu(w1x)·w2x</code>。<b>动态</b>：0.158@200 → 0.0143@95.4k。<b>判读</b>：正常；末值略高于 w1（0.0143 vs 0.0141），在噪声内。"),
    }
    minis = []
    for t in ORDER:
        if t not in notes:
            continue
        c = K.LAYER_CURVES["grad_norm_by_layer_b0." + t]
        svg = charts.line_chart(c["x"], c["y"], w=430, h=152, ylabel="L2", xlabel="step")
        stt, body = notes[t]
        minis.append(mini("lb-" + t.replace(".", "-"), "b0." + t, "逐层梯度 L2", svg,
                          {"ok": "正常", "watch": "注意"}[stt], body))
    out.append('<div class="minigrid">' + "".join(minis) + "</div>")

    # ---------- 3.2 ----------
    out.append('<h3 class="sub" id="layer-type">3.2 九类张量的层剖面：24 层并排</h3>')
    out.append('''<p class="lead2">Comet 会把 <code>grad_norm_by_layer</code> 前缀下的所有序列叠成一张图（9 类 × 24 层 = 216 条）。下面拆成 9 张剖面：横轴是层号，纵轴是该层该类张量在 95.4k 时的梯度 L2，<span style="color:#a8690f">橙色虚线</span>是同类中位数，<span class="swatch bad"></span>标出 ≥1.8× 中位数的层。</p>''')
    out.append('''<p class="lead2"><b>同一类型的 24 条线可比</b>（形状完全相同），跨类型必须换成 RMS——<code>attn.q_norm</code> 只有 64 个元素、<code>mlp.w1</code> 有 2.88M 个，L2 相差 56 倍而 RMS 只差 3.9 倍。<b>异常判据</b>：某层 &gt;2× 中位且<em>持续</em>（不是单点）⇒ 该层在承担不成比例的更新；&lt;0.3× 中位 ⇒ 该层近乎停机。下面每张卡只写“剖面形状 + 这一形状在说什么”，通用规则不重复。</p>''')
    cards = []
    for t in ORDER:
        s = stat("grad", t)
        v = s["v"]
        hi = [i for i in range(24) if v[i] / s["med"] > 1.8]
        svg = charts.bar_chart([f"b{i}" for i in range(24)], v, hi=set(hi), ref=s["med"],
                               ylabel=t.replace("attn.", "").replace("mlp.", ""), w=430, h=178)
        tag = "关注" if s["maxr"] > 1.8 else "正常"
        cards.append(mini(
            "lg-" + t.replace(".", "-"), t, TENSOR_CN[t], svg,
            "峰值 b%d %.4g（%.1f× 中位）　· %s" % (s["peak"], s["pv"], s["maxr"], tag),
            '<p><b>剖面</b>：b0 %.4g → b%d %.4g → b23 %.4g；深度相关 %+.2f，同类中位 %.4g，峰值 RMS %.2e。</p>'
            '<p><b>判读</b>：%s</p>' % (v[0], s["peak"], s["pv"], v[-1], corr(v), s["med"], s["rms"], TYPE_NOTE[t])))
    out.append('<div class="minigrid">' + "".join(cards) + "</div>")

    # ---------- 3.3 ----------
    out.append('<h3 class="sub" id="layer-table">3.3 216 条梯度序列逐个读数</h3>')
    out.append('''<p class="lead2">下表把 216 条 <code>grad_norm_by_layer_bN.&lt;tensor&gt;</code> 全部列出，每格是该层该类张量在最后记录点的梯度 L2；底色按“相对同类中位数”着色——<span class="swatch watch"></span>≥1.6×，<span class="swatch bad"></span>≥3×，<span class="swatch ok"></span>≤0.5×。悬停可见精确值与倍数。</p>''')
    out.append(heat("grad", "梯度 L2（裁剪前，最后记录点）"))

    # ---------- 3.4 ----------
    out.append('<h3 class="sub" id="layer-wnorm">3.4 216 条权重范数：参数自己长成什么样</h3>')
    out.append('''<p class="lead2">权重范数是“参数被推到哪”的地图，和梯度范数是两件事：梯度说“往哪走多快”，权重说“走到哪了”。同色规则同上。这张表里能直接看出 <code>ln1</code> 的深度斜坡（b0→b16 从 0.6 涨到 52.3）与 <code>wte</code> 之外所有矩阵的均匀性。</p>''')
    out.append(heat("weight", "权重 L2（评估点 93,000）"))

    # ---------- 3.5 ----------
    out.append('<h3 class="sub" id="layer-outlier">3.5 三处结构性离群：它们各自在说什么</h3>')
    w_ln1 = [WGHT["ln1"][str(i)]["last"] for i in range(24)]
    g_w3 = [GRAD["mlp.w3"][str(i)]["last"] for i in range(24)]
    svg1 = charts.bar_chart([f"b{i}" for i in range(24)], w_ln1, hi={0}, w=430, h=180, ylabel="ln1 权重 L2")
    svg2 = charts.bar_chart([f"b{i}" for i in range(24)], g_w3, hi={8}, w=430, h=180, ylabel="w3 梯度 L2")
    out.append('<div class="minigrid">' + mini(
        "lo-ln1", "ln1 权重范数", "RMSNorm 增益的深度剖面", svg1,
        "b0 = 0.606（RMS 0.019），b16 = 52.3（RMS 1.63）",
        '''<p><b>形状</b>：从 b0 的 0.019 单调爬到 b16 的 1.63（初始化是 1.0），再回落到 b23 的 0.64。b0 与 b1（0.173）之间差了 9 倍——这不是平滑斜坡，是<strong>b0 被单独压掉</strong>。</p>
<p><b>机制</b>：RMSNorm 输出恒为 RMS≈1，所以增益就是这一层的“音量旋钮”。b0 的旋钮拧到 0.019，意味着 block 0 的注意力输入被缩到初始的 1/50，输出再乘 <code>resid_scale=1/√24≈0.204</code>——实际贡献约 0.4%，<strong>等于停机</strong>。而 block 0 的 MLP 支路（ln2 = 0.36 RMS）仍在工作。</p>
<p><b>为什么合理</b>：残差网络里“第一层注意力”常常是冗余的（它拿到的只是 embedding 之和），优化器选择把它关掉、把容量让给后面的层。代价是 3.15M(qkv)+1.05M(proj) 参数基本白养，约占 1.3%。</p>''') + mini(
        "lo-w3", "b8.mlp.w3 梯度", "单一层的持续偏大", svg2,
        "0.1003 = 4.71× 同类中位，且从 0.015（@9k）一路涨到峰值 0.115（@92.8k）",
        '''<p><b>形状</b>：其余 23 层的 w3 梯度都在 0.015–0.035，b8 单独在 0.10 附近，且<strong>全程在涨</strong>（最小值在 9k，最大值在 92.8k）——不是单点尖峰。</p>
<p><b>机制</b>：w3 是 SwiGLU 的下投影，梯度 ∝ 上层 δ × <code>silu(w1x)·w2x</code>。某一层持续偏大，通常意味着<strong>这一层的输出激活尺度偏大</strong>（该层 MLP 被赋予更重的任务），或该层的残差分支在补偿别处的欠拟合。</p>
<p><b>要不要处理</b>：它单独占全局平方和的 5.5%（wte 占 65.6%），尚不构成数值风险；但它是“layer-wise 不均衡”的唯一强信号。若下一次看到它继续涨而 val 走平，优先怀疑这一层在记忆而不是泛化。</p>''') + "</div>")

    out.append('''<article class="card" id="lo-wte">
  <header class="chead"><div><h3><code>wte</code> <span class="en">共享的词嵌入 / 输出头</span></h3>
  <p class="lead">它是全局梯度的主要来源（65.6%），也是唯一一个“权重范数先涨后跌”的部件。</p></div><span class="chip watch">注意</span></header>
  <div class="readout">
    <div><span>梯度 L2</span><b>0.3451</b><i>占全局平方和 65.6%</i></div>
    <div><span>权重 L2</span><b>146.8</b><i>峰值 177.2 @19.5k</i></div>
    <div><span>初始化</span><b>≈82.0</b><i>0.02×√16.78M</i></div>
    <div><span>参数</span><b>16.78M</b><i>与 lm_head 共享</i></div>
    <div><span>ln_f 增益</span><b>60.97</b><i>从 32.9 涨到 61.0</i></div>
  </div>
  <div class="qa">
    <section><h4>① 它为什么一个人占掉三分之二的梯度</h4>
    <p>权重共享意味着 <code>wte</code> 同时收到两路梯度：输入侧（每个 token 的 embedding 被查一次）与输出侧（16,384 路的 softmax 反传，每个位置都要对全词表产生梯度）。输出侧的梯度范数天然随 <code>√V</code> 增长，所以它压过所有 3M 级的 block 矩阵。这不是异常，是<strong>共享词表的固有代价</strong>。</p></section>
    <section><h4>② 权重范数“先涨后跌”说明什么</h4>
    <p>82（初始化）→ 177（@19.5k）→ 147（@93k）。上涨段是正常的“embedding 变大以容纳语义”；下降段是 <strong>weight decay 0.1 在起作用</strong>——<code>decay_groups</code>（train.py:531–535）对 <code>dim≥2</code> 的矩阵全部施加衰减，<code>wte</code> 也在内。19.5k 之后，梯度提供的“增长”已经抵不过衰减带来的“收缩”。</p></section>
    <section><h4>③ 谁在补偿它</h4>
    <p><code>ln_f</code> 的增益从 32.9 涨到 61.0（1.85 倍），正好抵消 embedding 缩小带来的激活幅度下降。<strong>这是 AdamW 下的典型“拔河”</strong>：被衰减的矩阵缩，不受衰减的 1 维增益长。净效果是激活尺度稳定（所以 loss 没受影响），但参数预算被浪费了一部分。</p></section>
    <section><h4>④ 正常与异常 · 该不该改</h4>
    <p>正常：embedding 在 0.5–2× 初始范数内波动。异常：单调缩到接近 0（decay 过强或 lr 太小，模型在“放弃”词表）。本例属于良性区间。</p>
    <p>如果要改，标准做法是<strong>把 embedding 从 decay 组里拿出来</strong>（或把它的 wd 减到 0.01）：让它自己决定尺度，而不是被 ln_f 补偿。这是一次 A/B 就能验证的改动，代价极低。</p></section>
  </div>
</article>''')

    return "\n".join(out)

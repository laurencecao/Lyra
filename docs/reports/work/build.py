# -*- coding: utf-8 -*-
"""Assemble the Lyra training-curve report (single self-contained HTML)."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import charts, common as K
import cards_core, cards_ops, cards_layer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/Users/laurence/working/projects/Lyra/docs/reports/lyra-training-curves-20261207.html"

CSS = """
:root{
 --ink:#15212b; --body:#2c3a45; --muted:#63727e; --faint:#8b979f;
 --line:#e1e7e3; --line2:#eef2ef; --bg:#f5f6f3; --card:#ffffff; --soft:#f8faf8;
 --accent:#0f6d6a; --accent2:#0b5b58; --ok:#1d6b45; --watch:#a8690f; --bad:#a3342b;
 --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:24px}
body{margin:0;background:var(--bg);color:var(--body);
 font:16px/1.85 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
 -webkit-font-smoothing:antialiased}
a{color:var(--accent2);text-decoration:none;border-bottom:1px solid rgba(15,109,106,.25)}
a:hover{border-bottom-color:var(--accent)}
code{font-family:var(--mono);font-size:.88em;background:#eef3f1;color:#20423e;padding:1px 5px;border-radius:4px}
.shell{display:grid;grid-template-columns:236px minmax(0,1fr);max-width:1400px;margin:0 auto}
aside{position:sticky;top:0;align-self:start;height:100vh;overflow:auto;padding:30px 16px 40px;
 border-right:1px solid var(--line);font-size:13px;line-height:1.6}
aside .brand{font:700 13px/1.4 var(--mono);letter-spacing:.14em;color:var(--accent);margin-bottom:4px}
aside .sub{font-size:11.5px;color:var(--faint);margin-bottom:22px}
aside nav a{display:block;padding:4px 8px;border-radius:5px;color:var(--muted);border:0}
aside nav a:hover{background:#eaeff0;color:var(--ink)}
aside nav .grp{margin:16px 0 4px;font-size:11px;letter-spacing:.1em;color:var(--faint);font-weight:700}
aside nav a.on{background:#e6efed;color:var(--accent2);font-weight:600}
main{padding:0 54px 140px;max-width:1000px}
.hero{padding:64px 0 26px}
.eyebrow{font:700 11.5px/1.4 var(--mono);letter-spacing:.16em;color:var(--accent);margin-bottom:14px}
h1{font-size:42px;line-height:1.18;letter-spacing:-1px;margin:0 0 18px;color:var(--ink);font-weight:800}
.subtitle{font-size:18px;line-height:1.8;color:#42525e;max-width:760px;margin:0}
.heroline{display:flex;flex-wrap:wrap;gap:8px;margin-top:26px;font:12px/1 var(--mono);color:var(--muted)}
.heroline span{border:1px solid var(--line);background:#fff;padding:7px 10px;border-radius:4px}
h2{font-size:26px;line-height:1.35;margin:0 0 6px;color:var(--ink);letter-spacing:-.4px;font-weight:750}
h3.sub{font-size:19px;margin:34px 0 6px;color:var(--ink);font-weight:700}
h4{font-size:14.5px;margin:0 0 6px;color:var(--ink)}
section.sec{padding-top:52px;border-top:1px solid var(--line);margin-top:52px}
section.sec:first-of-type{border-top:0;margin-top:34px;padding-top:0}
.secno{font:700 12px/1 var(--mono);color:var(--accent);letter-spacing:.14em;margin-bottom:10px}
.lead{font-size:16.5px;color:#42525e;max-width:800px}
.lead2{font-size:15px;color:#4d5d69;max-width:820px;margin:6px 0 16px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border:1px solid var(--line);margin:30px 0 8px}
.kpis>div{background:#fff;padding:18px 20px}
.kpis b{display:block;font:700 24px/1.35 var(--mono);color:var(--accent2);letter-spacing:-.5px}
.kpis span{font-size:12px;color:var(--muted)}
.kpis i{display:block;font-style:normal;font-size:11.5px;color:var(--faint);margin-top:2px}
.findings{display:grid;gap:12px;margin:24px 0}
.finding{background:#fff;border:1px solid var(--line);border-left:3px solid var(--accent);padding:16px 20px}
.finding.watch{border-left-color:var(--watch)}
.finding.bad{border-left-color:var(--bad)}
.finding p{margin:4px 0 0;font-size:14.6px;color:#42525e}
.finding b{color:var(--ink)}
.note{font-size:13.5px;color:#5d6b76;background:#fbfaf4;border:1px solid #eee6d2;padding:10px 14px;border-radius:6px;margin:10px 0 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:26px 28px 22px;margin:26px 0;
 box-shadow:0 1px 2px rgba(20,40,35,.035)}
.chead{display:flex;justify-content:space-between;align-items:flex-start;gap:20px}
.chead h3{margin:0 0 4px;font-size:20px;line-height:1.4}
.chead h3 .en{font-size:13px;color:var(--muted);font-weight:500;margin-left:6px}
.chead .lead{font-size:14.6px;margin:2px 0 0;color:#4d5d69}
.chip{flex:0 0 auto;font-size:12px;padding:3px 10px;border-radius:20px;border:1px solid;white-space:nowrap;margin-top:2px}
.chip.ok{color:var(--ok);border-color:#bcd9c8;background:#eff7f1}
.chip.watch{color:var(--watch);border-color:#e6d3ad;background:#fdf6e8}
.chip.issue{color:var(--bad);border-color:#e3bdb7;background:#fbeeeb}
.chip.info{color:#3f5b6b;border-color:#cfdde4;background:#f0f5f7}
.readout{display:grid;grid-template-columns:repeat(5,1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:7px;overflow:hidden;margin:16px 0 8px}
.readout div{background:#fbfcfb;padding:9px 12px}
.readout span{display:block;font-size:11px;color:var(--faint);letter-spacing:.04em}
.readout b{display:block;font:600 14.5px/1.5 var(--mono);color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.readout i{font-style:normal;font-size:10.5px;color:var(--faint);font-family:var(--mono)}
figure{margin:10px 0 4px}
.cap{font-size:12.6px;color:var(--muted);margin:10px 0 2px;padding-left:11px;border-left:2px solid #dae6e1;line-height:1.65}
.chart{width:100%;height:auto;display:block;overflow:visible}
.ax{font:10.5px var(--mono);fill:#7f8b93}
.axl{font:11px var(--mono);fill:#61707e}
.last{font:600 11px var(--mono);fill:#0f6d6a}
.qa{margin-top:16px;display:grid;gap:14px}
.qa section{border-left:2px solid #d9e5e1;padding:1px 0 1px 16px}
.qa section:nth-child(3){border-left-color:#cfe0da}
.qa h4{font-size:12.5px;letter-spacing:.03em;color:var(--accent);margin:0 0 4px;font-weight:700}
.qa p{margin:5px 0;font-size:14.8px;line-height:1.85}
.minigrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:16px 0 8px}
.mini{background:#fff;border:1px solid var(--line);border-radius:9px;padding:16px 18px 14px}
.mini h4{margin:0 0 2px;font-size:13.5px;display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.mini h4 code{font-size:12.5px}
.mini h4 span{font-size:11px;color:var(--faint);font-weight:400;text-align:right}
.mini .verdict{font-size:12.5px;color:var(--muted);margin:2px 0 6px;font-family:var(--mono)}
.mini-body p{font-size:13.6px;line-height:1.75;margin:6px 0;color:#3f4e59}
.mini .chart{margin:4px 0}
.tbl{width:100%;border-collapse:collapse;font-size:13.4px;background:#fff}
.tbl th,.tbl td{border-bottom:1px solid var(--line2);padding:7px 9px;text-align:left;vertical-align:top}
.tbl thead th{font-size:11.5px;letter-spacing:.04em;color:var(--muted);font-weight:600;border-bottom:1px solid var(--line);background:#fafbfa}
.tbl caption{caption-side:top;text-align:left;font-size:12px;color:var(--faint);padding-bottom:6px}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:9px;margin:14px 0}
table.heat{font-family:var(--mono);font-size:11.6px;min-width:760px}
table.heat th.lay{color:var(--faint);font-weight:500;width:36px}
table.heat td{text-align:right;padding:4px 7px;border-bottom:1px solid #f2f5f3}
table.heat thead th{text-align:right;padding:6px 7px;font-family:var(--mono);font-size:11px;white-space:nowrap}
.swatch{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px;vertical-align:middle}
.swatch.watch{background:#fbebd6;border:1px solid #e0c79c}
.swatch.bad{background:#f6ddd6;border:1px solid #ddb1a6}
.swatch.ok{background:#e2eef0;border:1px solid #b6cfd2}
.flag{color:var(--bad);font-weight:700}
.mono{font-family:var(--mono)}
blockquote{margin:14px 0;padding:10px 16px;border-left:3px solid #d5e3de;background:#fafcfb;color:#42525e;font-size:14.5px}
ul.tight{margin:8px 0;padding-left:22px}
ul.tight li{margin:5px 0;font-size:14.8px}
footer{margin-top:60px;padding-top:20px;border-top:1px solid var(--line);font-size:12.5px;color:var(--faint)}
@media (max-width:1080px){
 .shell{grid-template-columns:1fr}
 aside{display:none}
 main{padding:0 22px 90px}
 h1{font-size:32px}
 .kpis,.readout{grid-template-columns:repeat(2,1fr)}
 .minigrid{grid-template-columns:1fr}
}
@media print{
 body{background:#fff;font-size:11pt}
 aside{display:none}
 .shell{display:block}
 main{padding:0;max-width:none}
 .card,.mini,.finding{break-inside:avoid;box-shadow:none}
 section.sec{break-before:auto}
}
@media (prefers-color-scheme:dark){
 :root{--ink:#e8eef0;--body:#c3ced4;--muted:#93a2ab;--faint:#7d8b93;--line:#2a363c;--line2:#232e33;
  --bg:#131a1e;--card:#182126;--soft:#1b252a;--accent:#4fb3ac;--accent2:#6ec6c0}
 body{background:var(--bg)}
 .kpis>div,.readout div,.mini,.tbl,.finding{background:var(--card)}
 code{background:#22333a;color:#a8d8d2}
 aside nav a:hover{background:#223136}
 aside nav a.on{background:#1f3033}
 .note{background:#242a22;border-color:#3a4030;color:#c8c3ab}
 .tbl thead th{background:#1c262b}
 table.heat td{border-bottom-color:#20292e}
 blockquote{background:#1b252a}
}
"""


def esc(s):
    return s


def toc():
    groups = [
        ("总览", [("s-verdict", "结论与判定"), ("s-method", "数据与口径")]),
        ("逐图分析 · 22 张", [
            ("g-loss", "损失与泛化（7）"), ("c-loss", "loss 训练损失"),
            ("c-loss-ema", "loss_ema 平滑损失"), ("c-ppl", "ppl 困惑度"),
            ("c-val-loss", "val_loss 验证损失"), ("c-val-ppl", "val_ppl 验证困惑度"),
            ("c-best-val", "best_val 历史最佳"), ("c-val-gap", "val_gap 泛化间隙"),
            ("g-opt", "优化动态（3）"), ("c-grad-norm", "grad_norm 梯度范数"),
            ("c-lr", "lr 学习率"), ("c-lr-frac", "lr_frac 学习率占比"),
            ("g-perf", "吞吐与管线（5）"), ("c-ton", "tok_per_s 平滑吞吐"),
            ("c-toni", "tok_per_s_inst 瞬时吞吐"), ("c-steps", "step_s 每步耗时"),
            ("c-datams", "data_ms 数据等待"), ("c-evalms", "eval_ms 评估耗时"),
            ("g-prog", "进度与预算（2）"), ("c-tokens", "tokens 累计 token"),
            ("c-epoch", "epoch 等效轮次"),
            ("g-vram", "显存（5）"), ("c-vram", "vram_gb 设备占用"),
            ("c-vramfrac", "vram_frac 占用比例"), ("c-vramlive", "vram_live 活跃张量"),
            ("c-vramresv", "vram_reserved 缓存池"), ("c-vrampeak", "vram_peak 峰值"),
        ]),
        ("逐层", [("s-layer", "216 条逐层序列"), ("layer-b0", "3.1 b0 的 8 条曲线"),
                  ("layer-type", "3.2 九类层剖面"), ("layer-table", "3.3 梯度全表"),
                  ("layer-wnorm", "3.4 权重范数"), ("layer-outlier", "3.5 三处离群")]),
        ("核对与行动", [("s-check", "交叉核对（重算）"), ("s-actions", "判断与动作"),
                        ("s-appendix", "附录：配置与口径")]),
    ]
    h = []
    for title, items in groups:
        h.append(f'<div class="grp">{title}</div>')
        for aid, label in items:
            cls = ' class="grpitem"' if not aid.startswith("c-") and not aid.startswith("layer") else ""
            h.append(f'<a href="#{aid}">{label}</a>')
    return "".join(h)


def hero():
    return f'''
<header class="hero">
  <div class="eyebrow">LYRA · 326M · RUN a32d85842</div>
  <h1>训练曲线逐图分析：<br>哪条线在讲模型的哪一部分</h1>
  <p class="subtitle">22 个 Comet 面板逐个拆开——这个指标归谁、值怎么算、现在是否正常、正常与异常各自长什么样、背后的机制是什么。附 216 条逐层序列的重算与 11 项恒等式核对。</p>
  <div class="heroline">
    <span>项目 laurencecao/lyra</span><span>run a32d85842</span>
    <span>preset medium · 326.16M 参数</span><span>24 层 / 1024 维 / 16 头</span>
    <span>batch 32 × block 1024</span><span>lr 6e-4 → 6e-5 · warmup 2000</span>
    <span>配置快照 step 93,959（48.3%）</span><span>曲线到 95,300（49.0%）</span><span>val 2.5801 · ppl 13.20</span>
  </div>
</header>'''


def verdict():
    return '''
<section class="sec" id="s-verdict">
  <div class="secno">§0 · 结论</div>
  <h2>这次训练是健康的，但它已经到了“性价比拐点”</h2>
  <p class="lead">22 张图里没有一张需要立刻叫停。真正需要动作的是三处：两处可观测性缺陷（读数会骗人），一处参数层面的长期问题（embedding 被权重衰减拖住，靠 ln_f 补偿）。</p>

  <div class="kpis">
    <div><span>验证损失（94.5k）</span><b>2.5801</b><i>ppl 13.20 · 仍在下降</i></div>
    <div><span>已用 token</span><b>3.12B</b><i>预算 6.37B · 48.9%</i></div>
    <div><span>训练吞吐</span><b>63.7k</b><i>tok/s · 0.5146 s/step</i></div>
    <div><span>跑满预计</span><b>27.8h</b><i>当前已 13.6h</i></div>
  </div>

  <div class="findings">
    <div class="finding">
      <b>1 · 曲线全部符合预期，没有一条是真异常。</b>
      <p>loss 三段式衰减、val 与 train 平行、grad_norm 只在 warmup 期越过裁剪阈值一次、吞吐/显存全程平坦、显存零泄漏。判定口径：所有“异常”候选（31 次 val 回升、grad_norm 后期 +37%、b8.mlp.w3 4.71×）都在噪声或机制可解释范围内。</p>
    </div>
    <div class="finding watch">
      <b>2 · 面板读数有两处会骗人（可观测性缺陷，不是训练问题）。</b>
      <p><code>best_val</code> 面板停在 2.5859@93.5k，而 <code>val_loss</code> 已到 2.5801@94k——少的两个点是导出截断，引用“最佳验证损失”时会低估 0.006 nats。<code>vram_peak</code> 从第 100 步起恒为 25.16 GB——它测的是启动峰值，不是稳态需求，用它判断“batch 能不能加”会得出相反结论。</p>
    </div>
    <div class="finding watch">
      <b>3 · block 0 的注意力支路已经被优化器自己关掉了。</b>
      <p><code>b0.ln1</code> 的权重范数从初始 31.8 崩到 0.54（RMS 0.019，即初始化 1.0 的 1/53），而它的梯度是同类 24 层的 12.9 倍。<code>b1.ln1</code> 还在继续缩（31.9 → 5.55，末点仍在创新低）。结论：3.1M 的 qkv + 1.05M 的 proj 基本没在干活，容量利用率打了折扣。</p>
    </div>
    <div class="finding">
      <b>4 · 全局梯度范数其实主要在测词嵌入。</b>
      <p><code>wte</code> 一张张量占全局梯度平方和的 <b>65.6%</b>，24 个 block 合计只有 33.7%。同时 <code>wte</code> 的权重范数从 82（初始化）涨到 177（19.5k）又跌回 147——weight decay 0.1 对 embedding 生效，而 <code>ln_f</code> 的增益从 32.9 涨到 61.0 在替它补偿。这是可测量的一笔“参数预算浪费”。</p>
    </div>
    <div class="finding">
      <b>5 · 剩余一半预算大约还能买 0.08 nats。</b>
      <p>用 20k 以后的 110 个评估点拟合 <code>L=3.1e4·T^-0.53+2.30</code>（rmse 0.0057），外推到 6.37B token 得 2.50。按 lr 积分算，“学习预算”已经花掉 74.6%。⇒ 跑完是合理的（成本低、覆盖新语料），但不要指望大幅跳变；想更快见效应该改配置而不是加步数。</p>
    </div>
  </div>

  <blockquote>一句话：<b>这次 run 可以跑完，不值得中途停；但下一次实验的三个改动点已经很清楚</b>——把 embedding 移出 weight decay、把 b0/b1 的注意力容量收回来（减层或加宽）、把 <code>vram_peak</code>/<code>best_val</code> 的导出与采样口径修对。</blockquote>
</section>'''


def method():
    return '''
<section class="sec" id="s-method">
  <div class="secno">§1 · 数据与口径</div>
  <h2>先交代这份报告的数字从哪来</h2>
  <p class="lead">所有结论都可以被复算。这一节说明三件事：数据是什么、图是怎么重画的、哪些数不能直接比。</p>

  <h3 class="sub">1.1 三个来源，三种粒度</h3>
  <table class="tbl">
    <thead><tr><th>来源</th><th>内容</th><th>粒度</th><th>用途</th></tr></thead>
    <tbody>
      <tr><td><code>lyra_data/*VS step_chart_data.json</code></td><td>22 条曲线的完整 (x, y)</td><td>每个面板 186–502 个点</td><td>重画全部 22 张图、做恒等式核对</td></tr>
      <tr><td><code>metrics.csv</code></td><td>460 条指标的 last / min / max + step</td><td>每条 3 个数</td><td>216 条逐层序列（只有它有）</td></tr>
      <tr><td><code>a32d85842_train.py</code> + <code>hyper_parameters.json</code></td><td>公式、阈值、调度、日志点</td><td>逐行</td><td>把“值”翻译成“怎么算出来的”</td></tr>
    </tbody>
  </table>

  <h3 class="sub">1.2 图是重画的，不是截图</h3>
  <p class="lead2">报告里的每一条曲线都由上面导出的 (x, y) 序列<strong>重新绘制</strong>（内联 SVG）：没有平滑、没有降采样、没有坐标裁剪，因此与 Comet 面板上看到的形状可能有细微差别——Comet 会对密集点做显示降采样，也会应用面板的 smoothing 设置。数值读数是序列原值，未经过任何二次处理。</p>

  <h3 class="sub">1.3 三条必须知道的口径</h3>
  <div class="findings">
    <div class="finding watch">
      <b>① 22 个面板的“最后一步”不一样</b>
      <p>loss 止于 94,800、tokens/epoch 止于 95,200、val_loss 止于 94,500、best_val 止于 93,500、vram 止于 95,300。它们不是同一次拉取的快照。⇒ 任何跨面板的“同一 step 对比”都必须先对齐步号，不能默认末点相同。本报告在需要对齐的地方都做了最近点匹配，并在图注里注明。</p>
    </div>
    <div class="finding watch">
      <b>② CSV 与曲线的时间戳不一致</b>
      <p><code>metrics.csv</code> 里绝大多数指标的 <code>LAST_TIME</code> 是 03:58:34Z、<code>LAST_STEP=93,400</code>；而 val 系列是 03:55:11Z、<code>LAST_STEP=93,000</code>；曲线文件则更新到 95,200。⇒ 表格与图形来自不同时刻，混用会得到“val 比 train 晚 400 步”的假象。</p>
    </div>
    <div class="finding">
      <b>③ 逐层只有 last/min/max，只有 b0 有完整曲线</b>
      <p>438 条逐层指标里，Comet 只导出了 <code>b0</code> 的 8 条完整序列；其余 430 条只有三个数。所以“逐层”这一节是：<b>8 张真曲线 + 9 张层剖面 + 216 行全表</b>，不是 216 张曲线图——后者在当前数据下无法诚实地画出来。</p>
    </div>
  </div>

  <h3 class="sub">1.4 两条比较规则</h3>
  <ul class="tight">
    <li><b>L2 不能跨类型比。</b><code>attn.q_norm</code> 只有 64 个元素，<code>mlp.w1</code> 有 2.88M 个，原始 L2 差 56 倍，但 RMS 只差 3.9 倍。同类（同形状）之间比 L2 是公平的；跨类必须换成 <code>L2/√numel</code>。</li>
    <li><b>ppl 不能跨量级比。</b>14→13 是 −0.074 nats，3→2 是 −0.405 nats。跨实验比较用 nats 或 bits/token（<code>loss/ln2</code>）。</li>
  </ul>
</section>'''


def check():
    rows = [
        ("ppl = exp(loss)", "495 / 495 个共同 step 精确一致（最大相对偏差 1.35e-16）", "通过", "ok"),
        ("val_ppl = exp(val_loss)", "189 / 189", "通过", "ok"),
        ("tokens = step × 32,768", "470 / 470", "通过", "ok"),
        ("epoch = tokens / 6,367,743,703", "254 / 254 个共同 step", "通过", "ok"),
        ("lr 符合 warmup + cosine 公式", "500 / 500（含末点 95,100）", "通过", "ok"),
        ("lr_frac = lr / 6e-4", "500 / 500", "通过", "ok"),
        ("step_s × tok_per_s_inst = 32,768", "501 / 501（相对误差 &lt;1%）", "通过", "ok"),
        ("best_val = cummin(val_loss)", "187 / 187（共同 step 上）", "通过", "ok"),
        ("√Σ(逐层 L2)² = 全局 grad_norm", "@93,400：0.42602845 vs 0.42602819", "通过", "ok"),
        ("best_val 应有的末点", "面板 2.5859@93.5k，val_loss 2.5801@94k ⇒ 缺 2 点", "失效", "issue"),
        ("各面板末步一致", "94,500 / 94,800 / 95,200 / 95,300 不一致", "失效", "issue"),
        ("vram_peak 反映稳态需求", "第 100 步即 25.16 GB 且恒定 ⇒ 只反映启动峰值", "口径", "watch"),
    ]
    h = "".join(
        f'<tr><td><code>{a}</code></td><td>{b}</td><td><span class="chip {d}">{c}</span></td></tr>'
        for a, b, c, d in rows)
    return f'''
<section class="sec" id="s-check">
  <div class="secno">§4 · 交叉核对</div>
  <h2>把 11 条恒等式重算一遍：9 条通过，2 条失效</h2>
  <p class="lead">下面每一项都是“从原始序列重新算，再与另一条序列对账”。这不是为了好看——它决定了前面 22 张图里哪些读数是可信的。</p>
  <div class="tablewrap"><table class="tbl">
    <thead><tr><th>恒等式</th><th>结果</th><th>判定</th></tr></thead>
    <tbody>{h}</tbody>
  </table></div>

  <h3 class="sub">4.1 最有价值的一条：逐层梯度可以还原全局范数</h3>
  <p class="lead2">在 step 93,400，把 219 条逐层 L2 的平方和开方得到 <b>0.42602845</b>，同一步的全局 <code>grad_norm</code> 是 <b>0.42602819</b>——差 2.6e-7，完全在 6 位小数的舍入范围内。这证明两件事：① 逐层图与全局图读的是同一批梯度（同一 step、裁剪前）；② 逐层图可以用来解释全局图。于是才有那个反直觉的分解：</p>
  <div class="kpis" style="grid-template-columns:repeat(3,1fr)">
    <div><span>wte 占全局平方和</span><b>65.6%</b><i>一张 16.78M 的共享矩阵</i></div>
    <div><span>24 个 block 合计</span><b>33.7%</b><i>216 个张量加在一起</i></div>
    <div><span>wpe + ln_f</span><b>0.7%</b><i>几乎可以忽略</i></div>
  </div>
  <p class="lead2">也就是说：<code>grad_norm</code> 那条曲线的后期回升（0.32→0.44），主要不是“每层都变陡”，而是<strong>词嵌入的梯度在变大</strong>。判断“某一层是否健康”必须看逐层图，不能用全局图代替。</p>

  <h3 class="sub">4.2 两条失效项说明了什么</h3>
  <p class="lead2"><b>best_val 缺两点</b>：这不是训练逻辑的问题（<code>if val &lt; best</code> 在 val_loss 更新的同一段代码里），而是导出时两个面板拉了不同时刻的数据。<b>各面板末步不一致</b>：同源。两者都指向同一个工程缺口——<strong>导出脚本没有做“同一 step 对齐”</strong>。修法很简单：导出时固定 <code>max_step</code>，对所有序列做一次 <code>step ≤ max_step</code> 的截断，并记录该 step。</p>
</section>'''


def actions():
    return '''
<section class="sec" id="s-actions">
  <div class="secno">§5 · 判断与动作</div>
  <h2>接下来做什么：三件必修、两件可选、一件不要做</h2>

  <h3 class="sub">5.1 现在（不改变训练）</h3>
  <table class="tbl">
    <thead><tr><th>#</th><th>动作</th><th>为什么</th><th>判据</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>让这次 run 跑完</td><td>val 仍在按 −0.5 nats/decade 下降，剩余预算预计再买 0.08 nats；中途停会把“已花 74.6% 的 lr 预算”浪费掉</td><td>跑满后 val ≤ 2.50（拟合外推值）算达标</td></tr>
      <tr><td>2</td><td>修导出：固定 max_step 对齐所有序列</td><td><code>best_val</code> 缺 2 点、22 个面板末步不一致，会让“最佳值/进度”类读数系统性偏低</td><td>导出后 22 条序列的末点 step 完全相同</td></tr>
      <tr><td>3</td><td>把 <code>vram_live</code> 的采样挪到 backward 之后</td><td>现在恒为 5.0059 GB，只能证明“没泄漏”，无法支撑 batch 决策</td><td>新序列出现随窗口起伏的锯齿，峰值接近 <code>vram_peak</code></td></tr>
    </tbody>
  </table>

  <h3 class="sub">5.2 下一次实验（按性价比排序）</h3>
  <table class="tbl">
    <thead><tr><th>#</th><th>改动</th><th>预期收益</th><th>风险</th></tr></thead>
    <tbody>
      <tr><td>A</td><td><b>把 embedding 移出 weight decay</b>（<code>decay_groups</code> 里对 <code>wte</code> 单独设 wd=0）</td><td>止住 wte 在 19.5k 后的 17% 收缩，省掉 ln_f 从 32.9→61.0 的补偿；常见做法，通常 0.005–0.02 nats</td><td>低。一次 A/B 即可判定</td></tr>
      <tr><td>B</td><td><b>处理 b0/b1 的注意力空转</b>：n_layer 24→22 并把省下的参数加到 MLP 宽度，或对 b0/b1 用更大的 resid_scale</td><td>找回约 8.4M 参数（2.6%）的有效容量；b1 仍在坍缩，不处理会继续恶化</td><td>中。需要一次短跑对照（20k 步足够看趋势）</td></tr>
      <tr><td>C</td><td><b>别再加 batch</b>：激活峰值 0.63 GB/batch，b48 需要 35.2 GB &gt; 33.7 GB</td><td>避免 OOM 与“看起来还有 20% 余量”的误判</td><td>低。要提 batch 必须先改 checkpoint 策略</td></tr>
    </tbody>
  </table>

  <h3 class="sub">5.3 需要盯住的三个早期信号</h3>
  <ul class="tight">
    <li><b>b1.ln1 继续坍缩</b>（现在 5.55，末点仍是新低）⇒ 说明“关掉早期注意力”是一个还在进行的过程，不是一次性的结构选择。若 b2 也开始掉，减层的收益会更大。</li>
    <li><b>b8.mlp.w3 梯度继续涨而 val 走平</b>（现在 0.100，峰值 0.115@92.8k）⇒ 该层可能在记忆而不是泛化。</li>
    <li><b>grad_norm 回升 + val_gap 扩大同时出现</b>⇒ 曲率变大叠加过拟合开始的经典组合，那时候才值得考虑早停。</li>
  </ul>
</section>'''


def appendix():
    return '''
<section class="sec" id="s-appendix">
  <div class="secno">§6 · 附录</div>
  <h2>配置、公式与这份报告的边界</h2>

  <h3 class="sub">6.1 运行配置（hyper_parameters.json）</h3>
  <table class="tbl">
    <thead><tr><th>项</th><th>值</th><th>项</th><th>值</th></tr></thead>
    <tbody>
      <tr><td>preset</td><td><code>medium</code>（24 层 / 1024 维 / 16 头）</td><td>参数量</td><td>326,160,384</td></tr>
      <tr><td>vocab_size</td><td>16,384（与 lm_head 共享 wte）</td><td>block_size</td><td>1024</td></tr>
      <tr><td>batch × accum</td><td>32 × 1 ⇒ 32,768 token/step</td><td>checkpoint</td><td>selective（stride 2）</td></tr>
      <tr><td>lr / min_lr</td><td>6e-4 / 6e-5（10%）</td><td>warmup</td><td>2,000 步（1.03%）</td></tr>
      <tr><td>max_steps</td><td>194,396</td><td>已在</td><td>93,959（48.3%）</td></tr>
      <tr><td>train_tokens</td><td>6,367,743,703（19.5 token/param）</td><td>val_tokens</td><td>32,273,255</td></tr>
      <tr><td>eval_every / batches</td><td>500 / 8（262,144 token / 次）</td><td>log / comet</td><td>20 / 100（逐层 200）</td></tr>
      <tr><td>optimizer</td><td>AdamW β(0.9, 0.95) · wd 0.1（仅矩阵）</td><td>masked</td><td>false</td></tr>
    </tbody>
  </table>

  <h3 class="sub">6.2 公式清单（行号对应 run 的 train.py）</h3>
  <table class="tbl">
    <thead><tr><th>量</th><th>公式</th><th>行</th></tr></thead>
    <tbody>
      <tr><td>loss</td><td>窗口内 <code>Σ microbatch mean-CE / (nwin·accum)</code></td><td>475–486, 877, 907</td></tr>
      <tr><td>ppl</td><td><code>exp(min(loss, 20))</code></td><td>944</td></tr>
      <tr><td>val_loss</td><td>8 批固定窗口按有效 token 加权</td><td>830–843</td></tr>
      <tr><td>best_val / val_gap</td><td><code>min</code> / <code>val − shown</code></td><td>925–927, 934</td></tr>
      <tr><td>lr</td><td>线性 warmup → cosine 到 0.1×hi</td><td>489–493</td></tr>
      <tr><td>grad_norm</td><td><code>clip_grad_norm_(…, 1.0)</code> 的返回值（裁剪前）</td><td>893</td></tr>
      <tr><td>逐层范数</td><td>每个参数张量的 L2，保留 6 位</td><td>508–524</td></tr>
      <tr><td>吞吐</td><td><code>nwin·32768/dt</code>；EMA α=0.1</td><td>902–903</td></tr>
      <tr><td>显存</td><td>设备级 <code>mem_get_info</code> / allocated / reserved / max</td><td>915–921</td></tr>
    </tbody>
  </table>

  <h3 class="sub">6.3 边界与未验证项</h3>
  <ul class="tight">
    <li><b>没有拿到 Comet 原站访问</b>：本机无 <code>COMET_API_KEY</code>、无 <code>~/.comet.config</code>、未安装 <code>comet_ml</code>，实验页需登录。因此“重新取数”是从已导出的 <code>chart_data</code> / <code>metrics.csv</code> 重算与重画，不是重新向 Comet 拉取。</li>
    <li><b>逐层只有 b0 有曲线</b>：其余 430 条的“趋势”只能由 min/max/last 三个数推断方向，不能判断是“尖峰”还是“持续漂移”。b8.mlp.w3 的“持续上涨”是结合 min@9k 与 max@92.8k 推出的，严格说仍属推断。</li>
    <li><b>验证切片只有 262k token</b>（语料的 0.004%），单点噪声 ±0.005；因此“val 是否创新低”在这个量级上不可靠，本报告的判断都要求在 ±0.01 之外。</li>
    <li><b>外推是拟合，不是保证</b>：<code>L=3.1e4·T^-0.53+2.30</code> 只用 20k–94.5k 的数据，rmse 0.0057 说明这段拟合得好，但不能排除后半程换阶段（例如 lr 进入尾段后斜率变化）。</li>
    <li><b>block 0 停机的因果</b>：观察到“增益坍缩 + 注意力梯度变小 + MLP 梯度正常”，机制解释（早期注意力冗余）是主流解释，但没有做消融，不能断言“去掉 b0 无损”。</li>
  </ul>

  <footer>
    Lyra 326M · run <span class="mono">a32d85842e914404b92c369d63a85f80</span> · 数据截至 2026-12-07 03:58Z（step 93,959）<br>
    曲线由导出的 (x, y) 序列重绘；216 条逐层读数取自 metrics.csv；公式与行号对应 run 的 train.py（sha256 见证据包）。<br>
    生成脚本与本报告同目录：<span class="mono">docs/reports/work/</span>。
  </footer>
</section>'''


def main():
    core_html = cards_core.build()
    k = core_html.index('<article class="card" id="c-grad-norm">')
    loss_group, opt_group = core_html[:k], core_html[k:]

    ops_html = cards_ops.build()
    j = ops_html.index('<article class="card" id="c-tokens">')
    perf_group, prog_block = ops_html[:j], ops_html[j:]
    m = prog_block.index('<article class="card" id="c-vram">')
    prog_group, vram_group = prog_block[:m], prog_block[m:]

    layer_html = cards_layer.build()

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lyra 326M · 训练曲线逐图分析（2026-12-07）</title>
<style>{CSS}</style></head>
<body><div class="shell">
<aside><div class="brand">LYRA · 326M</div><div class="sub">训练曲线逐图分析<br>2026-12-07 · step 93,959</div>
<nav>{toc()}</nav></aside>
<main>
{hero()}
{verdict()}
{method()}

<section class="sec" id="s-cards">
  <div class="secno">§2 · 逐图分析</div>
  <h2>22 张图，逐张回答四个问题</h2>
  <p class="lead">每张卡片固定四段：① 这个指标归模型的哪一部分、核心作用是什么；② 值怎么算出来、预期怎么变；③ 图上现在是否正常；④ 正常与异常各自的机制。图例：<span class="chip ok">正常</span> <span class="chip watch">注意</span> <span class="chip issue">异常</span> <span class="chip info">口径</span>。</p>
  <p class="lead2">顺序按“从目标到环境”：损失与泛化（7）→ 优化动态（3）→ 吞吐与管线（5）→ 进度（2）→ 显存（5）。前 7 张回答“学得怎么样”，中间 3 张回答“为什么这样”，后 12 张回答“环境有没有拖后腿”。</p>

  <h3 class="sub" id="g-loss">2.1 损失与泛化 · 7 张</h3>
  <p class="lead2">这一组是“结果”，彼此可互相校验：<code>ppl = exp(loss)</code>、<code>val_gap = val − train</code>、<code>best_val = cummin(val)</code>。任何一条对不上，问题都在日志层而不在模型（见 §4）。</p>
  {loss_group}

  <h3 class="sub" id="g-opt">2.2 优化动态 · 3 张</h3>
  <p class="lead2">这一组回答“为什么会这样”。学习率给步长、梯度范数给地形，两者共同决定 loss 的形状。</p>
  {opt_group}

  <h3 class="sub" id="g-perf">2.3 吞吐与管线 · 5 张</h3>
  <p class="lead2">这一组回答“机器有没有白等”。判据很简单：<code>data_ms</code> 只占步时的 0.34%，<code>eval_ms</code> 占墙钟 3.5%，吞吐平台无锯齿 ⇒ GPU 是唯一瓶颈，且没有被打断。</p>
  {perf_group}

  <h3 class="sub" id="g-prog">2.4 进度与预算 · 2 张</h3>
  <p class="lead2">横轴的另外两种刻度：token 与等效语料轮次。它们的作用是把“步数”翻译成可与论文/其它实验对比的单位。</p>
  {prog_group}

  <h3 class="sub" id="g-vram">2.5 显存 · 5 张</h3>
  <p class="lead2">这五张必须一起读：设备占用回答“卡还剩多少”，活跃张量回答“真的需要多少”，缓存池解释两者的差，峰值回答“batch 能不能加”。只读其中一张都会得出相反结论。</p>
  {vram_group}
</section>

<section class="sec" id="s-layer">
  <div class="secno">§3 · 逐层</div>
  <h2>把模型拆开：216 条梯度序列与 216 条权重序列</h2>
  <p class="lead">全局指标只说“整体健康”，逐层指标才说“哪一层不健康”。这一节先看唯一有完整曲线的 8 条（block 0），再看 9 类张量的 24 层剖面，最后逐行列出全部读数。</p>
  {layer_html}
</section>

{check()}
{actions()}
{appendix()}
</main></div></body></html>"""

    open(OUT, "w", encoding="utf-8").write(html)
    print("wrote", OUT, len(html), "bytes")


if __name__ == "__main__":
    main()

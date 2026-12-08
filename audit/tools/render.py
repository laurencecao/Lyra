
# -*- coding: utf-8 -*-
"""Render the Lyra audit page (self-contained HTML, inline SVG)."""
import os, json, gzip, math, html
from collections import defaultdict
import charts
from charts import line_chart, strip_chart, bar_chart, fmt_num, ACCENT, WARN, BAD, MUTED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "lyra-audit.html")

def thin(xs, ys, n=700):
    if len(xs) <= n:
        return xs, ys
    step = max(1, len(xs)//n)
    idx = list(range(0, len(xs), step))
    if idx[-1] != len(xs)-1:
        idx.append(len(xs)-1)
    return [xs[i] for i in idx], [ys[i] for i in idx]

def load_run(run):
    a = json.load(open(os.path.join(ROOT, run, "data", "analysis.json")))
    g = json.load(gzip.open(os.path.join(ROOT, run, "data", "series.json.gz"), "rt"))
    s = {k: [[int(x), v] for x, v in vv] for k, vv in g["series"].items()}
    return a, s

def pairs(s, name):
    v = s.get(name, [])
    return [p[0] for p in v], [p[1] for p in v]

# ---------------------------------------------------------------- extra charts
def _color(t):
    stops = [(0.0, (244,248,246)), (0.25, (214,232,226)), (0.5, (137,184,177)),
             (0.75, (43,122,116)), (1.0, (9,54,52))]
    t = max(0.0, min(1.0, t))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if a <= t <= b:
            u = (t-a)/(b-a)
            return "rgb(%d,%d,%d)" % tuple(int(ca[i]+(cb[i]-ca[i])*u) for i in range(3))
    return "rgb(9,54,52)"

def _divcolor(z):
    # z = log10(value / baseline); 0 = unchanged
    if z >= 0:
        t = min(1.0, z/0.45)
        a=(247,249,248); b=(15,109,106)
        return "rgb(%d,%d,%d)" % tuple(int(a[i]+(b[i]-a[i])*t) for i in range(3))
    t = min(1.0, -z/1.8)
    a=(247,249,248); b=(184,74,58)
    return "rgb(%d,%d,%d)" % tuple(int(a[i]+(b[i]-a[i])*t) for i in range(3))

def heatmap(mat, row_labels, col_steps, *, w=880, h=430, log=True, label="", relative=False):
    if relative:
        mat = [[(v / next((x for x in row if x), 1.0)) if v is not None else None for v in row] for row in mat]
    rows, cols = len(mat), len(mat[0])
    pl, pr, pt, pb = 44, 104, 16, 34
    iw, ih = w-pl-pr, h-pt-pb
    vals = [v for r in mat for v in r if v is not None]
    if log:
        vals = [math.log10(max(v, 1e-9)) for v in vals]
    lo, hi = min(vals), max(vals)
    cw, ch = iw/cols, ih/rows
    out = ['<svg viewBox="0 0 %d %d" class="chart" preserveAspectRatio="xMidYMid meet" role="img">' % (w, h)]
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            if v is None:
                out.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#eceeed"/>' % (pl+j*cw, pt+i*ch, cw+0.4, ch+0.4))
                continue
            z = math.log10(max(v, 1e-9)) if log else v
            if relative:
                fill = _divcolor(z)
            else:
                t = (z-lo)/(hi-lo or 1)
                fill = _color(t)
            out.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s"/>' % (pl+j*cw, pt+i*ch, cw+0.4, ch+0.4, fill))
    for i in range(rows):
        if rows <= 26 or i % 2 == 1:
            out.append('<text x="%.1f" y="%.1f" text-anchor="end" class="ax">%s</text>' % (pl-6, pt+(i+0.7)*ch, row_labels[i]))
    nlab = 6
    for k in range(nlab+1):
        j = min(cols-1, int(k*(cols-1)/nlab))
        out.append('<text x="%.1f" y="%.1f" text-anchor="middle" class="ax">%s</text>' % (pl+(j+0.5)*cw, pt+ih+18, fmt_num(col_steps[j])))
    # colorbar
    bx = w-pr+18; by = pt
    for k in range(60):
        fillc = (_divcolor((0.45 - k/59*2.25)) if relative else _color(k/59))
        out.append('<rect x="%.1f" y="%.1f" width="10" height="%.1f" fill="%s"/>' % (bx, by+k*ih/60, ih/60+0.5, fillc))
    if relative:
        out.append('<text x="%.1f" y="%.1f" class="ax">3x</text>' % (bx+13, by+8))
        out.append('<text x="%.1f" y="%.1f" class="ax">1x</text>' % (bx+13, by+ih*0.62))
        out.append('<text x="%.1f" y="%.1f" class="ax">0.02x</text>' % (bx+13, by+ih))
    else:
        out.append('<text x="%.1f" y="%.1f" class="ax">%s</text>' % (bx+13, by+8, fmt_num(10**hi if log else hi)))
        out.append('<text x="%.1f" y="%.1f" class="ax">%s</text>' % (bx+13, by+ih, fmt_num(10**lo if log else lo)))
    out.append('<text x="%.1f" y="%.1f" text-anchor="middle" class="axl">%s</text>' % (pl+iw/2, h-4, label))
    out.append("</svg>")
    return "".join(out)

def multi_line(series, *, w=880, h=300, ylabel="", xlabel="step", log=False,
               highlight=None, labels=None, yfmt=None):
    """series: list of (label, xs, ys)."""
    highlight = highlight or set()
    colors = []
    n = len(series)
    for i in range(n):
        hue = 195 - (195-8)*i/max(1, n-1)
        colors.append("hsl(%d,52%%,42%%)" % hue)
    pl, pr, pt, pb = 58, 86, 16, 34
    iw, ih = w-pl-pr, h-pt-pb
    xs_all = [x for _, xx, _ in series for x in xx]
    ys_all = [y for _, _, yy in series for y in yy]
    if log:
        ys_plot = [math.log10(max(v, 1e-12)) for v in ys_all]
    else:
        ys_plot = ys_all
    x0, x1 = min(xs_all), max(xs_all)
    y0, y1 = min(ys_plot), max(ys_plot)
    pad = (y1-y0)*0.06 or 1
    y0, y1 = y0-pad, y1+pad
    def sx(v): return pl + (v-x0)/(x1-x0 or 1)*iw
    def sy(v): return pt+ih - (v-y0)/(y1-y0 or 1)*ih
    out = ['<svg viewBox="0 0 %d %d" class="chart" preserveAspectRatio="xMidYMid meet" role="img">' % (w, h)]
    for t in charts._ticks(y0, y1, 4):
        yy = sy(t)
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s"/>' % (pl, yy, w-pr, yy, charts.GRID))
        out.append('<text x="%d" y="%.1f" text-anchor="end" class="ax">%s</text>' % (pl-8, yy+4, fmt_num(10**t if log else t)))
    for t in charts._ticks(x0, x1, 5):
        if t < x0: continue
        xx = sx(t)
        out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-dasharray="2 4"/>' % (xx, pt, xx, pt+ih, charts.GRID))
        out.append('<text x="%.1f" y="%d" text-anchor="middle" class="ax">%s</text>' % (xx, pt+ih+18, fmt_num(t)))
    for i, (lab, xs, ys) in enumerate(series):
        col = "#a3342b" if i in highlight else colors[i]
        wd = 2.2 if i in highlight else 1.1
        pts = " ".join("%.1f,%.1f" % (sx(x), sy(math.log10(max(y,1e-12)) if log else y)) for x, y in zip(xs, ys))
        out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="%.1f" opacity="0.85"/>' % (pts, col, wd))
    # label highlights
    for i in sorted(highlight):
        lab, xs, ys = series[i]
        yy = sy(math.log10(max(ys[-1],1e-12)) if log else ys[-1])
        out.append('<text x="%d" y="%.1f" class="last" fill="#a3342b">%s</text>' % (w-pr+4, yy+3, lab))
    out.append('<text x="%.1f" y="%d" text-anchor="middle" class="axl">%s</text>' % (pl+iw/2, h-4, xlabel))
    if ylabel:
        out.append('<text x="12" y="%.1f" text-anchor="middle" class="axl" transform="rotate(-90 12 %.1f)">%s</text>' % (pt+ih/2, pt+ih/2, ylabel))
    out.append("</svg>")
    return "".join(out)

def hbar(labels, values, *, w=880, h=None, unit="%", color=ACCENT, highlight=None, fmt="{:+.2f}"):
    n = len(labels)
    h = h or (26*n+50)
    pl, pr, pt, pb = 190, 60, 10, 26
    iw, ih = w-pl-pr, h-pt-pb
    vmax = max(abs(v) for v in values) or 1
    out = ['<svg viewBox="0 0 %d %d" class="chart" preserveAspectRatio="xMidYMid meet" role="img">' % (w, h)]
    xzero = pl + (iw-40)/2
    out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s"/>' % (xzero, pt, xzero, pt+ih, charts.GRID))
    bh = ih/n*0.62
    half = (iw-40)/2
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = pt + (i+0.5)*ih/n - bh/2
        wd = abs(v)/vmax*half
        fill = "#a3342b" if (highlight and i in highlight) else color
        x = xzero if v >= 0 else xzero-wd
        out.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" opacity="0.8"/>' % (x, y, wd, bh, fill))
        out.append('<text x="%d" y="%.1f" text-anchor="end" class="ax">%s</text>' % (pl-8, y+bh*0.8, lab))
        tx = xzero+wd+6 if v>=0 else xzero-wd-6
        out.append('<text x="%.1f" y="%.1f" class="ax" fill="%s" text-anchor="%s">%s%s</text>' % (tx, y+bh*0.8, fill, "start" if v>=0 else "end", fmt.format(v), unit))
    out.append("</svg>")
    return "".join(out)

CSS = """
:root{--ink:#15212b;--body:#2c3a45;--muted:#63727e;--faint:#8b979f;--line:#e1e7e3;--line2:#eef2ef;--bg:#f5f6f3;--card:#fff;--accent:#0f6d6a;--watch:#a8690f;--bad:#a3342b;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--body);font:16px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;-webkit-font-smoothing:antialiased}
a{color:#0b5b58;text-decoration:none;border-bottom:1px solid rgba(15,109,106,.25)}a:hover{border-bottom-color:#0f6d6a}
code{font-family:var(--mono);font-size:.88em;background:#eef3f1;color:#20423e;padding:1px 5px;border-radius:4px}
.shell{display:grid;grid-template-columns:230px minmax(0,1fr);max-width:1420px;margin:0 auto}
aside{position:sticky;top:0;align-self:start;height:100vh;overflow:auto;padding:28px 14px;border-right:1px solid var(--line);font-size:12.6px}
aside .brand{font:700 12px var(--mono);letter-spacing:.14em;color:var(--accent);margin-bottom:4px}
aside .sub{font-size:11px;color:var(--faint);margin-bottom:18px}
aside nav a{display:block;padding:3px 7px;border-radius:5px;color:var(--muted);border:0}
aside nav a:hover{background:#eaeff0;color:var(--ink)}
aside nav .grp{margin:14px 0 3px;font-size:10.5px;letter-spacing:.1em;color:var(--faint);font-weight:700}
main{padding:0 48px 120px;max-width:1060px}
.hero{padding:58px 0 20px}.eyebrow{font:700 11px var(--mono);letter-spacing:.16em;color:var(--accent);margin-bottom:12px}
h1{font-size:38px;line-height:1.2;letter-spacing:-.8px;margin:0 0 14px;color:var(--ink);font-weight:800}
.subtitle{font-size:17px;color:#42525e;max-width:800px;margin:0}
.heroline{display:flex;flex-wrap:wrap;gap:7px;margin-top:20px;font:11.5px var(--mono);color:var(--muted)}
.heroline span{border:1px solid var(--line);background:#fff;padding:6px 9px;border-radius:4px}
h2{font-size:25px;margin:0 0 6px;color:var(--ink);letter-spacing:-.3px}
h3.sub{font-size:18px;margin:30px 0 4px;color:var(--ink)}
h4{font-size:14px;margin:16px 0 4px;color:var(--ink)}
section.sec{padding-top:42px;border-top:1px solid var(--line);margin-top:42px}
.secno{font:700 11.5px var(--mono);color:var(--accent);letter-spacing:.14em;margin-bottom:8px}
.lead{font-size:16px;color:#42525e;max-width:850px}.lead2{font-size:14.5px;color:#4d5d69;max-width:870px;margin:6px 0 12px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border:1px solid var(--line);margin:22px 0 6px}
.kpis>div{background:#fff;padding:14px 16px}.kpis b{display:block;font:700 22px var(--mono);color:#0b5b58}
.kpis span{font-size:11.5px;color:var(--muted)}.kpis i{display:block;font-style:normal;font-size:11px;color:var(--faint)}
.card{background:#fff;border:1px solid var(--line);border-radius:9px;padding:20px 22px 16px;margin:20px 0}
.card h4{margin:0 0 2px;font-size:15.5px}.card .cap{font-size:12.8px;color:var(--muted);margin:8px 0 2px;padding-left:10px;border-left:2px solid #dae6e1}
.qa{margin-top:10px;display:grid;gap:8px}.qa section{border-left:2px solid #d9e5e1;padding-left:12px}
.qa h5{font-size:11.5px;color:var(--accent);margin:0 0 2px;letter-spacing:.04em}
.qa p{margin:2px 0;font-size:13.8px;line-height:1.7}
.tbl{width:100%;border-collapse:collapse;font-size:13px;background:#fff}
.tbl th,.tbl td{border-bottom:1px solid var(--line2);padding:6px 8px;text-align:left;vertical-align:top}
.tbl thead th{font-size:11px;color:var(--muted);background:#fafbfa;border-bottom:1px solid var(--line)}
.chart{width:100%;height:auto;display:block}.ax{font:10px var(--mono);fill:#7f8b93}.axl{font:10.5px var(--mono);fill:#61707e}.last{font:600 10.5px var(--mono);fill:#0f6d6a}
.note{font-size:13px;color:#5d6b76;background:#fbfaf4;border:1px solid #eee6d2;padding:9px 12px;border-radius:5px;margin:10px 0}
.warn{border-left:3px solid var(--watch);background:#fdf8ee;padding:10px 14px;font-size:13.8px;margin:12px 0}
.bad{border-left:3px solid var(--bad);background:#fbeeeb;padding:10px 14px;font-size:13.8px;margin:12px 0}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
footer{margin-top:60px;padding-top:18px;border-top:1px solid var(--line);font-size:12px;color:var(--faint)}
@media(max-width:1080px){.shell{grid-template-columns:1fr}aside{display:none}main{padding:0 20px 80px}.kpis,.grid2{grid-template-columns:1fr}}
"""

def toc():
    items = [("总览", [("s0","结论与读法"),("s1","方法与 v1 复盘")]),
             ("预训练 0→194k", [("p-a","目标与验证"),("p-b","优化与梯度"),("p-c","嵌入/位置/输出头"),
                            ("p-d","归一化增益"),("p-e","Attention"),("p-f","MLP"),("p-env","吞吐/显存/系统"),("p-id","恒等式")]),
             ("SFT 0→8.8k", [("s-a","目标与验证"),("s-b","epoch 相变"),("s-c","优化与梯度"),
                          ("s-d","结构改动"),("s-env","吞吐/显存")]),
             ("跨阶段", [("x1","SFT 改了什么"),("x2","结论与动作")])]
    out = []
    for title, its in items:
        out.append('<div class="grp">%s</div>' % title)
        for aid, lab in its:
            out.append('<a href="#%s">%s</a>' % (aid, lab))
    return "".join(out)

def card(title, svg, cap, qa=None):
    q = ""
    if qa:
        q = '<div class="qa">' + "".join('<section><h5>%s</h5><p>%s</p></section>' % (h, t) for h, t in qa) + '</div>'
    return '<div class="card"><h4>%s</h4>%s<p class="cap">%s</p>%s</div>' % (title, svg, cap, q)

def main():
    P, PS = load_run("pretrain")
    S, SS = load_run("sft")
    X = json.load(open(os.path.join(ROOT, "cross_run.json")))

    # ---- pretrain core charts
    lx, ly = thin(*pairs(PS, "loss"))
    vx, vy = pairs(PS, "val_loss")
    c_loss = strip_chart([(lx, ly), (vx, vy)], w=880, h=280, labels=["train loss (20-step window)", "val loss (fixed 8 windows)"], ylabel="CE (nats)")
    gx, gy = pairs(PS, "val_gap")
    c_gap = line_chart(gx, gy, w=880, h=220, ylabel="val − train", href=0.0)
    lrx, lry = pairs(PS, "lr")
    c_lr = line_chart(lrx, lry, w=880, h=200, ylabel="lr")
    nx, ny = thin(*pairs(PS, "grad_norm"))
    c_gn = line_chart(nx, ny, w=880, h=240, ylabel="pre-clip global L2", href=1.0, clips=(1100, 119400, 121300, 163700))
    sh = P["shares"]
    c_share = strip_chart([(sh["steps"], sh["wte"]), (sh["steps"], sh["attn"]), (sh["steps"], sh["mlp"]), (sh["steps"], sh["norm"])],
                          w=880, h=260, labels=["wte", "attention (24 blocks)", "MLP (24 blocks)", "norm gains"], ylabel="share of squared grad")
    # embed
    ws = {}
    for n in ("wte", "wpe", "ln_f"):
        ws[n] = pairs(PS, "weight_norm_by_layer_" + n)
    c_embed = strip_chart([(ws["wte"][0], ws["wte"][1]), (ws["wpe"][0], ws["wpe"][1]), (ws["ln_f"][0], ws["ln_f"][1])],
                          w=880, h=260, labels=["wte (tied lm_head)", "wpe", "ln_f"], ylabel="weight L2")
    # ln1 heat + profiles
    heat_ln1 = heatmap(P["heat"]["w_ln1"], ["b%d" % i for i in range(24)], P["heat_steps"], w=880, h=440, log=True, label="optimizer step", relative=True)
    def layer_series(namefmt, n=24):
        out = []
        for i in range(n):
            out.append(("b%d" % i, *pairs(PS, namefmt % i)))
        return out
    c_ln1 = multi_line(layer_series("weight_norm_by_layer_b%d.ln1"), w=880, h=310, ylabel="ln1 gain", highlight={0,1,16}, log=False)
    c_ln2 = multi_line(layer_series("weight_norm_by_layer_b%d.ln2"), w=880, h=310, ylabel="ln2 gain", highlight={0,1,22}, log=False)
    c_qkv = multi_line(layer_series("weight_norm_by_layer_b%d.attn.qkv"), w=880, h=310, ylabel="qkv weight L2", highlight={0,1,16}, log=False)
    c_qkvg = multi_line(layer_series("grad_norm_by_layer_b%d.attn.qkv"), w=880, h=310, ylabel="qkv grad L2", highlight={0,1}, log=False)
    # MLP final bar
    w3 = [P["profiles"]["g_mlp_w3_194396"][i] for i in range(24)]
    c_w3 = bar_chart(["b%d" % i for i in range(24)], w3, w=880, h=220, ylabel="w3 grad L2 @194k", hi={8, 23})
    # throughput / memory / sys
    tx, ty = thin(*pairs(PS, "tok_per_s"))
    c_tok = line_chart(tx, ty, w=880, h=200, ylabel="tok/s (EMA)")
    dx, dy = thin(*pairs(PS, "data_ms"))
    c_data = line_chart(dx, dy, w=880, h=190, ylabel="ms/step waiting")
    mem = [pairs(PS, "vram_gb"), pairs(PS, "vram_reserved"), pairs(PS, "vram_peak"), pairs(PS, "vram_live")]
    c_mem = strip_chart([(a, b) for a, b in mem], w=880, h=250, labels=["device", "reserved", "peak", "live"], ylabel="GB")
    ugx, ugy = pairs(PS, "sys.gpu.0.gpu_utilization")
    filt = [(x, y) for x, y in zip(ugx, ugy) if y > 5]
    ux, uy = thin([p[0] for p in filt], [p[1] for p in filt], 800)
    c_gpu = line_chart(ux, uy, w=880, h=180, ylabel="GPU util % (>5%)")
    # samples
    sm = P["samples"]
    sx = [r["step"] for r in sm if r["kind"] == "continuation" and r["distinct3"] is not None]
    sy = [r["distinct3"] for r in sm if r["kind"] == "continuation" and r["distinct3"] is not None]
    c_samples = line_chart(sx, sy, w=880, h=190, ylabel="distinct-3 ratio", href=0.5)

    # ---- SFT charts
    slx, sly = thin(*pairs(SS, "loss"))
    svx, svy = pairs(SS, "val_loss")
    c_sloss = strip_chart([(slx, sly), (svx, svy)], w=880, h=270, labels=["train masked CE (10-step window)", "val masked CE (fixed 32 batches)"], ylabel="CE (nats)")
    sdx, sdy = pairs(SS, "val_delta")
    c_sdelta = line_chart(sdx, sdy, w=880, h=200, ylabel="val − val_base", href=0.0)
    sgapx, sgapy = pairs(SS, "val_gap")
    c_sgap = line_chart(sgapx, sgapy, w=880, h=200, ylabel="val − train", href=0.0)
    # zoom 5500-6300
    zx = [p[0] for p in SS["loss"] if 5400 <= p[0] <= 6300]
    zy = [p[1] for p in SS["loss"] if 5400 <= p[0] <= 6300]
    zvx = [p[0] for p in SS["val_loss"] if 5400 <= p[0] <= 6300]
    zvy = [p[1] for p in SS["val_loss"] if 5400 <= p[0] <= 6300]
    c_zoom = strip_chart([(zx, zy), (zvx, zvy)], w=880, h=250, labels=["train", "val"], ylabel="CE", xlabel="step (epoch-2 boundary ≈ 5922)")
    # buckets
    bks = [(str(b), *pairs(SS, "loss_by_bucket_%d" % b)) for b in (128,256,384,512,768,1024)]
    c_bucket = strip_chart([(x, y) for _, x, y in bks], w=880, h=260, labels=[n for n, _, _ in bks], ylabel="masked CE by bucket")
    sgnx, sgny = thin(*pairs(SS, "grad_norm"))
    c_sgn = line_chart(sgnx, sgny, w=880, h=210, ylabel="pre-clip global L2", clips=(1690, 2800, 6600))
    # weight change top/bottom
    rows = X["tensors"]
    low = rows[:10]; high = rows[-10:]
    labs = [r["tensor"] for r in low] + [r["tensor"] for r in high]
    vals = [r["pct"]*100 for r in low] + [r["pct"]*100 for r in high]
    c_movers = hbar(labs, vals, w=880, unit="%")
    pr = P["profiles"]["g_attn_qkv_194396"]
    sr = S["profiles"]["g_attn_qkv_2800"]
    ratio = [sr[i]/pr[i] if pr[i] else 0 for i in range(24)]
    c_ratio = bar_chart(["b%d" % i for i in range(24)], ratio, w=880, h=240, ylabel="SFT@2800 / pretrain@end", hi={0,1,2})
    # SFT qkv grad heat
    c_sheat = heatmap(S["heat"]["g_attn_qkv"], ["b%d" % i for i in range(24)], S["heat_steps"], w=880, h=440, log=True, label="step (grad L2 / √numel)")
    stx = [(n, *pairs(SS, n)) for n in ("tok_per_s", "valid_tok_per_s", "sup_tok_per_s")]
    c_stok = strip_chart([(x, y) for _, x, y in stx], w=880, h=250, labels=["slots/s", "valid tok/s", "supervised tok/s"], ylabel="per second")
    spx, spy = pairs(SS, "pad_frac"); sux, suy = pairs(SS, "sup_frac")
    c_geo = strip_chart([(spx, spy), (sux, suy)], w=880, h=220, labels=["pad_frac", "sup_frac"], ylabel="fraction of slots")

    # ---- html
    K = P["core"]
    def n(x, d=4): return ("%."+str(d)+"f") % x
    hero = """
<header class="hero">
  <div class="eyebrow">LYRA · 326M · AUDIT 2026-12-08</div>
  <h1>预训练与 SFT 的<br>逐指标审计</h1>
  <p class="subtitle">按模型结构来源分组，把 988 条指标、500,185 个点全部拆开：每组的归属、公式、正常/异常形态，以及这次 run 从第一步到最后一步的读数。预训练 194,396 步 + SFT 8,883 步。</p>
  <div class="heroline"><span>pretrain a32d85842</span><span>194,396 steps</span><span>6.370B tokens</span><span>28.4 h</span>
  <span>SFT 75e55f773</span><span>8,883 steps</span><span>72.77M tokens</span><span>0.583 h</span></div>
</header>"""

    s0 = """
<section class="sec" id="s0"><div class="secno">§0 · 结论</div>
<h2>十句话看完两个 run</h2>
<div class="kpis">
 <div><span>预训练 best val</span><b>2.3262</b><i>@189,500 · ppl 10.24</i></div>
 <div><span>预训练 final val</span><b>2.3301</b><i>@194,396 · 比 best 高 0.0039</i></div>
 <div><span>SFT best val</span><b>1.8386</b><i>@2,800 · 相对 base −0.457</i></div>
 <div><span>SFT final val</span><b>1.9462</b><i>@8,883 · 比 best 差 0.108</i></div>
</div>
<div class="grid2">
 <div class="note"><b>预训练</b>：健康；20k 后进幂律尾段，末 5k 步平台。全局梯度从 0.28 涨到 0.88，与 wte 被 wd 压小、ln_f 放大 3.3× 同步（−0.958 / +0.993）。这是下一次实验最值得做的一次 A/B。</div>
 <div class="note"><b>SFT</b>：机制成功；前 0.95 epoch 完成大部分适配，第 2 epoch 起点 train 崩、val 跳，3 epoch 过量。发行用 best.pt，不要 final.pt。</div>
</div>
<div class="warn"><b>v1 外推被证伪</b>：94.5k 时判断“还能买 0.08 nats”，实际买到 0.254 nats（2.5801→2.3262）。不是训练异常，是“幂律 + 固定地板”在 lr 衰减段失效。</div>
<div class="bad"><b>两个口径缺陷</b>：vram_live 恒 5.0059 GB（backward 前采样，测不到激活）；vram_peak 恒 25.16 GB（启动峰值，不是稳态）。用它们判断 batch 容量会得到相反结论。</div>
</section>"""

    s1 = """
<section class="sec" id="s1"><div class="secno">§1 · 方法</div>
<h2>先把“怎么读”定下来</h2>
<p class="lead">每组固定四问：归谁（模型哪一部分）、怎么算（公式与代码行）、是否正常（首末极值）、正常与异常的机制。跨组只比“梯度平方和占比”或 L2/√numel，不比原始 L2。</p>
<table class="tbl"><thead><tr><th>组</th><th>内容</th><th>条数</th><th>参数占比</th><th>读它回答什么</th></tr></thead><tbody>
<tr><td>A 目标与验证</td><td>loss / val / best / gap</td><td>8（P）· 24（S）</td><td>—</td><td>学得怎么样</td></tr>
<tr><td>B 优化与全局梯度</td><td>lr / grad_norm / 直方图</td><td>3</td><td>—</td><td>为什么这样学</td></tr>
<tr><td>C 嵌入/位置/输出头</td><td>wte / wpe / ln_f</td><td>6</td><td>5.47%</td><td>词表与输出尺度</td></tr>
<tr><td>D 归一化增益</td><td>24×ln1 + 24×ln2</td><td>96</td><td>0.015%</td><td>每个子层的门开多大</td></tr>
<tr><td>E Attention</td><td>24×(qkv/proj/q_norm/k_norm)</td><td>192</td><td>30.86%</td><td>注意力学得怎样</td></tr>
<tr><td>F MLP</td><td>24×(w1/w2/w3)</td><td>144</td><td>63.66%</td><td>容量主体学得怎样</td></tr>
<tr><td>G/H/I/J/K</td><td>进度/吞吐/显存/系统/收尾</td><td>32（P）· 36（S）</td><td>—</td><td>环境有没有拖后腿</td></tr>
</tbody></table>
<p class="lead2">逐指标清单：<a href="pretrain/data/inventory.csv">pretrain/inventory.csv</a>（480 行）、<a href="sft/data/inventory.csv">sft/inventory.csv</a>（506 行）。每行含 owner、formula、不等于、正常/异常形态、首末极值。</p>
</section>"""

    p = """
<section class="sec" id="p"><div class="secno">§2 · 预训练 0 → 194,396</div>
<h2>五段：warmup 0.3h、early 2.6h、mid 11.4h、late 13.1h、tail 1.0h</h2>
<p class="lead">loss 5.274→2.284（段均），val 5.118→2.327；斜率从 −0.406 掉到 −0.028 nats/10k 步。tail 的 +0.0039 是平台，不是过拟合。</p>
""" + card("loss 与 val：两条曲线必须一起看", c_loss,
        "train 是 20 步窗口均值（噪声 ±0.05）；val 是 8 个固定窗口、262k token（噪声 ±0.005）。两条线在 20k 之后平行，val_gap 最大 0.104。",
        [("归谁", "整模型输出 / 固定验证集，不归属单个张量。"), ("怎么算", "train.py:877-907 / 829-843；val 用固定 starts，seed=1234。"),
         ("是否正常", "是。没有发散/台阶/NaN；末 5k 步 val +0.0039。"), ("机制", "warmup 学高频 → 幂律学句法/语义 → lr 衰减学长尾 → 平台。")]) + \
    card("val_gap：全程最大 0.104，末点 +0.024", c_gap,
        "负值出现在 2.5k（−0.056），因为训练窗口是随机窗口且含 20 步平均；不能把负值当泄漏。",
        [("归谁", "泛化间隙（val − train）。"), ("怎么算", "train.py:934；同一 step 的 val 减当前窗口 train。"),
         ("是否正常", "是。最大 0.104，末点 0.024；末段 val 走平而 train 仍降，是平台不是过拟合。"), ("机制", "小模型 + 单轮语料，容量不足以在 6.4B token 内过拟合。")]) + \
    card("lr：线性 warmup 2k → cosine 到 10%", c_lr,
        "面板 lr@N 实际是 get_lr(N−1)，因为先算 lr 再 step+=1。修正后 1943/1943 严格一致。",
        [("归谁", "优化器超参调度。"), ("怎么算", "train.py:489-493；6e-4 → 6e-5，warmup 2,000。"),
         ("是否正常", "是。warmup 在 2,000 步到峰值，之后单调降。"), ("机制", "warmup 防止早期大梯度破坏；cosine 让末段步长小，收敛更稳。")]) + \
    card("grad_norm：0.28 → 0.88，4 次越 1.0", c_gn,
        "红虚线 = 裁剪阈值 1.0；竖线 = 4 次 >1 的步（1,100 / 119,400 / 121,300 / 163,700），全部是孤立尖峰。",
        [("归谁", "优化器全局梯度（裁剪前 L2）。"), ("怎么算", "train.py:893；219 个张量 L2 的平方和开方。"),
         ("是否正常", "数值稳定（4/194,396 次裁剪），但趋势上升 +214%，需要解释。"), ("机制", "wte 被 wd 压小 → logits 变小 → CE 梯度变大；ln_f 放大 3.3× 补偿。相关 −0.958/+0.993。")]) + \
    card("梯度平方和占比：wte 34%→76%→63%", c_share,
        "开局 attention 主导（39%），20k 时 wte 达到 75.8%，末点 63%。v1 的“65.6%”只是 20k–150k 的快照。",
        [("归谁", "按张量类型分组的梯度平方和。"), ("怎么算", "每 200 步的 219 个 L2，平方后按组求和 / 总和。"),
         ("是否正常", "是。wte 占比高是共享词表的必然；24 block 合计 36.7%。"), ("机制", "embedding 稀疏梯度 + 16.8M 元素；矩阵梯度被摊薄。")])

    p2 = """<h3 class="sub" id="p-c">C 组 · 嵌入 / 位置 / 输出头：一场 3.3× 的拔河</h3>
<p class="lead2">wte 峰值 169.9（@10k）→ 96.4（末点，−43%）；ln_f 32.9 → 109.4（3.33×）；wpe 19.5 → 6.28。三条曲线同向耦合，是这次 run 最显著的结构漂移。</p>
""" + card("wte / wpe / ln_f 的权重范数", c_embed,
        "wte 与 lm_head 共享（model.py:118），所以它同时承担输入查表与输出投影；wd=0.1 只对 2D 矩阵生效，wte 被持续压小。",
        [("归谁", "C 组：词嵌入 + 输出头 + 最终归一化。"), ("怎么算", "张量 L2，每 500 步（eval 点）。"),
         ("是否正常", "方向可解释，幅度是本次最大：wte −43% from peak，ln_f 3.33×。"), ("机制", "wd 压 wte → logits 变小 → ln_f 增益补偿；代价是 grad_norm 升 3 倍、wte 动态范围变窄。")]) + \
    """<h3 class="sub" id="p-d">D 组 · 归一化增益：ln1 是 U 型，ln2 单调上升</h3>
<p class="lead2">ln1 末点 b0 0.86 / b16 58.3 / b23 21.0；ln2 从 b0 12.3 单调升到 b22 43.0。早层注意力被压到 b16 的 1.5%，但 b0 在 50k 见底后回升了 56%。</p>
""" + card("ln1 权重范数热力图（24 层 × 48 个时间点，log 色标）", heat_ln1,
        "每行相对自己的第一个时间点（1.0 = 未变）；颜色越深 = 相对增益越大。b0 整段最浅（−97%），b9–b19 变深（放大 1.3–1.8×），b20–b23 回落。",
        [("归谁", "D 组：24 个 pre-attention RMSNorm 增益。"), ("怎么算", "张量 L2，每 500 步。"),
         ("是否正常", "是。U 型 + b0 先崩后回升，b1 持续降到 4.32。"), ("机制", "早层注意力冗余 → 模型主动压小输入；b0 的回升与 lr 衰减同步。")]) + \
    card("ln1 逐层曲线（高亮 b0 / b1 / b16）", c_ln1,
        "b0：31.84→0.549（50k）→0.856（末点）；b1：31.88→4.32（仍在降）；b16：31.95→58.27（持续升）。",
        [("归谁", "同上。"), ("怎么算", "同上。"), ("是否正常", "b0 的回升说明“关掉”不是永久选择；b1 仍在坍缩。"), ("机制", "不同层对注意力的需求不同；b1 可能仍在被 MLP 替代。")]) + \
    card("ln2 逐层曲线（高亮 b0 / b1 / b22）", c_ln2,
        "ln2 从 b0 12.3 单调升到 b22 43.0、b23 41.1；与 ln1 的 U 型相反。",
        [("归谁", "24 个 pre-MLP 增益。"), ("怎么算", "同上。"), ("是否正常", "是。深层 MLP 前需要更大增益维持残差尺度。"), ("机制", "resid_scale=1/√24，深层残差累积更小，需要放大。")])

    p3 = """<h3 class="sub" id="p-e">E 组 · Attention：24 层权重范数收敛到 45–50</h3>
<p class="lead2">qkv 初始化 35.4 → 峰值 60–80（中段）→ 末点 45–50，24 层几乎重合；梯度 b0 最低 0.0108、b23 0.0174，中层 0.03–0.09。q_norm/k_norm 只有 64 维，不能与矩阵比 L2。</p>
""" + card("qkv 权重范数：24 层从分散到收敛", c_qkv,
        "初始化都在 35 左右；中段各层分散（40–80）；末点收敛到 45–50。wd 与梯度共同作用的结果，不是单层异常。",
        [("归谁", "E 组：每层 1024→3072 的融合投影。"), ("怎么算", "张量 L2，每 500 步。"),
         ("是否正常", "是。没有爆炸/归零；层间差异 <12%。"), ("机制", "早期各层学习速度不同 → 范数分散；后期 wd 主导 → 收敛到同一尺度。")]) + \
    card("qkv 梯度：b0 在 10k 见底后回升", c_qkvg,
        "b0 从 0.196（@200）降到 0.010（@10k），末点 0.0108；b1 从 0.177 降到 0.010，再升到 0.035。",
        [("归谁", "E 组梯度。"), ("怎么算", "张量梯度 L2，每 200 步。"),
         ("是否正常", "是。b0 的梯度仍是最低，说明注意力没被完全关闭但贡献很小。"), ("机制", "ln1 增益压小 → 输入小 → 梯度小；b1 的回升说明它在接管。")])

    p4 = """<h3 class="sub" id="p-f">F 组 · MLP：参数 63.7%，梯度只占 24.3%</h3>
<p class="lead2">24 层 w3 末点梯度 b8 0.2185 最高、b23 0.1205，其余 0.03–0.07。b8 从 0.0159（@10k）持续升到 0.2185，是唯一明显偏离的层；权重范数没有异常（47.7）。</p>
""" + card("w3 末点梯度（24 层）", c_w3,
        "红柱 = b8 / b23。b8 的梯度是同类中位数的约 4 倍；没有对应的权重异常，所以更像“补偿”而不是“爆炸”。",
        [("归谁", "F 组：SwiGLU 下投影（2816→1024）。"), ("怎么算", "张量梯度 L2，末点 194,396。"),
         ("是否正常", "b8 温和偏离；其余 23 层 0.03–0.07，正常。"), ("机制", "可能是长尾记忆层；没有消融，不能断言。")])

    p5 = """<h3 class="sub" id="p-env">环境：GPU 是唯一瓶颈，显存口径有两处坑</h3>
""" + card("吞吐：warmup 后平台 63.5k tok/s", c_tok,
        "均值 63.5k，max 64.5k@45.5k；step_s 0.514；data_ms 只占 0.37%。",
        [("归谁", "H 组（环境）。"), ("怎么算", "tok_per_s 是 EMA，step_s 是墙钟/步，data_ms 是 loader 等待。"),
         ("是否正常", "是。平台 ±2%，无台阶。"), ("机制", "GPU 利用率 97.1%，数据管线不是瓶颈。")]) + \
    card("data_ms：均值 1.9 ms，最大 35 ms@600", c_data,
        "占步时 0.37%；600 步的 35 ms 是启动期的单次抖动。",
        [("归谁", "数据管线。"), ("怎么算", "train.py:909。"), ("是否正常", "是。"), ("机制", "memmap + pinned buffer 复用，host 等待极低。")]) + \
    card("显存四条线：live 恒定、peak 恒定", c_mem,
        "设备 27.0 GB、reserved 26.4 GB、peak 25.16 GB、live 5.006 GB。live 与 peak 都是口径缺陷，不能回答“激活占多少”。",
        [("归谁", "I 组（显存）。"), ("怎么算", "train.py:915-921；mem_get_info / allocated / reserved / max_allocated。"),
         ("是否正常", "数值正常，但 live/peak 的采样点不对。"), ("机制", "live 在 zero_grad 后采样；peak 是启动/编译峰值。")]) + \
    card("GPU 利用率：97.1%，无热降频", c_gpu,
        "温度均值 70.2°C（max 74），功耗 484 W（max 554 W），无降频。",
        [("归谁", "J 组（Comet agent）。"), ("怎么算", "与 trainer 无关的后台采样。"), ("是否正常", "是。"), ("机制", "GPU-bound；0 值出现在启动/结束。")])

    p6 = """<h3 class="sub">文本样本：单次采样，不能当质量判据</h3>
""" + card("sample 的 distinct-3 比例", c_samples,
        "末步样本 0.255（重复循环），但 144k/149k 也出现过 0.152/0.171；这不是末期退化，是 temperature 0.8 的单次采样。",
        [("归谁", "文本输出（整模型）。"), ("怎么算", "每 500 步生成 120 token；distinct-3 = 唯一三元组/总三元组。"),
         ("是否正常", "波动大，单点不可判。"), ("机制", "高温采样 + top_k=40，短序列容易落入重复循环；要判质量看 val 和固定探针。")])

    p7 = """<h3 class="sub" id="p-id">恒等式：7/7 通过</h3>
<table class="tbl"><thead><tr><th>恒等式</th><th>结果</th></tr></thead><tbody>
<tr><td>ppl = exp(min(loss,20))</td><td>1943/1943</td></tr>
<tr><td>tokens = step × 32768</td><td>1943/1943</td></tr>
<tr><td>epoch = tokens / 6,367,743,703</td><td>1943/1943</td></tr>
<tr><td>lr = warmup + cosine（用 step−1）</td><td>1943/1943</td></tr>
<tr><td>best_val = cummin(val_loss)</td><td>389/389</td></tr>
<tr><td>√Σ(逐层 L2)² = grad_norm</td><td>30 点最大误差 6.1e-7</td></tr>
<tr><td>vram_peak 恒定</td><td>1,944 点 1 个值</td></tr>
</tbody></table>
<p class="lead2">末步 194,396 的逐层和 0.8454 vs 全局 0.8751 是采样边界（差 3.4%），其余 30 个抽样点完全一致；引用末点分解时用 194,200/194,300 对齐。</p>
</section>"""

    s = """
<section class="sec" id="s"><div class="secno">§3 · SFT 0 → 8,883</div>
<h2>一个 epoch 完成适配，第二个 epoch 开始复述</h2>
<p class="lead">val_base 2.29596 → best 1.83859@2,800（−19.9%）；5,922 步（epoch 2 起点）train 30 步内从 1.44 掉到 1.04，val 200 步内从 1.8418 涨到 1.9193；final 1.9462。</p>
""" + card("train 与 val：前 2,800 步是适配，5,922 后是相变", c_sloss,
        "train 是 10 步窗口的 masked CE；val 是 32 批固定验证集（574,647 token）。两条线在 2,800 后分叉，5,922 处 train 断崖、val 台阶。",
        [("归谁", "整模型输出 + 固定验证集。"), ("怎么算", "instruct.py:826-907；masked CE 只算 assistant token。"),
         ("是否正常", "前半段正常；后半段过拟合（train 崩、val 升）。"), ("机制", "第 2 次见同一批样本 → 逐样本记忆；小数据多 epoch 的典型形态。")]) + \
    """<h3 class="sub" id="s-b">Epoch 2 的相变：不是渐变</h3>
""" + card("5,400–6,300 步放大：train 断崖 + val 台阶", c_zoom,
        "train @5,920=1.4353 → @5,930=1.0621 → @5,950=0.8779；val @5,800=1.8418 → @6,000=1.9193。30 步掉 0.37 nats，200 步涨 0.078。",
        [("归谁", "目标函数（train/val）。"), ("怎么算", "同上的窗口/固定验证集。"),
         ("是否正常", "异常但可解释：epoch 2 起点，样本第二次出现。"), ("机制", "记忆主导；不是数据泄漏，但没有 1-epoch 对照，严格说仍是推断。")]) + \
    card("val_delta：相对 base 最好 −0.457", c_sdelta,
        "开训即负（−0.295@200），2,800 到 −0.457，final −0.350；这条线是“SFT 有没有用”的唯一数字。",
        [("归谁", "SFT 基线差。"), ("怎么算", "instruct.py:900；val_loss − val_base。"),
         ("是否正常", "是。全程为负；后段回升是过拟合。"), ("机制", "base 在同一验证集上的 masked CE 是 2.29596。")]) + \
    card("val_gap：末点 0.821", c_sgap,
        "max 1.1427@8,400，min −0.2416@2,200；负值来自 train 窗口的桶混合，不是泄漏。",
        [("归谁", "泛化间隙。"), ("怎么算", "instruct.py:902。"), ("是否正常", "后段剪刀差扩大，符合过拟合。"), ("机制", "train 记忆、val 不改善。")]) + \
    """<h3 class="sub" id="s-c">优化器：grad_norm 比预训练高一个量级</h3>
""" + card("grad_norm：中位数 2.61，max 7.91@1,690", c_sgn,
        "10 个点 >5；2,800 附近 4.75 的峰与 best 同步；没有持续 >10 的发散。",
        [("归谁", "优化器全局梯度。"), ("怎么算", "instruct.py:820。"),
         ("是否正常", "是。SFT 的 masked CE 地形更陡；wd=0、lr 5e-5。"), ("机制", "只有 assistant token 计分 → 梯度集中；warmup 期最大。")]) + \
    """<h3 class="sub" id="s-d">结构改动：embedding 动了 4.5%，矩阵只动 0.5%</h3>
<p class="lead2">wte −4.46%、wpe +7.30%、ln_f +1.74%；24 层 qkv/proj/mlp 范数 +0.5%–1.0%。但梯度在早层 attention 放大 3–28 倍：b0.qkv 0.038→0.208→0.156，b1 0.115→0.994→0.209。</p>
""" + card("SFT 权重范数变化：两端 10 个张量", c_movers,
        "红/绿条是相对 base（pretrain step 189,500）的百分比变化；wte 是唯一显著为负的，wpe/ln_f 为正。",
        [("归谁", "C/D/E/F 组的 219 个张量。"), ("怎么算", "(SFT 末点 L2 / base L2) − 1，每 500/50 步。"),
         ("是否正常", "幅度小；但范数不变 ≠ 方向不变。"), ("机制", "SFT 主要改 embedding/位置表/输出尺度；矩阵可能在旋转。")]) + \
    card("SFT 的 qkv 梯度热力图（24 层 × 48 点，log 色标）", c_sheat,
        "每行一层，颜色深 = per-element 梯度大。b0–b2 在 2,800 附近明显变深，随后回落；b8 全程偏深。",
        [("归谁", "E 组梯度（per-element RMS）。"), ("怎么算", "grad L2 / √numel，每 50 步。"),
         ("是否正常", "早层被重新激活，是 SFT 的正常现象。"), ("机制", "预训练压小 b0 ln1；SFT 要改行为，必须先打开它。")]) + \
    card("分桶 masked CE：6 个桶都降", c_bucket,
        "桶间不可直接比（长度/内容不同）；同桶内 128 从 2.93 降到 0.89，1024 从 2.32 降到 1.11。",
        [("归谁", "G 组（按长度桶）。"), ("怎么算", "instruct.py:870-872；窗口内该桶的 microbatch 均值。"),
         ("是否正常", "是。6 个桶全部下降。"), ("机制", "分桶打包把 padding 降到 27%，各长度段都能学。")]) + \
    card("吞吐：槽位 48k/s、有效 35.7k/s、监督 18.3k/s", c_stok,
        "三者不可混用，差 2–3 倍；7,580 步有一次 0.70 s 的慢窗口（主机抖动）。",
        [("归谁", "H 组（环境）。"), ("怎么算", "instruct.py:851-854；分母是窗口墙钟。"),
         ("是否正常", "是。平台稳定，除单次慢窗口。"), ("机制", "桶宽越宽，padding 越少，有效吞吐越高。")]) + \
    card("批几何：pad 27%、sup 32%", c_geo,
        "pad_frac 0.126–0.354，sup_frac 0.218–0.449；batch_width 在 6 个桶间跳。",
        [("归谁", "G 组（批几何）。"), ("怎么算", "instruct.py:863-865。"),
         ("是否正常", "是。分桶打包的正常波动。"), ("机制", "宽桶行数少、窄桶行数多；padding 随桶宽变化。")])

    x = """<section class="sec" id="x"><div class="secno">§4 · 跨阶段</div>
<h2>SFT 改的是“接口”，预训练改的是“表征”</h2>
""" + card("同一张量在 SFT 里被放大多少：qkv 梯度倍数", c_ratio,
        "SFT @2,800 的 qkv 梯度 / 预训练末点。b0 19×、b1 28×、b2 18×；b8 8×；b16–b23 约 5–7×。早层被放大得最多，但不是唯一被放大的。",
        [("归谁", "E 组（24 层 qkv）。"), ("怎么算", "两层梯度 L2 的比值，同一步对齐。"),
         ("是否正常", "是。预训练把 b0 ln1 压到 0.86，SFT 要改行为就必须先打开它。"), ("机制", "梯度大不等于位移大；范数只动了 0.6%，大部分被 Adam 和小 lr 吸收。")]) + \
    """<h3 class="sub" id="x2">结论与动作</h3>
<table class="tbl"><thead><tr><th>#</th><th>判断</th><th>证据</th><th>动作</th></tr></thead><tbody>
<tr><td>1</td><td>预训练健康，但 wd/ln_f 拔河</td><td>wte 峰值 169.9→96.4；ln_f 3.33×；grad_norm +214%；相关 −0.958/+0.993</td><td>下一次 A/B：wte 移出 wd</td></tr>
<tr><td>2</td><td>b0 注意力被抑制，不是停机</td><td>b0.ln1 0.86（末点），从 0.549 回升；qkv 梯度 0.0108 仍非零</td><td>不要直接删层；要消融</td></tr>
<tr><td>3</td><td>SFT 3 epoch 过量</td><td>best 0.95 epoch；epoch 2 起点 train 1.44→1.04，val 1.84→1.92</td><td>只跑 1 epoch / early stop</td></tr>
<tr><td>4</td><td>SFT 发行用 best</td><td>best 1.8386 vs final 1.9462（+0.108）</td><td>导出 best.pt</td></tr>
<tr><td>5</td><td>显存口径有坑</td><td>vram_live 恒 5.006；vram_peak 恒 25.16</td><td>采样挪到 backward 后</td></tr>
<tr><td>6</td><td>评测缺口</td><td>只有 4 条轮转探针；val 单一验证集</td><td>建 ≥50 条固定指令集</td></tr>
</tbody></table>
<div class="warn"><b>边界</b>：范数不变 ≠ 方向不变；b8 的“记忆层”与 epoch 2 的“记忆”都是机制解释，没有消融；文本样本是单次采样，不能判质量。</div>
</section>"""

    foot = """
<footer><a href="README.md">audit/README.md</a> · Lyra 326M · audit 2026-12-08 · pretrain a32d85842（194,396 步）· SFT 75e55f773（8,883 步）<br>
数据：Comet get-all 全量拉取（988 条指标 / 500,185 点）+ 训练 stdout + sft_summary.json。逐指标清单见 pretrain/data/inventory.csv 与 sft/data/inventory.csv。
<br>生成本页：python3 audit/tools/render.py；正文：<a href="pretrain/analysis.md">pretrain/analysis.md</a> · <a href="sft/analysis.md">sft/analysis.md</a></footer>"""

    html_doc = "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" \
        "<title>Lyra 326M · 预训练与 SFT 逐指标审计</title><style>" + CSS + "</style></head><body><div class='shell'>" \
        "<aside><div class='brand'>LYRA · AUDIT</div><div class='sub'>988 metrics · 500k points<br>2026-12-08</div><nav>" + toc() + "</nav></aside>" \
        "<main>" + hero + s0 + s1 + p + p2 + p3 + p4 + p5 + p6 + p7 + s + x + foot + "</main></div></body></html>"
    open(OUT, "w", encoding="utf-8").write(html_doc)
    print("wrote", OUT, len(html_doc), "bytes")

if __name__ == "__main__":
    main()

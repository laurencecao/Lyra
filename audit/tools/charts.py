# -*- coding: utf-8 -*-
"""Tiny dependency-free SVG chart renderer for the Lyra report."""
import math

INK = "#16202a"
MUTED = "#61707e"
GRID = "#e2e7e4"
ACCENT = "#0f6d6a"
WARN = "#a8690f"
BAD = "#a3342b"


def _nice(v, up=True):
    if v <= 0:
        return 1.0
    e = math.floor(math.log10(v))
    f = v / (10 ** e)
    for c in ([1, 2, 2.5, 5, 10] if up else [10, 5, 2.5, 2, 1]):
        if (c >= f) == up:
            return c * (10 ** e)
    return 10 * (10 ** e)


def _ticks(lo, hi, n=4):
    span = hi - lo
    if span <= 0:
        span = abs(hi) or 1.0
    step = _nice(span / n, True)
    start = math.floor(lo / step) * step
    out = []
    v = start
    while v <= hi + step * 1e-9 and len(out) < 12:
        if v >= lo - step * 1e-9:
            out.append(v)
        v += step
    return out


def fmt_num(v, unit=""):
    if v is None:
        return "—"
    a = abs(v)
    if a == 0:
        return "0" + unit
    if a >= 1e9:
        return f"{v/1e9:.3g}B" + unit
    if a >= 1e6:
        return f"{v/1e6:.3g}M" + unit
    if a >= 1e4:
        return f"{v/1e3:.3g}k" + unit
    if a >= 100:
        return f"{v:.0f}" + unit
    if a >= 10:
        return f"{v:.1f}" + unit
    if a >= 1:
        return f"{v:.2f}" + unit
    if a >= 0.01:
        return f"{v:.3f}" + unit
    if a >= 1e-4:
        return f"{v:.4f}" + unit
    return f"{v:.2e}" + unit


def line_chart(x, y, *, w=880, h=250, ylabel="", xlabel="optimizer step",
               log=False, color=ACCENT, band=None, annotate_last=True,
               yfmt=None, xfmt=None, clips=(), href=None):
    """Return an inline <svg> string. x,y are equal-length lists."""
    pairs = sorted(zip(x, y))
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    if log:
        ys_plot = [math.log10(max(v, 1e-12)) for v in ys]
    else:
        ys_plot = list(ys)
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys_plot), max(ys_plot)
    rng = y1 - y0
    pad = rng * 0.08 if rng > 1e-12 else max(abs(y1) * 0.004, 1e-9)
    y0, y1 = y0 - pad, y1 + pad
    yt = _ticks(y0, y1, 4)
    ylabels = [fmt_num(10 ** t if log else t, "") for t in yt]
    maxlen = max(len(x) for x in ylabels) if ylabels else 4
    pl = max(50, 20 + int(maxlen * 6.2) + 8)
    pr, pt, pb = 22, 18, 34
    iw, ih = w - pl - pr, h - pt - pb

    def sx(v):
        return pl + (v - x0) / (x1 - x0 or 1) * iw

    def sy(v):
        return pt + ih - (v - y0) / (y1 - y0 or 1) * ih

    out = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" preserveAspectRatio="xMidYMid meet">']
    # y grid
    for t, lab in zip(yt, ylabels):
        yy = sy(t)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{pl-8}" y="{yy+4:.1f}" text-anchor="end" class="ax">{lab}</text>')
    # x grid
    for t in _ticks(x0, x1, 5):
        xx = sx(t)
        out.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt+ih}" stroke="{GRID}" stroke-width="1" stroke-dasharray="2 4"/>')
        out.append(f'<text x="{xx:.1f}" y="{pt+ih+18}" text-anchor="middle" class="ax">{fmt_num(t, "")}</text>')
    # band
    if band:
        bx0, bx1 = band
        if bx1 > x0:
            bx0 = max(bx0, x0)
            out.append(f'<rect x="{sx(bx0):.1f}" y="{pt}" width="{max(1, sx(min(bx1, x1)) - sx(bx0)):.1f}" height="{ih}" fill="#0f6d6a" opacity="0.055"/>')
    # path
    pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xs, ys_plot))
    out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>')
    # clips vertical markers
    for c in clips:
        if x0 <= c <= x1:
            out.append(f'<line x1="{sx(c):.1f}" y1="{pt}" x2="{sx(c):.1f}" y2="{pt+ih}" stroke="{BAD}" stroke-width="1" opacity="0.5" stroke-dasharray="3 3"/>')
    # horizontal reference line
    if href is not None and y0 <= href <= y1:
        hy = sy(href)
        out.append(f'<line x1="{pl}" y1="{hy:.1f}" x2="{w-pr}" y2="{hy:.1f}" stroke="{WARN}" stroke-width="1" stroke-dasharray="5 4" opacity="0.8"/>')
        out.append(f'<text x="{w-pr-4}" y="{hy-4:.1f}" text-anchor="end" class="ax" fill="{WARN}">{href:g}</text>')
    # last point
    if annotate_last:
        lx, ly = sx(xs[-1]), sy(ys_plot[-1])
        out.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.4" fill="{color}"/>')
        lab = yfmt(ys[-1]) if yfmt else fmt_num(ys[-1])
        anchor = "end" if lx > w * 0.7 else "start"
        dx = -8 if anchor == "end" else 8
        dy = 16 if ly < pt + ih * 0.5 else -10
        out.append(f'<text x="{lx+dx:.1f}" y="{ly+dy:.1f}" text-anchor="{anchor}" class="last">{lab}</text>')
    # min/max markers
    imin = min(range(len(ys_plot)), key=lambda i: ys_plot[i])
    imax = max(range(len(ys_plot)), key=lambda i: ys_plot[i])
    if xs[imin] != xs[-1] or ys[imin] != ys[-1]:
        out.append(f'<circle cx="{sx(xs[imin]):.1f}" cy="{sy(ys_plot[imin]):.1f}" r="2.6" fill="#fff" stroke="{color}" stroke-width="1.4"/>')
    # axis labels
    out.append(f'<text x="{pl+iw/2:.0f}" y="{h-4}" text-anchor="middle" class="axl">{xlabel}</text>')
    if ylabel:
        out.append(f'<text x="12" y="{pt+ih/2:.0f}" text-anchor="middle" class="axl" transform="rotate(-90 12 {pt+ih/2:.0f})">{ylabel}</text>')
    out.append("</svg>")
    return "".join(out)


def bar_chart(labels, values, *, w=420, h=190, color=ACCENT, ref=None, ylabel="", hi=None):
    """Vertical bars across 24 layers; highlights outliers via hi (index set)."""
    pl, pr, pt, pb = 42, 10, 22, 30
    iw, ih = w - pl - pr, h - pt - pb
    vmax = max(values)
    vmin = min(0, min(values))
    def sy(v):
        return pt + ih - (v - vmin) / (vmax - vmin or 1) * ih
    bw = iw / len(values) * 0.68
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" preserveAspectRatio="xMidYMid meet">']
    for t in _ticks(vmin, vmax, 3):
        yy = sy(t)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{pl-6}" y="{yy+3.5:.1f}" text-anchor="end" class="ax">{fmt_num(t)}</text>')
    step = iw / len(values)
    for i, v in enumerate(values):
        x = pl + step * (i + 0.16)
        c = BAD if (hi and i in hi) else color
        out.append(f'<rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw:.1f}" height="{max(0, sy(vmin)-sy(v)):.1f}" fill="{c}" opacity="{1.0 if (hi and i in hi) else 0.78}"/>')
    if ref is not None:
        yy = sy(ref)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="{WARN}" stroke-width="1" stroke-dasharray="4 3"/>')
    for i in range(0, len(values), 4):
        out.append(f'<text x="{pl+step*(i+0.5):.1f}" y="{pt+ih+15}" text-anchor="middle" class="ax">b{i}</text>')
    out.append(f'<text x="{pl+iw/2:.0f}" y="{h-2}" text-anchor="middle" class="axl">{ylabel}</text>')
    out.append("</svg>")
    return "".join(out)


def strip_chart(series_list, *, w=880, h=230, log=False, colors=None, labels=None,
                xlabel="optimizer step", ylabel=""):
    """Multiple series on shared axes (used for grouped comparisons)."""
    colors = colors or [ACCENT, WARN, BAD, "#5a4fcf"]
    pl, pr, pt, pb = 54, 22, 18, 34
    iw, ih = w - pl - pr, h - pt - pb
    xs_all = [v for s in series_list for v in s[0]]
    x0, x1 = min(xs_all), max(xs_all)
    allv = [v for s in series_list for v in s[1]]
    ys_plot = lambda v: math.log10(max(v, 1e-12)) if log else v
    y0 = min(ys_plot(v) for v in allv)
    y1 = max(ys_plot(v) for v in allv)
    pad = (y1 - y0) * 0.08 or 1
    y0, y1 = y0 - pad, y1 + pad
    def sx(v): return pl + (v - x0) / (x1 - x0 or 1) * iw
    def sy(v): return pt + ih - (v - y0) / (y1 - y0 or 1) * ih
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" preserveAspectRatio="xMidYMid meet">']
    for t in _ticks(y0, y1, 4):
        yy = sy(t)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{pl-8}" y="{yy+4:.1f}" text-anchor="end" class="ax">{fmt_num(10**t if log else t)}</text>')
    for t in _ticks(x0, x1, 5):
        if t < x0:
            continue
        xx = sx(t)
        out.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt+ih}" stroke="{GRID}" stroke-dasharray="2 4"/>')
        out.append(f'<text x="{xx:.1f}" y="{pt+ih+18}" text-anchor="middle" class="ax">{fmt_num(t)}</text>')
    for i, (sx_, sy_) in enumerate(series_list):
        pts = " ".join(f"{sx(a):.1f},{sy(ys_plot(b)):.1f}" for a, b in zip(sx_, sy_))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i%len(colors)]}" stroke-width="1.6"/>')
    # legend (white plate so it never sits on top of a line)
    if labels:
        lx = pl + 6
        total = sum(24 + len(lab) * 7.4 for lab in labels) + 8
        out.append(f'<rect x="{lx-4}" y="{pt+1}" width="{total}" height="18" fill="#ffffff" opacity="0.88"/>')
        for i, lab in enumerate(labels):
            out.append(f'<rect x="{lx}" y="{pt+7}" width="14" height="3" fill="{colors[i%len(colors)]}"/>')
            out.append(f'<text x="{lx+20}" y="{pt+13}" class="ax">{lab}</text>')
            lx += 24 + len(lab) * 7.4
    out.append(f'<text x="{pl+iw/2:.0f}" y="{h-4}" text-anchor="middle" class="axl">{xlabel}</text>')
    if ylabel:
        out.append(f'<text x="12" y="{pt+ih/2:.0f}" text-anchor="middle" class="axl" transform="rotate(-90 12 {pt+ih/2:.0f})">{ylabel}</text>')
    out.append("</svg>")
    return "".join(out)

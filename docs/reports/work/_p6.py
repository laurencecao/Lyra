# -*- coding: utf-8 -*-
p = "charts.py"
s = open(p, encoding="utf-8").read()

# dynamic left padding based on widest tick label
old = '''    pl, pr, pt, pb = 54, 22, 18, 34
    iw, ih = w - pl - pr, h - pt - pb
    pairs = sorted(zip(x, y))'''
new = '''    pairs = sorted(zip(x, y))'''
assert old in s
s = s.replace(old, new)

old = '''    pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xs, ys_plot))'''
new = '''    pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xs, ys_plot))'''
assert old in s

# insert y-tick computation before pl assignment: restructure by computing y first
old = '''    y0, y1 = y0 - pad, y1 + pad

    def sx(v):'''
new = '''    y0, y1 = y0 - pad, y1 + pad
    yt = _ticks(y0, y1, 4)
    ylabels = [fmt_num(10 ** t if log else t, "") for t in yt]
    maxlen = max(len(x) for x in ylabels) if ylabels else 4
    pl = max(50, 20 + int(maxlen * 6.2) + 8)
    pr, pt, pb = 22, 18, 34
    iw, ih = w - pl - pr, h - pt - pb

    def sx(v):'''
assert old in s
s = s.replace(old, new)

old = '''    for t in _ticks(y0, y1, 4):
        yy = sy(t)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lab = fmt_num(10 ** t if log else t, "")
        out.append(f'<text x="{pl-8}" y="{yy+4:.1f}" text-anchor="end" class="ax">{lab}</text>')'''
new = '''    for t, lab in zip(yt, ylabels):
        yy = sy(t)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{pl-8}" y="{yy+4:.1f}" text-anchor="end" class="ax">{lab}</text>')'''
assert old in s
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("charts pl dynamic ok")

# readout precision: tiny numbers -> scientific
p = "common.py"
s = open(p, encoding="utf-8").read()
old = '''        if m < 1e-3:
            return f"{v:.2e}" + unit'''
new = '''        if m < 1e-2:
            return f"{v:.2e}" + unit'''
assert old in s
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("precision ok")

# -*- coding: utf-8 -*-
import re

# 1) bar chart top padding
p = "charts.py"
s = open(p, encoding="utf-8").read()
old = "    pl, pr, pt, pb = 42, 10, 14, 30"
new = "    pl, pr, pt, pb = 42, 10, 22, 30"
assert old in s
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("bar padding ok")

# 2) val_loss card: streak count + wording
p = "cards_core.py"
s = open(p, encoding="utf-8").read()
old = "189 个点里 31 次上升，<strong>最大单点回升 +0.008</strong>，最长连续不降 3 点——没有出现“平台”。"
new = "189 个点里 31 次上升，<strong>最大单点回升 +0.008</strong>；最长连续不改善是 5 个点（2,500 步 ≈ 82M token），且那一段的累计涨幅也只有 +0.007——没有出现“平台”。"
assert old in s
s = s.replace(old, new)

old = "<p>前 20k 均值约 +0.01、最后 20k 均值约 +0.03，有极缓慢的扩大，但幅度小于噪声带，<strong>不足以判过拟合</strong>。真正的判据是“连续 20 个评估点都在上升”，这里没有。</p>"
new = "<p>分段均值几乎不动：前 40k 为 <strong>+0.025</strong>、最后 34k 为 <strong>+0.030</strong>、全期 +0.027。“缓慢扩大”只有 0.005，远小于噪声带（±0.01），<strong>不足以判过拟合</strong>。真正的判据是“连续 20 个评估点都在上升”，这里最长只有 5 个。</p>"
assert old in s
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("gap text ok")

# 3) vram_reserved early oscillation
p = "cards_ops.py"
s = open(p, encoding="utf-8").read()
old = "<p>这些块来自 compile/autotune 与首次 forward 的大块申请（见 <code>vram_peak</code>），之后被保留复用。"
new = "<p>前 2,000 步它还在 25.4 / 26.4 之间来回跳两次（compile 每次 graph capture 都要一遍池子），8k 之后完全稳定，只剩一次 26.43 的抬升。这些块来自 compile/autotune 与首次 forward 的大块申请（见 <code>vram_peak</code>），之后被保留复用。"
assert old in s
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("vram text ok")

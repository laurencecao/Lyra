# -*- coding: utf-8 -*-
"""Shared data loaders and HTML helpers."""
import json, csv, math, os
import charts

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "data.json")))
CURVES = DATA["curves"]
LAYER_CURVES = DATA["layer_curves"]
LYRA = "/Users/laurence/Downloads/lyra_data"
ROWS = {r["NAME"]: r for r in csv.DictReader(open(os.path.join(LYRA, "medium-5090-b32-1206-1419_metrics.csv")))}
HYPER = json.load(open(os.path.join(LYRA, "medium-5090-b32-1206-1419_hyper_parameters.json")))


def S(name):
    c = CURVES[name]
    return list(zip(c["x"], c["y"]))


def YS(name):
    return CURVES[name]["y"], CURVES[name]["x"]


def fmt(v, unit=""):
    return charts.fmt_num(v, unit)


def readout(name, unit="", decimals=None):
    x, y = CURVES[name]["x"], CURVES[name]["y"]
    imin = min(range(len(y)), key=lambda i: y[i])
    imax = max(range(len(y)), key=lambda i: y[i])
    m = max(abs(v) for v in y) or 1.0
    def f(v):
        if decimals is not None:
            return f"{v:,.{decimals}f}" + unit
        if m >= 1e5:
            return fmt(v, unit)
        if m < 1e-2:
            return f"{v:.2e}" + unit
        d = max(0, min(4, 3 - math.floor(math.log10(m))))
        return f"{v:,.{d}f}" + unit
    cells = [
        ("首值", f(y[0]), f"step {x[0]:,}"),
        ("末值", f(y[-1]), f"step {x[-1]:,}"),
        ("最小", f(y[imin]), f"step {x[imin]:,}"),
        ("最大", f(y[imax]), f"step {x[imax]:,}"),
        ("点数", f"{len(y)}", "导出点"),
    ]
    return '<div class="readout">' + "".join(
        f'<div><span>{k}</span><b>{v}</b><i>{s}</i></div>' for k, v, s in cells) + "</div>"


CHIP = {"ok": ("正常", "ok"), "watch": ("注意", "watch"), "issue": ("异常", "issue"), "info": ("口径", "info")}


def card(cid, name, en, status, lead, svg, q, note="", decimals=None):
    label, cls = CHIP[status]
    qhtml = "".join(
        f'<section><h4>{h}</h4>{body}</section>' for h, body in q)
    nhtml = f'<p class="note">{note}</p>' if note else ""
    return f'''
<article class="card" id="{cid}">
  <header class="chead">
    <div>
      <h3><code>{name}</code> <span class="en">{en}</span></h3>
      <p class="lead">{lead}</p>
    </div>
    <span class="chip {cls}">{label}</span>
  </header>
  {readout(name, decimals=decimals) if name in CURVES else ""}
  <figure>{svg}</figure>
  {nhtml}
  <div class="qa">{qhtml}</div>
</article>'''


def p(text):
    return f"<p>{text}</p>"


def kv_table(rows, head):
    th = "".join(f"<th>{h}</th>" for h in head)
    tb = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="tbl"><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>'

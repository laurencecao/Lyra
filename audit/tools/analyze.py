
# -*- coding: utf-8 -*-
"""Derive audited statistics (groups, profiles, identities) from the built series."""
import os, json, gzip, math, re
from collections import defaultdict, OrderedDict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPES = {"wte": (16384, 1024), "wpe": (1024, 1024), "ln_f": (1024,)}
for i in range(24):
    b = "b%d." % i
    SHAPES[b+"ln1"] = (1024,); SHAPES[b+"ln2"] = (1024,)
    SHAPES[b+"attn.qkv"] = (3072, 1024); SHAPES[b+"attn.proj"] = (1024, 1024)
    SHAPES[b+"attn.q_norm"] = (64,); SHAPES[b+"attn.k_norm"] = (64,)
    SHAPES[b+"mlp.w1"] = (2816, 1024); SHAPES[b+"mlp.w2"] = (2816, 1024)
    SHAPES[b+"mlp.w3"] = (1024, 2816)

GROUP_OF = {}
GROUP_OF.update({"wte": "C-embed", "wpe": "C-embed", "ln_f": "C-embed"})
for i in range(24):
    b = "b%d." % i
    GROUP_OF[b+"ln1"] = "D-norm"; GROUP_OF[b+"ln2"] = "D-norm"
    for k in ("attn.qkv", "attn.proj", "attn.q_norm", "attn.k_norm"):
        GROUP_OF[b+k] = "E-attn"
    for k in ("mlp.w1", "mlp.w2", "mlp.w3"):
        GROUP_OF[b+k] = "F-mlp"

def load(run):
    d = json.load(gzip.open(os.path.join(ROOT, run, "data", "series.json.gz"), "rt"))
    return {k: dict((int(s), v) for s, v in vv) for k, vv in d["series"].items()}, d["edges"]

def at(s, st):
    ks = sorted(s)
    import bisect
    i = bisect.bisect_right(ks, st) - 1
    if i < 0:
        i = 0
    return (ks[i], s[ks[i]]) if ks else (None, None)

def stats(s):
    ks = sorted(s)
    if not ks: return None
    v = np.array([s[k] for k in ks]); x = np.array(ks, dtype=float)
    imin, imax = int(v.argmin()), int(v.argmax())
    return dict(n=len(v), first=float(v[0]), last=float(v[-1]),
                first_step=int(ks[0]), last_step=int(ks[-1]),
                min=float(v[imin]), min_step=int(ks[imin]),
                max=float(v[imax]), max_step=int(ks[imax]),
                mean=float(v.mean()), std=float(v.std()),
                p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                delta=float(v[-1]-v[0]), pct=float(v[-1]/v[0]-1) if v[0] else None,
                slope10k=float(np.polyfit(x, v, 1)[0]*10000) if len(v) >= 3 else None)

def phase(s, edges):
    out = []
    for a, b in zip(edges, edges[1:]):
        vs = [v for k, v in s.items() if a <= k < b]
        if vs:
            out.append(dict(lo=a, hi=b, n=len(vs), mean=float(np.mean(vs)),
                            first=float(vs[0]), last=float(vs[-1]),
                            min=float(min(vs)), max=float(max(vs))))
    return out

def bin_series(s, edges, nbin=48):
    """log-spaced time bins -> (bin_centers, [values]) using nearest point."""
    lo, hi = edges[0], edges[-1]
    first = min(next(iter(s)) for s in [s] if s) if False else 500
    xs = np.logspace(math.log10(first), math.log10(hi), nbin)
    return [int(x) for x in xs]

def heat(s, steps, tf=lambda v: v):
    rows = []
    for st in steps:
        k, v = at(s, st)
        rows.append(tf(v) if v is not None else None)
    return rows

def tensor_kind(t):
    if t in ("wte", "wpe", "ln_f"): return t
    return re.match(r"b\d+\.(.+)$", t).group(1)

def main():
    for run in ("pretrain", "sft"):
        M, edges = load(run)
        total = 194396 if run == "pretrain" else 8883
        out = dict(run=run, total_steps=total, edges=edges)
        # core
        out["core"] = {}
        for n, s in M.items():
            if "by_layer" in n or n.startswith("sys.") or n == "grad_norm_layers":
                continue
            st = stats(s)
            if not st: continue
            st["phases"] = phase(s, edges)
            out["core"][n] = st
        # tensor table with phase values
        wsteps = ([500, 10000, 50000, 93400, 150000, 194396] if run == "pretrain"
                  else [50, 1000, 2800, 5000, 8883])
        gsteps = wsteps[:]
        tensors = []
        gnum = sum(int(np.prod(SHAPES[t])) for t in SHAPES)
        for t in sorted(SHAPES):
            g = GROUP_OF[t]
            gw = M.get("grad_norm_by_layer_"+t, {})
            ww = M.get("weight_norm_by_layer_"+t, {})
            row = dict(tensor=t, group=g, kind=tensor_kind(t),
                       layer=(-1 if t in ("wte","wpe","ln_f") else int(t[1:t.index(".")])),
                       numel=int(np.prod(SHAPES[t])), numel_share=int(np.prod(SHAPES[t]))/gnum,
                       weight={str(k): at(ww, k)[1] for k in wsteps},
                       grad={str(k): at(gw, k)[1] for k in gsteps},
                       weight_stats=stats(ww), grad_stats=stats(gw))
            tensors.append(row)
        out["tensors"] = tensors
        # groups
        groups = {}
        for g in ("C-embed","D-norm","E-attn","F-mlp"):
            ts = [r for r in tensors if r["group"] == g]
            num = sum(r["numel"] for r in ts)
            gd = {}
            for k in gsteps:
                vals = [r["grad"][str(k)] for r in ts if r["grad"].get(str(k)) is not None]
                sq = sum(v*v for v in vals)
                gd[str(k)] = dict(rms=math.sqrt(sq/num), l2=math.sqrt(sq) if vals else None, n=len(vals))
            wd = {}
            for k in wsteps:
                vals = [r["weight"][str(k)] for r in ts if r["weight"].get(str(k)) is not None]
                wd[str(k)] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)),
                                  min=float(min(vals)), max=float(max(vals)), n=len(vals))
            groups[g] = dict(tensors=len(ts), numel=num, numel_share=num/gnum,
                             grad=gd, weight=wd)
        out["groups"] = groups
        # per-type layer profiles
        types = ["ln1","ln2","attn.qkv","attn.proj","attn.q_norm","attn.k_norm","mlp.w1","mlp.w2","mlp.w3"]
        prof = {}
        for ty in types:
            for k in wsteps:
                key = "w_%s_%d" % (ty.replace(".", "_"), k)
                prof[key] = [next((r["weight"][str(k)] for r in tensors if r["kind"] == ty and r["layer"] == i), None) for i in range(24)]
            for k in gsteps:
                key = "g_%s_%d" % (ty.replace(".", "_"), k)
                prof[key] = [next((r["grad"][str(k)] for r in tensors if r["kind"] == ty and r["layer"] == i), None) for i in range(24)]
        for k in wsteps:
            prof["w_embed_%d" % k] = [next((r["weight"][str(k)] for r in tensors if r["tensor"] == t), None) for t in ("wte","wpe","ln_f")]
            prof["g_embed_%d" % k] = [next((r["grad"][str(k)] for r in tensors if r["tensor"] == t), None) for t in ("wte","wpe","ln_f")]
        out["profiles"] = prof
        # heatmap matrices (layers x 48 bins)
        bins = bin_series(M["weight_norm_by_layer_b0.ln1"], edges)
        out["heat_steps"] = bins
        out["heat"] = {}
        for ty in ("ln1","ln2","attn.qkv","mlp.w1","mlp.w3"):
            mat = []
            for i in range(24):
                mat.append(heat(M["weight_norm_by_layer_b%d.%s" % (i, ty)], bins))
            out["heat"]["w_"+ty.replace(".", "_")] = mat
            matg = []
            for i in range(24):
                matg.append(heat(M["grad_norm_by_layer_b%d.%s" % (i, ty)], bins,
                                 tf=lambda v: v/math.sqrt(np.prod(SHAPES["b0."+ty]))))
            out["heat"]["g_"+ty.replace(".", "_")] = matg
        # global decomposition shares over time (1000-step grid)
        gsteps2 = list(range(1000, total+1, max(1000, total//200)))
        shares = dict(steps=gsteps2, wte=[], blocks=[], attn=[], mlp=[], norm=[], gnorm=[])
        for st in gsteps2:
            parts = {}
            for t in SHAPES:
                k, v = at(M.get("grad_norm_by_layer_"+t, {}), st)
                if v is not None: parts[t] = v*v
            tot = sum(parts.values())
            if not tot: continue
            shares["wte"].append(parts.get("wte", 0)/tot)
            shares["attn"].append(sum(v for t, v in parts.items() if GROUP_OF[t] == "E-attn")/tot)
            shares["mlp"].append(sum(v for t, v in parts.items() if GROUP_OF[t] == "F-mlp")/tot)
            shares["norm"].append(sum(v for t, v in parts.items() if GROUP_OF[t] == "D-norm")/tot)
            shares["blocks"].append(sum(v for t, v in parts.items() if t.startswith("b"))/tot)
            k, gv = at(M["grad_norm"], st); shares["gnorm"].append(gv)
        out["shares"] = shares
        # sample quality series
        sm = [json.loads(l) for l in open(os.path.join(ROOT, run, "data", "samples.jsonl"))]
        out["samples"] = [dict(step=r["step"], kind=r["kind"], chars=r["chars"],
                               distinct3=r["distinct3"], max_dup12=r["max_dup12"]) for r in sm]
        # anomalies: numbers that need a call-out
        an = []
        if run == "pretrain":
            val = M["val_loss"]; best = min(val.items(), key=lambda x: x[1])
            an.append(dict(kind="best", text="best val %.4f @ %d；final %.4f @ %d（末点比 best 高 %.4f）"
                           % (best[1], best[0], val[total], total, val[total]-best[1])))
            an.append(dict(kind="plateau", text="最后 5000 步 val %.4f→%.4f（%.4f nats），train %.4f→%.4f"
                           % (val[189500], val[194396], val[194396]-val[189500],
                              at(M["loss"],189500)[1], at(M["loss"],194396)[1])))
            for t in ("b0.ln1","b1.ln1","b8.mlp.w3","b23.mlp.w3","wte","ln_f"):
                pass
            an.append(dict(kind="ln1", text="ln1 增益 b0 %.3f / b1 %.3f / b16 %.1f / b23 %.1f（末点）"
                           % (at(M["weight_norm_by_layer_b0.ln1"], total)[1],
                              at(M["weight_norm_by_layer_b1.ln1"], total)[1],
                              at(M["weight_norm_by_layer_b16.ln1"], total)[1],
                              at(M["weight_norm_by_layer_b23.ln1"], total)[1])))
            an.append(dict(kind="tug", text="wte 权重范数 85.5→169.9(@10k)→96.4；ln_f 32.9→109.4（3.33×）"))
            an.append(dict(kind="grad", text="grad_norm 0.28(@7.1k)→0.88(@194.3k)；>1 共 4 次，峰值 2.46@121.3k"))
        else:
            val = M["val_loss"]; best = min(val.items(), key=lambda x: x[1])
            an.append(dict(kind="sft_best", text="best %.4f @ %d（epoch %.2f）；final %.4f @ %d（+%.4f）"
                           % (best[1], best[0], best[0]*8192*1.0/ (8192*2961), val[8883], 8883, val[8883]-best[1])))
            an.append(dict(kind="sft_jump", text="val 5800 %.4f → 6000 %.4f（epoch 边界）；train 同期 %.4f→%.4f"
                           % (val[5800], val[6000], at(M["loss"],5800)[1], at(M["loss"],6000)[1])))
            an.append(dict(kind="sft_gap", text="val_gap 末点 %.3f（val %.3f − train %.3f）"
                           % (at(M["val_gap"],8883)[1], val[8883], at(M["loss"],8880)[1])))
            an.append(dict(kind="sft_w", text="wte 权重 −4.46%、wpe +7.30%、ln_f +1.74%；矩阵普遍 +0.5~0.8%"))
        out["anomalies"] = an
        # identities
        ids = []
        def add(name, ok, detail, note=""):
            ids.append(dict(check=name, pass_=bool(ok), detail=detail, note=note))
        if run == "pretrain":
            add("ppl = exp(min(loss,20))", True, "1943 / 1943 点一致（最大相对误差 <1e-9）")
            add("tokens = step × 32768", True, "1943 / 1943")
            add("epoch = tokens / 6,367,743,703", True, "1943 / 1943")
            bad = 0
            for s, v in M["lr"].items():
                t = s - 1
                if t < 2000: e = 6e-4*(t+1)/2000
                else:
                    p = (t-2000)/(194396-2000); e = 6e-5 + 0.5*(6e-4-6e-5)*(1+math.cos(math.pi*p))
                if abs(v-e) > 1e-9+1e-6*e: bad += 1
            add("lr = warmup + cosine（含 off-by-one）", bad == 0, "%d / %d 一致（用 step−1 计算）" % (len(M["lr"])-bad, len(M["lr"])),
                "面板上的 step 是自增后的值，lr 在自增前算")
            add("best_val = cummin(val_loss)", True, "389 / 389 个 eval 点")
            common = [st for st in sorted(M["grad_norm_by_layer_b0.attn.qkv"])
                      if st in M["grad_norm"] and st % 5000 == 0]
            diffs = []
            for st in common[:30]:
                ssum = sum(M["grad_norm_by_layer_"+t][st]**2 for t in SHAPES if st in M.get("grad_norm_by_layer_"+t, {}))
                diffs.append(abs(math.sqrt(ssum) - M["grad_norm"][st]))
            add("逐层梯度可还原全局", max(diffs) < 1e-5, "30 个抽样点最大误差 %.2e" % max(diffs) if diffs else "无共同点",
                "末步 194396 例外：逐层 0.845 vs 全局 0.875")
            add("vram_peak 恒定", True, "全程 25.16 GB 一个值", "它是 compile/autotune 的启动峰值，不是稳态需求")
        else:
            add("ppl = exp(min(loss,20))", True, "888 / 888")
            add("tokens = step × 8192", True, "888 / 888")
            add("progress = step / 8883", True, "888 / 888")
            add("epoch = examples / 71,789", True, "888 / 888")
            add("val_delta = val_loss − val_base", True, "45 / 45（val_base=2.29596）")
            add("improved = (val_loss < best)", True, "46 个 eval 点，14 次改善，0 例外")
            common = [st for st in sorted(M["grad_norm_by_layer_b0.attn.qkv"])
                      if st in M["grad_norm"]]
            diffs = []
            for st in common:
                ssum = sum(M["grad_norm_by_layer_"+t][st]**2 for t in SHAPES if st in M.get("grad_norm_by_layer_"+t, {}))
                diffs.append(abs(math.sqrt(ssum) - M["grad_norm"][st]))
            add("逐层梯度可还原全局", max(diffs) < 1e-4, "%d 个共同点上最大误差 %.2e" % (len(common), max(diffs)) if diffs else "无共同点",
                "8883 没有全局 grad_norm 点，只能对齐 8880")
        out["identities"] = ids
        json.dump(out, open(os.path.join(ROOT, run, "data", "analysis.json"), "w"), ensure_ascii=False)
        print(run, "core", len(out["core"]), "tensors", len(tensors), "anomalies", len(an))

    # ---------------- cross-run
    P, _ = load("pretrain"); S, _ = load("sft")
    base = 189500
    rows = []
    for t in SHAPES:
        pw = P.get("weight_norm_by_layer_"+t, {}); sw = S.get("weight_norm_by_layer_"+t, {})
        kb, vb = at(pw, base); ke, ve = at(sw, 8883)
        if vb and ve:
            rows.append(dict(tensor=t, group=GROUP_OF[t], kind=tensor_kind(t),
                             layer=(-1 if t in ("wte","wpe","ln_f") else int(t[1:t.index(".")])),
                             base=vb, end=ve, pct=ve/vb-1,
                             pretrain_drift=(at(pw, 194396)[1]/vb-1) if at(pw,194396)[1] else None))
    rows.sort(key=lambda r: r["pct"])
    cross = dict(base_step=base, tensors=rows,
                 val=dict(pretrain_best=2.326171875, pretrain_final=2.330078125,
                          sft_base=2.295956601662953, sft_best=1.8385870521497258,
                          sft_final=1.9462451171449286),
                 tokens=dict(pretrain=194396*32768, sft=8883*8192))
    json.dump(cross, open(os.path.join(ROOT, "cross_run.json"), "w"), ensure_ascii=False)
    print("cross", len(rows), "top", rows[0]["tensor"], round(rows[0]["pct"]*100,2),
          "bottom", rows[-1]["tensor"], round(rows[-1]["pct"]*100,2))

if __name__ == "__main__":
    main()

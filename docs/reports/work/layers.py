import csv,math,statistics as st,json,re
D="/Users/laurence/Downloads/lyra_data"
rows={r["NAME"]:r for r in csv.DictReader(open(D+"/medium-5090-b32-1206-1419_metrics.csv"))}
n_embd=1024; hidden=2816; hd=64
sizes={"attn.qkv":3*n_embd*n_embd,"attn.proj":n_embd*n_embd,"attn.q_norm":hd,"attn.k_norm":hd,
       "mlp.w1":n_embd*hidden,"mlp.w2":n_embd*hidden,"mlp.w3":hidden*n_embd,"ln1":n_embd,"ln2":n_embd}
types=list(sizes)
res={"grad":{}, "weight":{}}
pat=re.compile(r'^(grad_norm_by_layer|weight_norm_by_layer)_b(\d+)\.(.+)$')
for k,r in rows.items():
    m=pat.match(k)
    if not m: continue
    kind="grad" if m.group(1).startswith("grad") else "weight"
    res[kind].setdefault(m.group(3),{})[int(m.group(2))]={"last":float(r["LAST_VALUE"]),"min":float(r["MIN_VALUE"]),"max":float(r["MAX_VALUE"]),"step":int(r["LAST_STEP"])}
print("grad types",len(res["grad"]),"weight types",len(res["weight"]))
for kind in ["grad","weight"]:
    print("=== %s ==="%kind)
    for t in types:
        if t not in res[kind]: continue
        tt=res[kind][t]; ls=sorted(tt); vals=[tt[l]["last"] for l in ls]
        print(f"{t:11s} b0={vals[0]:.4f} b6={tt[6]['last']:.4f} b12={tt[12]['last']:.4f} b18={tt[18]['last']:.4f} b23={vals[-1]:.4f} | med {st.median(vals):.4f} max {max(vals):.4f}")
    print("-- top outliers vs same-type median --")
    outs=[]
    for t in types:
        if t not in res[kind]: continue
        tt=res[kind][t]; med=st.median([tt[l]["last"] for l in tt])
        for l in tt: outs.append((tt[l]["last"]/med,t,l,tt[l]["last"],med))
    outs.sort(reverse=True)
    for ratio,t,l,v,med in outs[:8]: print(f"   {t} b{l}: {v:.4f} = {ratio:.2f}x (med {med:.4f})")
    print("-- bottom --")
    for ratio,t,l,v,med in outs[-5:]: print(f"   {t} b{l}: {v:.4f} = {ratio:.3f}x")
    print("-- depth corr and RMS --")
    for t in types:
        if t not in res[kind]: continue
        tt=res[kind][t]; ls=sorted(tt); ys=[tt[l]["last"] for l in ls]
        mx=st.mean(ls); my=st.mean(ys)
        corr=sum((x-mx)*(y-my) for x,y in zip(ls,ys))/math.sqrt(sum((x-mx)**2 for x in ls)*sum((y-my)**2 for y in ys))
        print(f"   {t:11s} corr(depth)={corr:+.3f}  RMS b0={ys[0]/math.sqrt(sizes[t]):.3e} b23={ys[-1]/math.sqrt(sizes[t]):.3e}  medRMS={st.median(ys)/math.sqrt(sizes[t]):.3e}")
json.dump({k:{t:{str(l):v for l,v in d.items()} for t,d in v0.items()} for k,v0 in res.items()},open("layers.json","w"))

import json,csv,math,statistics as st
D="/Users/laurence/Downloads/lyra_data"
d=json.load(open("data.json")); C=d["curves"]
def ser(n): return dict(zip(C[n]["x"],C[n]["y"]))
rows={r["NAME"]:r for r in csv.DictReader(open(D+"/medium-5090-b32-1206-1419_metrics.csv"))}
print("=== snapshot times ===")
for k in ["loss","val_loss","best_val","grad_norm","vram_gb","tokens","eval_ms"]:
    r=rows[k]; print(f"{k:10s} last_step={r['LAST_STEP']:>7s} last_time={r['LAST_TIME']}  min={r['MIN_VALUE'][:8]}@{r['MIN_STEP']} max={r['MAX_VALUE'][:9]}@{r['MAX_STEP']}")
print()
print("=== curve end steps ===")
for k in ["loss","val_loss","best_val","grad_norm","tokens","vram_gb"]:
    print(k, C[k]["x"][-1])
print()
lo=ser("loss"); vl=ser("val_loss")
print("=== loss milestones ===")
ms=[100,500,1000,2000,5000,10000,20000,30000,50000,70000,90000,95000,95200]
for s in ms:
    if s in lo: print(f" step {s:>6d}  loss {lo[s]:.4f}  val_loss {vl.get(s,float('nan')):.4f}")
# nearest
def at(sr,s):
    ks=sorted(sr); best=min(ks,key=lambda k:abs(k-s)); return best,sr[best]
print("=== nearest for val ===")
for s in [500,1000,2000,5000,10000,20000,40000,60000,80000,94500]:
    k,v=at(vl,s); print(f"  step {k}: val_loss {v:.4f}  ppl {math.exp(v):.2f}")
# val noise
ks=sorted(vl); diffs=[vl[ks[i]]-vl[ks[i-1]] for i in range(1,len(ks))]
print("val diff: sd %.5f mean %.6f  min %.4f max %.4f"%(st.pstdev(diffs),st.mean(diffs),min(diffs),max(diffs)))
# power law fit val = a*T^-b + e using curve_fit free? do grid on e
T=[k*32768 for k in ks]; L=[vl[k] for k in ks]
def fit(T,L,emin=1.5,emax=2.6):
    best=None
    for i in range(0,221):
        e=emin+(emax-emin)*i/220
        ys=[l-e for l in L]
        if min(ys)<=0: continue
        xs=[math.log(t) for t in T]; zs=[math.log(y) for y in ys]
        n=len(xs); sx=sum(xs); sz=sum(zs); sxx=sum(x*x for x in xs); sxz=sum(x*z for x,z in zip(xs,zs))
        b=-(n*sxz-sx*sz)/(n*sxx-sx*sx); a=math.exp((sz-b*sx)/n)
        pred=[a*(t**-b)+e for t in T]
        sse=sum((p-l)**2 for p,l in zip(pred,L))
        if best is None or sse<best[0]: best=(sse,e,a,b)
    return best
sse,e,a,b=fit(T,L)
print("fit val = %.4f*T^-%.4f + %.4f  rmse=%.5f"%(a,b,e,math.sqrt(sse/len(T))))
print("pred at 6.367e9:", a*(6.367e9**-b)+e)
print("pred at 3.12e9:", a*(3.12e9**-b)+e, "actual", L[-1])
# fit last 60% only
k2=[k for k in ks if k>=40000]
sse2,e2,a2,b2=fit([k*32768 for k in k2],[vl[k] for k in k2],2.0,2.6)
print("fit(last60%%) = %.4f*T^-%.4f+%.4f rmse=%.5f pred@end=%.4f"%(a2,b2,e2,math.sqrt(sse2/len(k2)),a2*(6.367e9**-b2)+e2))
# grad norm
gn=ser("grad_norm"); g=sorted(gn.values())
print("grad_norm p50 %.3f p90 %.3f p99 %.3f max %.3f count>1: %d"%(g[len(g)//2],g[int(.9*len(g))],g[int(.99*len(g))],max(g),sum(1 for v in g if v>1)))
over=[(s,round(gn[s],3)) for s in sorted(gn) if gn[s]>1]; print("over1:",over)
print("grad_norm by 10k bucket:")
for i in range(0,10):
    seg=[gn[s] for s in gn if i*10000<=s<(i+1)*10000]
    if seg: print(f"  {i*10}-{(i+1)*10}k n={len(seg)} mean={st.mean(seg):.3f} min={min(seg):.3f} max={max(seg):.3f}")
# data_ms
dm=ser("data_ms"); spikes=sorted([(v,s) for s,v in dm.items()],reverse=True)[:8]
print("data_ms top:",[(s,round(v,1)) for v,s in spikes])
print("data_ms mean %.2f median %.2f >10ms: %d"%(st.mean(dm.values()),st.median(dm.values()),sum(1 for v in dm.values() if v>10)))
# tok/s ramp
tp=ser("tok_per_s"); ti=ser("tok_per_s_inst")
for s in [100,300,500,1000,2000,5000,10000,50000,95000]:
    if s in tp: print(f"  step {s}: ema {tp[s]/1000:.1f}k inst {ti[s]/1000:.1f}k")
print("tok_per_s mean last10k:", st.mean([tp[s] for s in tp if s>85000])/1000)
# eval_ms over time
em=ser("eval_ms"); 
for i in range(0,190,30):
    s=ks[i]; print(f"  eval@{s}: {em.get(s,float('nan'))/1000:.2f}s")

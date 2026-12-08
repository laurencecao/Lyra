import json, math, csv, statistics as st
d=json.load(open("data.json")); C=d["curves"]
def ser(n): return dict(zip(C[n]["x"],C[n]["y"]))
vl, bp, vg, vp, em = ser("val_loss"), ser("best_val"), ser("val_gap"), ser("val_ppl"), ser("eval_ms")
steps=sorted(vl)
print("eval steps:",len(steps), steps[:3], steps[-3:])
print("val_loss pts",len(vl),"best_val pts",len(bp),"val_gap",len(vg),"val_ppl",len(vp),"eval_ms",len(em))
print("missing in best_val:", [s for s in steps if s not in bp])
print("missing in val_loss:", sorted(set(bp)-set(vl)))
print("missing in val_gap:", [s for s in steps if s not in vg])
# monotone check best_val
bad=[]
prev=None
for s in sorted(bp):
    if prev is not None and bp[s]>prev+1e-9: bad.append((s,prev,bp[s]))
    prev=bp[s]
print("best_val non-monotone count:",len(bad), bad[:5])
# is best_val == cummin(val_loss)?
cum=min(vl[s] for s in sorted(vl)[:3])
# compare at common steps
diff=[(s, bp[s], min(vl[t] for t in steps if t<=s)) for s in sorted(bp) if s in vl]
mis=[(s,b,m) for s,b,m in diff if abs(b-m)>1e-6]
print("best_val vs cummin mismatches:",len(mis), mis[:8])
# val_loss monotone?
inc=[(s,vl[s]) for s in steps if s>steps[0] and vl[s]>vl[sorted(steps)[sorted(steps).index(s)-1]]]
print("val_loss increases:",len(inc),"first 12:",inc[:12])
print("val_loss last 12:", [(s,round(vl[s],4)) for s in steps[-12:]])
print("val ppl last:", [(s,round(vp.get(s,float('nan')),3)) for s in steps[-6:]])
print("best last:", [(s,bp[s]) for s in sorted(bp)[-6:]])
print("val_gap last:", [(s,round(vg.get(s,float('nan')),4)) for s in steps[-6:]])
print("eval_ms stats: mean %.0f min %.0f max %.0f"%(st.mean(em.values()),min(em.values()),max(em.values())))
# ppl vs exp(loss)
lo=ser("loss"); pp=ser("ppl")
bad=[(s,lo[s],pp[s],math.exp(min(lo[s],20))) for s in pp if s in lo and abs(pp[s]-math.exp(min(lo[s],20)))>1e-6*math.exp(lo[s])]
print("ppl mismatch:",len(bad))
# tokens vs step*tps
tk=ser("tokens"); ep=ser("epoch")
bad=[(s,tk[s]) for s in tk if abs(tk[s]-s*32768)>1e-6]
print("tokens mismatch vs step*32768:",len(bad))
print("tokens: n=%d last step=%d val=%.3e"%(len(tk),max(tk),tk[max(tk)]))
print("epoch last:",max(ep), ep[max(ep)])
# lr formula check
lrs=ser("lr"); lr_frac=ser("lr_frac")
mx=194396; wu=2000
bad=[]
for s in sorted(lrs)[:8]:
    i=s-1
    exp=6e-4*(i+1)/wu if i<wu else 6e-5+0.5*(6e-4-6e-5)*(1+math.cos(math.pi*((i-wu)/max(1,mx-wu))))
    bad.append((s,lrs[s],exp,abs(lrs[s]-exp)/exp))
print("lr check first 8:",[(s,round(a,8),round(b,8),round(r,4)) for s,a,b,r in bad])
# late lr check
for s in [sorted(lrs)[-1], 100000, 150000, 194396]:
    if s in lrs:
        i=s-1; exp=6e-5+0.5*(6e-4-6e-5)*(1+math.cos(math.pi*((i-wu)/(mx-wu))))
        print("lr at",s,lrs[s],"expected",exp)
print("lr max", max(lrs.values()), "at", max(lrs,key=lrs.get))
# step_s vs tok/s
ss=ser("step_s"); ti=ser("tok_per_s_inst")
bad=[(s,ss[s],ti[s]) for s in ss if s in ti and abs(ss[s]*ti[s]-32768)>2000]
print("step_s*tok_inst ~=32768 violations:",len(bad),bad[:5])
# ema check
ema=ser("loss_ema"); prev=None

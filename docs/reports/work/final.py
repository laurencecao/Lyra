import json,math,statistics as st
d=json.load(open("data.json")); C=d["curves"]
def ser(n): return dict(zip(C[n]["x"],C[n]["y"]))
lo=ser("loss"); em=ser("loss_ema"); vl=ser("val_loss"); vg=ser("val_gap"); ss=ser("step_s")
ks=sorted(lo)
print("loss last:",ks[-1],lo[ks[-1]],"min",min(lo.values()),"at",min(lo,key=lo.get))
# residual vs ema
res=[(s,lo[s]-em[s]) for s in ks if s in em]
sd=st.pstdev([r for _,r in res])
print("loss-ema residual sd %.4f"%sd)
sp=sorted(res,key=lambda t:-abs(t[1]))[:10]
print("top residual:",[(s,round(r,3)) for s,r in sp])
print("frac |res|>3sd:",sum(1 for _,r in res if abs(r)>3*sd)/len(res))
# buckets of loss
for a,b in [(100,1000),(1000,5000),(5000,20000),(20000,50000),(50000,80000),(80000,96000)]:
    seg=[lo[s] for s in ks if a<=s<b]
    if seg: print(f"  loss {a}-{b}: mean {st.mean(seg):.4f} first {seg[0]:.4f} last {seg[-1]:.4f}")
# val slopes per 20k
vk=sorted(vl)
def slope(a,b):
    p=[(k,vl[k]) for k in vk if a<=k<=b]
    if len(p)<2: return None
    xs=[math.log10(k*32768) for k,_ in p]; ys=[v for _,v in p]
    mx=st.mean(xs); my=st.mean(ys)
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
for a,b in [(500,20000),(20000,40000),(40000,60000),(60000,80000),(80000,94500)]:
    print(f"  val dL/dlog10T {a}-{b}: {slope(a,b):+.4f} per decade")
print("val 94.5k %.4f  tokens %.3e"%(vl[94500],94500*32768))
# local fit recent 40k with power law via grid on exponent
def fit(a,b):
    p=[(k*32768,vl[k]) for k in vk if a<=k<=b]
    best=None
    for i in range(1,400):
        bb=0.05+i*0.005   # exponent
        # linear in A given b? L = A*T^-b + C ; grid C
        for j in range(0,200):
            C=2.3+j*0.0015
            xs=[t**-bb for t,_ in p]
            ys=[l-C for _,l in p]
            n=len(xs); sx=sum(xs); sy=sum(ys); sxx=sum(x*x for x in xs); sxy=sum(x*y for x,y in zip(xs,ys))
            den=n*sxx-sx*sx
            if abs(den)<1e-18: continue
            A=(n*sxy-sx*sy)/den
            sse=sum((A*x+C-l)**2 for x,(_,l) in zip(xs,p))
            if best is None or sse<best[0]: best=(sse,bb,C,A)
    return best
sse,bb,C,A=fit(40000,94500)
print("recent fit: L=%.4g*T^-%.3f+%.4f rmse=%.5f  pred@6.37e9=%.4f"%(A,bb,C,math.sqrt(sse/len([1 for k in vk if 40000<=k<=94500])),A*(6.367e9**-bb)+C))
# wall clock
tot=sum(ss.values())
print("sum step_s over windows %.0fs ; steps %d ; mean %.4f"%(tot,len(ss),st.mean(ss.values())))
print("estimated train wall at 95000 steps: %.1f h"%(95000*st.mean(ss.values())/3600))
print("full 194396 steps: %.1f h"%(194396*st.mean(ss.values())/3600))
# progress
print("progress: 95000/194396 = %.1f%%"%(95000/194396*100))
print("tokens 3.112e9 / 6.3677e9 = %.1f%%"%(3.112e9/6.367743703e9*100))
# grad_norm trend decimals
gn=ser("grad_norm")
print("gn 95k %.3f ; 90k %.3f ; 80k %.3f"%(gn[95000],gn.get(90000),gn.get(80000)))

import json,csv,statistics as st,math
d=json.load(open("data.json")); L=d["layer_curves"]
print("=== b0 layer curves ===")
for k in sorted(L):
    x=L[k]["x"]; y=L[k]["y"]
    n=len(y)
    def at(i): return y[min(i,n-1)]
    print(f"{k:32s} n={n} first={y[0]:.5f}@{x[0]} 25%={at(n//4):.5f} 50%={at(n//2):.5f} 75%={at(3*n//4):.5f} last={y[-1]:.5f}@{x[-1]} min={min(y):.5f} max={max(y):.5f} max@{x[y.index(max(y))]}")
D="/Users/laurence/Downloads/lyra_data"
rows={r["NAME"]:r for r in csv.DictReader(open(D+"/medium-5090-b32-1206-1419_metrics.csv"))}
print("=== suspicious summaries ===")
for k in ["grad_norm_by_layer_mlp.w3" if False else "grad_norm_by_layer_b8.mlp.w3","weight_norm_by_layer_b0.ln1","weight_norm_by_layer_b16.ln1","grad_norm_by_layer_b0.ln1","grad_norm_by_layer_b1.attn.q_norm","weight_norm_by_layer_b1.ln1","grad_norm_by_layer_b23.mlp.w2","grad_norm_by_layer_b23.mlp.w1"]:
    r=rows.get(k)
    if r: print(f"{k:34s} last={float(r['LAST_VALUE']):.5f}@{r['LAST_STEP']} min={float(r['MIN_VALUE']):.5f}@{r['MIN_STEP']} max={float(r['MAX_VALUE']):.5f}@{r['MAX_STEP']}")
print("=== all layer metrics last_step distribution ===")
import collections
c=collections.Counter(r["LAST_STEP"] for k,r in rows.items() if "by_layer" in k)
print(c.most_common(8))
print("=== weight_norm b0..b23 ln1 / ln2 / qkv (RMS) ===")
import re
nemb=1024
for l in range(24):
    a=rows[f"weight_norm_by_layer_b{l}.ln1"]; b=rows[f"weight_norm_by_layer_b{l}.ln2"]; q=rows[f"weight_norm_by_layer_b{l}.attn.qkv"]
    print(f" b{l:>2d} ln1_norm={float(a['LAST_VALUE']):7.3f} (rms {float(a['LAST_VALUE'])/32:.4f}, min {float(a['MIN_VALUE'])/32:.4f}) ln2={float(b['LAST_VALUE']):7.3f} qkv_rms={float(q['LAST_VALUE'])/math.sqrt(3*nemb*nemb):.4f}")

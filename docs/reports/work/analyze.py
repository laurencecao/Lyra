import json, csv, glob, math, os, statistics as st
D="/Users/laurence/Downloads/lyra_data"
out={}
# core curves
curves={}
for f in glob.glob(D+"/*VS step_chart_data.json"):
    name=os.path.basename(f).split(" VS ")[0]
    d=json.load(open(f))
    curves[name]={"x":d[0]["x"],"y":d[0]["y"]}
print("curves:",sorted(curves))
# layer b0 curves
lay={}
for f in glob.glob(D+"/*.attn.* VS step_chart_data")+glob.glob(D+"/*.mlp.* VS step_chart_data")+glob.glob(D+"/*.ln* VS step_chart_data"):
    name=os.path.basename(f).replace(" VS step_chart_data","")
    d=json.load(open(f))
    lay[name]={"x":d[0]["x"],"y":d[0]["y"]}
print("layer curves:",sorted(lay))
stats={}
for k,v in curves.items():
    y=v["y"]; x=v["x"]
    imin=min(range(len(y)),key=lambda i:y[i]); imax=max(range(len(y)),key=lambda i:y[i])
    stats[k]=dict(n=len(y),x0=x[0],x1=x[-1],y0=y[0],y1=y[-1],ymin=y[imin],xmin=x[imin],ymax=y[imax],xmax=x[imax],ymean=sum(y)/len(y))
print(json.dumps(stats,indent=0)[:3000])
json.dump({"curves":curves,"layer_curves":lay,"stats":stats},open("data.json","w"))

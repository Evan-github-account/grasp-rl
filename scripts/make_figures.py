"""Draws the figures of the README from the weights, examples/ and results/ (needs matplotlib).
Figures 3 and 4 show the simulated training objects and were rendered in the simulator.

    python scripts/make_figures.py            Figures 1 and 2: make_architecture.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import csv
import numpy as np, torch, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from grasp_rl import GraspPredictor, Limits, gripper as gr, model as m
from grasp_rl.draw import draw_grasps
INK,INK2,GRID,BLUE,ORANGE,AQUA,GREY='#191919','#666666','#e4e4e4','#3b73b9','#d98200','#3f9a5a','#b9b9b9'
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],"mathtext.fontset":"stix","font.size":8.5,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,"axes.edgecolor":"#999999","axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":.04})
def save(f,n): f.savefig(f"figures/{n}.png"); plt.close(f)
SETS=(("household","Household objects",BLUE),("construction","Construction material",ORANGE),("unseen","Unseen shapes",AQUA))
# ---- predictions
net=GraspPredictor(); sc=[np.load(f"examples/scene_{i}.npz") for i in(1,2,3)]
G=[net.predict(s["depth"]/np.float32(1000),s["K"],s["T"],s["area"],s["labels"]) for s in sc]
cm=matplotlib.colors.LinearSegmentedColormap.from_list("b",["#cce3fd","#519ced","#0e3d7e"])
def height(s):
    d=s["depth"]/1000.; v,u=np.indices(d.shape)+.5; K,T=s["K"],s["T"]; return ((T[2,0]*(u-K[0,2])/K[0,0]+T[2,1]*(v-K[1,2])/K[1,1]+T[2,2])*d+T[2,3])*(d>0)
f,axs=plt.subplots(2,3,figsize=(6.7,4.1),gridspec_kw=dict(wspace=.03,hspace=.04))
for n,(s,g) in enumerate(zip(sc,G)):
    ih=axs[0,n].imshow(height(s)[:,130:510]*100,cmap="gray",vmin=0,vmax=16); axs[1,n].imshow(draw_grasps(s["rgb"],g,s["K"],s["T"])[:,260:1020])
    for a in axs[:,n]: a.set_xticks([]),a.set_yticks([]),[v.set_visible(False) for v in a.spines.values()]
    axs[0,n].set_title(f"Scene {n+1}",fontsize=8.5); print("scene",n+1,len(g["score"]),"grasps",len(set(g["id"])),"objects")
axs[0,0].set_ylabel("Input: height from depth",fontsize=8.5); axs[1,0].set_ylabel("Best grasp per object",fontsize=8.5)
for h,r,t in((ih,0,"Height (cm)"),(matplotlib.cm.ScalarMappable(cmap=cm),1,"Value Q")):
    b=f.colorbar(h,ax=axs[r,:],fraction=.018,pad=.012); b.set_label(t,fontsize=8); b.outline.set_visible(False); b.ax.tick_params(labelsize=7,length=2)
save(f,"fig7_predictions")
s,g=sc[0],G[0]; H,hole,L,x0,y0=net.height_map(s["depth"]/np.float32(1000),g["labels"],s["K"],s["T"],s["area"]); M=net._scene(H,hole,L,x0,y0,s["area"])
pose,p,own=net.net(H,L,x0,y0,.004,list(np.unique(M["top"][M["top"]>=0]))); wide=GraspPredictor(limits=Limits(per_object=6,min_score=0.)); q=wide._select(M,pose,p,own,6,400)
def pack(pose,p,own): R=gr.tool_axes(pose[:,3:6]); k=np.argsort(p); return dict(pos=pose[k,:3],width=pose[k,6],score=p[k],id=own[k],approach=R[k][:,:,0],opening=R[k][:,:,1])
grey=np.repeat((height(s).clip(0,.16)/.16*255).astype(np.uint8)[...,None],3,-1)
f,axs=plt.subplots(1,4,figsize=(7.4,1.95),gridspec_kw=dict(wspace=.03)); D=lambda g,b: draw_grasps(s["rgb"],g,s["K"],s["T"],best_only=b)[:,260:1020]
for ax,im,t in zip(axs,(grey[:,130:510],D(pack(pose,p,own),False),D(pack(*q),False),D(g,True)),("Depth input","Proposed actions","Allowed actions","Highest Q per object")): ax.imshow(im); ax.set_title(t,fontsize=8.5); ax.axis("off")
save(f,"teaser")
# ---- 3 learning curve
R=list(csv.DictReader(open("results/learning.csv"))); f,axs=plt.subplots(1,2,figsize=(7.4,2.5),gridspec_kw=dict(wspace=.3))
for n,t,c in SETS:
    q=[r for r in R if r["set"]==n and r["round"]!="random"]; x=np.array([int(r["tries"])/1000 for r in q]); y=np.array([float(r["success"]) for r in q])*100; e=np.array([float(r["standard_error"]) for r in q])*100
    axs[0].fill_between(x,y-e,y+e,color=c,alpha=.12,lw=0); axs[0].plot(x,y,color=c,lw=1.8,marker="o",ms=4,label=t); axs[1].plot(x,[float(r["brier"]) for r in q],color=c,lw=1.8,marker="o",ms=4,label=t)
axs[0].set_ylabel("Successful picks (%)"); axs[0].set_ylim(84,94); axs[1].set_ylabel("Error of the prediction (Brier)"); axs[1].set_ylim(0,.4)
for a,l in zip(axs,"ab"): a.set_xlabel("Tried picks (thousand)"); a.grid(axis="y",color=GRID,lw=.6); a.set_axisbelow(True); a.set_title(f"({l})",loc="left",fontsize=9,weight="bold"); a.tick_params(length=2,labelsize=7.5)
axs[1].legend(frameon=False,fontsize=7.5)
save(f,"fig5_learning")
# ---- 4 final test
z=np.load("results/final_test.npz"); f,axs=plt.subplots(1,2,figsize=(7.4,2.6),gridspec_kw=dict(wspace=.28,width_ratios=(1.5,1)))
a=axs[0]
for k,(n,t,_) in enumerate(SETS):
    for i,(w,c,l) in enumerate((("random","#dcdcdc","Random allowed grasp"),("before","#8f8f8f","Before learning"),("after",BLUE,"After learning"))):
        y=z[f"{n}/{w}/y"]*100; X=k+(i-1)*.27; a.bar(X,y.mean(),.25,color=c,label=l if k==0 else None); a.errorbar(X,y.mean(),1.96*y.std()/len(y)**.5,color=INK,lw=.8,capsize=2); a.text(X,71.2,f"{y.mean():.1f}",ha="center",fontsize=7.5,color="white" if i else INK)
a.set_xticks(range(3),[t for _,t,_ in SETS]); a.set_ylim(70,100); a.set_ylabel("Successful picks (%)"); a.legend(frameon=False,fontsize=7.5,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.13)); a.set_title("(a)",loc="left",fontsize=9,weight="bold",y=1.1)
a=axs[1]; a.plot([0,1],[0,1],color="#999999",lw=.8,ls=(0,(4,3)))
for w,c,l in(("before","#8f8f8f","Before learning"),("after",BLUE,"After learning")):
    q=np.concatenate([z[f"{n}/{w}/q"] for n,_,_ in SETS]); y=np.concatenate([z[f"{n}/{w}/y"] for n,_,_ in SETS]); b=np.minimum((q*8).astype(int),7); n_=np.bincount(b,minlength=8); u=n_>=25
    a.plot((np.bincount(b,q,8)/np.maximum(n_,1))[u],(np.bincount(b,y,8)/np.maximum(n_,1))[u],color=c,lw=1.8,marker="o",ms=4,label=l)
a.set_xlim(0,1.02); a.set_ylim(0,1.02); a.set_xlabel("Predicted Q"); a.set_ylabel("Observed success"); a.legend(frameon=False,fontsize=7.5,loc="lower right"); a.set_title("(b)",loc="left",fontsize=9,weight="bold",y=1.1)
for a in axs: a.grid(axis="y",color=GRID,lw=.6); a.set_axisbelow(True); a.tick_params(length=2,labelsize=7.5)
save(f,"fig6_results")

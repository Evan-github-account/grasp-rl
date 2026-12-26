"""Draws the figures of the README from the weights, examples/ and results/ (needs matplotlib).
Figures 3 and 4 show the simulated training objects and were rendered in the simulator.

    python scripts/make_figures.py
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
from matplotlib.patches import FancyBboxPatch
from grasp_rl import GraspPredictor, Limits, gripper as gr, model as m
from grasp_rl.draw import draw_grasps
INK,INK2,GRID,BLUE,ORANGE,AQUA,GREY='#191919','#666666','#e4e4e4','#257de0','#f47230','#00b894','#b9b9b9'
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","font.size":9,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,"axes.edgecolor":"#999999","axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":.04})
def save(f,n): f.savefig(f"figures/{n}.png"); plt.close(f)
SETS=(("household","Household objects",BLUE),("construction","Construction material",ORANGE),("unseen","Unseen shapes",AQUA))
# ---- 1 learning loop
f,ax=plt.subplots(figsize=(7.4,2.9)); ax.set_xlim(0,148); ax.set_ylim(0,58); ax.axis("off")
def box(x,y,w,h,t,sub="",c=INK2,fc="#ffffff"):
    n=sub.count("\n")+1 if sub else 0
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=fc,ec=c,lw=1)); ax.text(x+w/2,y+h/2+1.5*n,t,ha="center",va="center",fontsize=8.4,weight="bold")
    if sub: ax.text(x+w/2,y+h/2-1.8,sub,ha="center",va="center",fontsize=7,color=INK2,linespacing=1.25)
def arr(*p,t="",at=None):
    for a,b in zip(p[:-2],p[1:-1]): ax.plot(*zip(a,b),color=INK,lw=1,solid_capstyle="round")
    ax.annotate("",p[-1],p[-2],arrowprops=dict(arrowstyle="-|>",lw=1,color=INK,shrinkA=0,shrinkB=0,mutation_scale=8))
    if t: ax.text(*at,t,ha="center",fontsize=7,color=INK2)
box(0,34,24,17,"State $s$","height map of\na random pile"); box(33,34,26,17,"Proposals","48 grasps per object\n+ random variations",BLUE,"#f1f7fe"); box(68,34,30,17,"Choice of actions","half by softmax of Q,\nhalf at random",BLUE,"#f1f7fe"); box(111,34,37,17,"Simulated pick","close, lift and carry away,\nwith random position errors",AQUA,"#ecfaf6")
box(68,4,30,17,"Value network","$Q(s,a)$: probability\nof success",ORANGE,"#fef3ec"); box(111,4,37,17,"Replay buffer","state, action, reward\n$r=1$ if carried away, else 0")
arr((24,42.5),(33,42.5)); arr((59,42.5),(68,42.5)); arr((98,42.5),(111,42.5),t="action $a$",at=(104.5,44)); arr((129.5,34),(129.5,21),t="reward $r$",at=(137,26.6)); arr((111,12.5),(98,12.5),t="fit Q",at=(104.5,14)); arr((83,21),(83,34),t="next round",at=(91,26.6))
save(f,"fig1_learning_loop")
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

# ---- 2 network layers
# shapes are checked against the real networks
g,d=m.Generator().eval(),m.Discriminator().eval(); p=torch.rand(1,384,4)
assert g.tokens(p).shape==(1,48,160) and g(torch.rand(1,48,8),torch.rand(1),g.tokens(p)).shape==(1,48,8)
x=torch.rand(1,3,32,16); sh=[]
for l in d.net:
    x=l(x); sh.append(tuple(x.shape[1:]))
assert sh==[(32,32,16),(48,16,8),(48,16,8),(96,8,4),(96,8,4),(128,4,2),(1024,)],sh
assert [l.in_features for l in d.head if hasattr(l,"in_features")]==[1029,192,96] and len(g.enc)==3 and len(g.dec)==5
INK,INK2,BLUE,ORANGE='#191919','#666666','#257de0','#f47230'
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","text.color":INK,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":.04})
f,ax=plt.subplots(figsize=(7.4,5.5)); ax.set_xlim(0,148); ax.set_ylim(0,110); ax.axis("off")
def panel(x,y,w,h,t,c,fc,tx=2): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.5",fc=fc,ec=c,lw=1)); ax.text(x+tx,y+h-4,t,fontsize=8.6,weight="bold")
def box(x,y,w,h,t,sub="",c=INK2,fc="#ffffff"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1",fc=fc,ec=c,lw=1)); n=sub.count("\n")+1 if sub else 0
    ax.text(x+w/2,y+h/2+1.45*n,t,ha="center",va="center",fontsize=7.6,weight="bold")
    if sub: ax.text(x+w/2,y+h/2-1.7,sub,ha="center",va="center",fontsize=6.5,color=INK2,linespacing=1.2)
def arr(*p,t="",at=None):
    for a,b in zip(p[:-2],p[1:-1]): ax.plot(*zip(a,b),color=INK,lw=.9,solid_capstyle="round")
    ax.annotate("",p[-1],p[-2],arrowprops=dict(arrowstyle="-|>",lw=.9,color=INK,shrinkA=0,shrinkB=0,mutation_scale=7))
    if t: ax.text(*at,t,ha="center",fontsize=6.3,color=INK2)
# (a) generator
panel(0,46,96,64,"(a) Proposal network (actions)",BLUE,"#f1f7fe")
Y=88; box(3,Y,18,12,"Points","384 × 4"); box(27,Y,19,12,"Grouping","48 centres,\n16 neighbours",BLUE); box(52,Y,18,12,"Shared MLP","max-pool\n+ position",BLUE); box(76,Y,17,12,"Encoder × 3","self-attention\n4 heads",BLUE)
arr((21,94),(27,94)); arr((46,94),(52,94)); arr((70,94),(76,94))
Y=66; box(3,Y,18,12,"Noisy grasps","48 × 8"); box(27,Y,19,12,"MLP","48 × 160",BLUE); box(52,Y,18,12,"Decoder × 5","see (b)",BLUE); box(76,Y,17,12,"Clean grasps","48 × 8")
arr((21,72),(27,72)); arr((46,72),(52,72)); arr((70,72),(76,72)); arr((84.5,88),(84.5,83),(61,83),(61,78),t="object tokens, 48 × 160",at=(72.8,84))
box(3,49,18,11,"Time $t$"); box(27,49,19,11,"Sin/cos + MLP","1 × 160",BLUE); arr((21,54.5),(27,54.5)); arr((46,54.5),(61,54.5),(61,66),t="modulation",at=(53.5,55.5))
# (b) block
panel(101,46,47,64,"(b) Decoder block",BLUE,"#f1f7fe")
for y,t,s in((86,"Cross-attention","to the object tokens"),(60,"MLP","160 – 480 – 160")): box(111,y,27,8,t,s,BLUE)
for y in(97,71): box(111,y,27,5,"Norm, scale and shift",c=BLUE)
arr((124.5,105),(124.5,102)); 
for a,b,n in((97,86,81),(71,60,55)):
    arr((124.5,a),(124.5,b+8)); arr((124.5,b),(124.5,n+1.6)); ax.text(124.5,n,"+",ha="center",va="center",fontsize=9,bbox=dict(boxstyle="circle,pad=.12",fc="white",ec=INK,lw=.9))
    top=a+6.4 if a==97 else a+6.4; ax.plot([124.5,143,143],[top,top,n],color=INK,lw=.9); arr((143,n),(126.2,n))
arr((124.5,79.4),(124.5,76)); arr((124.5,53.4),(124.5,48))
for a in(97,71): arr((105,a+2.5),(111,a+2.5))
ax.text(104.4,99.5,"$t$",ha="right",va="center",fontsize=8); ax.text(104.4,73.5,"$t$",ha="right",va="center",fontsize=8)
# (c) discriminator
panel(0,0,148,41,"(c) Value network (learned by reinforcement)",ORANGE,"#fef3ec")
box(3,18,19,14,"Patch","3 × 32 × 16\nheight, object,\nneighbours")
S=[("Conv 32","32 × 16"),("Conv 48","16 × 8, /2"),("Conv 48","16 × 8"),("Conv 96","8 × 4, /2"),("Conv 96","8 × 4"),("Conv 128","4 × 2, /2")]; X=26; arr((22,25),(26,25))
for i,(t,s) in enumerate(S):
    box(X,19,13.6,12,t,s,ORANGE); arr((X+13.6,25),(X+16,25)); X+=16
box(122,18,23,14,"Fully connected","1029 – 192 – 96 – 1",ORANGE)
box(92,3,24,9,"Pose","5 values"); arr((116,7.5),(128,7.5),(128,18)); box(133,3,12,9,"Q(s, a)","0 – 1"); arr((139.5,18),(139.5,12))
save(f,"fig2_networks")

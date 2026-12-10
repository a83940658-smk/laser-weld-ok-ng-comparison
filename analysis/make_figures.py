"""
Reproduces Figures 1-8 of the paper as SVG (vector) and 600-dpi PNG files in analysis/figures/.

Figures 3-8 need only the released result files in results/ and splits/.
Figure 2 (example images) needs the proprietary images in ./data and is skipped otherwise.

Usage:  python analysis/make_figures.py
"""
import logging
import os
from pathlib import Path
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silent font fallback
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
plt.rcParams.update({"font.family":["Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":8,"axes.titlesize":8.5,"axes.labelsize":8,
    "xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7,"svg.fonttype":"path","axes.linewidth":0.6,
    "lines.linewidth":1.1,"lines.markersize":4,"errorbar.capsize":2.5,"mathtext.fontset":"stix"})
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"results"; S=ROOT/"splits"
D=Path(os.environ.get("WELD_DATA_DIR", ROOT/"data"))
FIGDIR=Path(__file__).resolve().parent/"figures"; FIGDIR.mkdir(exist_ok=True)
B,Or,G="#1f77b4","#ff7f0e","#2ca02c"
SIZES={}
def save(fig,name,dpi=600):
    fig.savefig(FIGDIR/(name+".svg"),facecolor="white"); fig.savefig(FIGDIR/(name+".png"),dpi=dpi,facecolor="white")
    SIZES[name]=fig.get_size_inches()[0]; plt.close(fig)
r=pd.read_csv(R/"results.csv"); p=pd.read_csv(R/"predictions.csv"); inv=pd.read_csv(R/"image_sizes.csv")
ticks=sorted(r.budget.unique())
def budget_axes(ax,title):
    ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels(ticks); ax.minorticks_off()
    ax.set_xlabel("Training budget (images per class)"); ax.set_title(title); ax.grid(alpha=0.3,lw=0.4)
# ---------------- Fig 1 workflow
EDGE="#2c5a85"; BLUE="#eaf2fb"; ORANGE="#fdf0de"; GREEN="#e8f6ea"
fig,ax=plt.subplots(figsize=(4.3,5.6)); ax.set_xlim(0,100); ax.set_ylim(0,134); ax.axis("off")
fig.subplots_adjust(0,0,1,1)
def box(x,y,w,h,t,s,c=BLUE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=c,ec=EDGE,lw=0.9))
    ax.text(x+w/2,y+h*0.72,t,ha="center",va="center",fontsize=7.5,fontweight="bold")
    ax.text(x+w/2,y+h*0.34,s,ha="center",va="center",fontsize=7,linespacing=1.25)
def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,color=EDGE,lw=0.9))
W,X,H=80,10,13
rows=[119,100,81]
box(X,rows[0],W,H,"(1) Image Inventory and Quality Control","800 images (400 OK / 400 NG)\nduplicate check and per-class size audit")
box(X,rows[1],W,H,"(2) Frozen Stratified Partitioning","train 280 | validation 60 | test 60 (locked) per class\nnested budgets 10–280 per class × 5 runs")
box(X,rows[2],W,H,"(3) Preprocessing","resize to 64 × 640, ImageNet normalisation\naugmentation on training images only")
arr(50,rows[0],50,rows[1]+H); arr(50,rows[1],50,rows[2]+H)
y4=59
box(3,y4,45,H,"(4a) ResNet18 Fine-Tuning","OK + NG training images\nwith / without augmentation",ORANGE)
box(52,y4,45,H,"(4b) PatchCore Memory Bank","WideResNet-50-2 features\nOK training images only",GREEN)
arr(48,rows[2],26,y4+H); arr(52,rows[2],74,y4+H)
r5,r6,r7=38,19,0.5
arr(26,y4,45,r5+H); arr(74,y4,55,r5+H)
box(X,r5,W,H,"(5) Validation-Based Threshold Selection","F1-maximising threshold on validation data,\nthen frozen")
box(X,r6,W,H,"(6) Locked Test-Set Evaluation","identical 120 test images,\nevaluated once per configuration")
box(X,r7,W,H+2,"(7) Metrics, Statistics and Reporting","NG recall, false acceptance/rejection, F1, AUROC;\nmean ± SD, McNemar tests, error analysis")
arr(50,r5,50,r6+H); arr(50,r6,50,r7+H+2)
save(fig,"fig1_workflow",dpi=800)
# ---------------- Fig 2 samples (needs the proprietary images)
if (D/"ok").is_dir() and (D/"ng").is_dir():
    groups=[("OK\nnarrow crop",["ok/image_1","ok/image_4","ok/image_200"]),
            ("OK\nwide crop",["ok/image_2","ok/image_300","ok/image_350"]),
            ("NG\nwide crop",["ng/image_2","ng/image_3","ng/image_300"])]
    fig,ax=plt.subplots(figsize=(5.6,3.7)); y=0; gap=6; gg=16
    for title,fs in groups:
        y0=y
        for f in fs:
            im=Image.open(D/(f+".png")).convert("L")
            ax.imshow(im,cmap="gray",extent=(0,im.width,-y-im.height,-y),interpolation="bilinear")
            ax.text(im.width+6,-y-im.height/2,f"{im.width} × {im.height} px",va="center",fontsize=7,color="#333")
            y+=im.height+gap
        ax.text(-10,-(y0+y-gap)/2,title,ha="right",va="center",fontsize=8,fontweight="bold"); y+=gg-gap
    ax.set_xlim(-70,500); ax.set_ylim(-y+gg-4,4); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0,0,1,1); save(fig,"fig2_samples")
else:
    print("Figure 2 skipped: images not found in", D)
# ---------------- Fig 3 widths
fig,ax=plt.subplots(figsize=(4.8,2.2)); bins=np.arange(300,445,5)
ax.hist(inv[inv.label==0].width,bins=bins,alpha=0.75,color=B,label="OK (n = 400)")
ax.hist(inv[inv.label==1].width,bins=bins,alpha=0.75,color=Or,label="NG (n = 400)")
ax.axvline(389,color="k",ls="--",lw=0.8); ax.text(386,140,"best width-only\nthreshold (389 px)",fontsize=7,va="top",ha="right")
ax.set_xlabel("Image width (pixels)"); ax.set_ylabel("Number of images"); ax.legend(loc="upper left"); ax.grid(alpha=0.3,lw=0.4)
fig.tight_layout(pad=0.3); save(fig,"fig3_width")
# ---------------- Fig 4 partition
part=pd.read_csv(S/"partition.csv"); c=pd.crosstab(part.label,part.split)[["train","val","test"]]
fig,ax=plt.subplots(figsize=(3.4,2.5)); cols={"train":"#4c72b0","val":"#dd8452","test":"#55a868"}
names={"train":"Training (280/class)","val":"Validation (60/class)","test":"Test (60/class, locked)"}; bottom=[0,0]
for s in ["train","val","test"]:
    v=c[s].values; ax.bar(["OK","NG"],v,bottom=bottom,color=cols[s],label=names[s],width=0.6)
    for i,(b,x) in enumerate(zip(bottom,v)): ax.text(i,b+x/2,str(x),ha="center",va="center",color="white",fontsize=8)
    bottom=[b+x for b,x in zip(bottom,v)]
ax.set_ylabel("Number of images"); ax.set_ylim(0,560); ax.legend(loc="upper center",ncol=1,frameon=False)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(pad=0.3); save(fig,"fig4_partition")
# ---------------- Fig 5 confusion
f=r[r.budget==280]; fig,axes=plt.subplots(1,2,figsize=(4.4,2.1))
for ax,(m,lab) in zip(axes,[("resnet18","ResNet18"),("patchcore","PatchCore")]):
    g=f[f.model==m][["tn","fp","fn","tp"]].mean(); M=np.array([[g.tn,g.fp],[g.fn,g.tp]])
    ax.imshow(M,cmap="Blues",vmin=0,vmax=60)
    for i in range(2):
        for j in range(2): ax.text(j,i,f"{M[i,j]:.1f}",ha="center",va="center",fontsize=9,color="white" if M[i,j]>35 else "black")
    ax.set_xticks([0,1]); ax.set_xticklabels(["Pred. OK","Pred. NG"]); ax.set_yticks([0,1]); ax.set_yticklabels(["True OK","True NG"]); ax.set_title(lab)
fig.tight_layout(pad=0.4); save(fig,"fig5_confusion")
# ---------------- Fig 6 budget baselines & Fig 7 augmentation
def budget_fig(models,name):
    s=r[r.model.isin(models)].groupby(["model","budget"])[["auroc","ng_recall","false_rejection_rate"]].agg(["mean","std"])
    sty={"resnet18":("o-",B,"ResNet18"),"patchcore":("s-",Or,"PatchCore"),"resnet18_aug":("^--",G,"ResNet18 + augmentation")}
    fig,axes=plt.subplots(1,3,figsize=(6.2,2.3))
    for m in models:
        fmt,col,lab=sty[m]; d=s.loc[m]
        for ax,met in zip(axes,["auroc","ng_recall","false_rejection_rate"]):
            ax.errorbar(d.index,d[(met,"mean")],yerr=d[(met,"std")].fillna(0),fmt=fmt,color=col,label=lab,elinewidth=0.7)
    for ax,t in zip(axes,["(a) AUROC","(b) NG recall","(c) False rejection rate"]): budget_axes(ax,t)
    axes[0].legend(loc="lower right"); fig.tight_layout(pad=0.3,w_pad=0.6); save(fig,name)
budget_fig(["resnet18","patchcore"],"fig6_budget"); budget_fig(["resnet18","resnet18_aug"],"fig7_aug")
# ---------------- Fig 8 scores
q=p[(p.budget==280)&(p.run==0)]; fig,axes=plt.subplots(1,2,figsize=(5.0,2.2))
for ax,(m,lab,xl) in zip(axes,[("resnet18","ResNet18","NG softmax probability"),("patchcore","PatchCore","Anomaly score (max patch distance)")]):
    g=q[q.model==m]; thr=r[(r.model==m)&(r.budget==280)&(r.run==0)].threshold.iloc[0]; bins=np.linspace(g.score.min(),g.score.max(),25)
    ax.hist(g[g.label==0].score,bins=bins,alpha=0.75,color=B,label="OK"); ax.hist(g[g.label==1].score,bins=bins,alpha=0.75,color=Or,label="NG")
    ax.axvline(thr,color="k",ls="--",lw=0.8,label="Threshold"); ax.set_title(lab); ax.set_xlabel(xl); ax.grid(alpha=0.3,lw=0.4)
axes[0].set_ylabel("Test images"); axes[0].legend(loc="upper center")
fig.tight_layout(pad=0.3); save(fig,"fig8_scores")
print("Figures written to", FIGDIR)

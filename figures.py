"""Recreate the report figures from the saved experiments. Run in the repo root."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from gallery import Gallery

out = Path("figs")
out.mkdir(exist_ok=True)
ink, teal, sub, red, pale = "#173653", "#087771", "#537185", "#b22c3b", "#e9f4f3"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11, "pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False, "axes.edgecolor":"#ccdadf","text.color":ink,
                     "xtick.color":sub,"ytick.color":sub,"axes.labelcolor":sub})

def save(fig, name):
    fig.savefig(out / (name+".pdf"),bbox_inches="tight",pad_inches=.06)
    plt.close(fig)

def pipeline():
    fig, ax = plt.subplots(figsize=(10,3.65))
    ax.set(xlim=(0,100),ylim=(0,39))
    ax.axis("off")
    def box(x,y,w,a,b,custom=False):
        ax.add_patch(FancyBboxPatch((x,y),w,10,boxstyle="round,pad=0.2,rounding_size=1.4",
                                     lw=1,ec="#efd1d0" if custom else "#c7dede",
                                     fc="#fff6f4" if custom else pale))
        ax.text(x+w/2,y+6.4,a,ha="center",va="center",fontsize=11,weight="bold",color=red if custom else teal)
        ax.text(x+w/2,y+2.7,b,ha="center",va="center",fontsize=9.5)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=12,lw=1.4,color=sub))
    for y,x1,x2,x3,x4 in [(26,"RGB image","3 × 224 × 224","ViT + CLS","50 × 768"),(12,"BPE tokens","77 positions","Causal + EOT","77 × 512")]:
        box(1,y,20,x1,x2)
        box(26,y,24,x3,x4,True)
        arrow((21.3,y+5),(25.9,y+5))
        arrow((50.4,y+5),(55.5,y+5))
        box(56,y,17,"L2 norm","512 dims",True)
        arrow((73.4,y+5),(78.8,24))
    box(79,19,20,"Cosine","I × Tᵀ",True)
    arrow((89,18.5),(89,8.3))
    ax.plot([1,99],[9.5,9.5],color="#d7e5e8",lw=.9,zorder=-1)
    ax.text(1,4.5,"FastAPI",weight="bold",color=red,va="center")
    ax.text(18,4.5,"query",va="center")
    arrow((28,4.5),(34,4.5))
    ax.text(36,4.5,"cached gallery",va="center")
    arrow((57,4.5),(63,4.5))
    ax.text(66,4.5,"Top-K + score chart",va="center",weight="bold",color=red)
    save(fig,"architecture")


def scores():
    g = Gallery()
    rows = g.search("blue triangle")
    values = [r["score"] for r in sorted(rows,key=lambda row:row["id"])]
    fig,ax=plt.subplots(figsize=(9.4,2.6))
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e5ebee")
    ax.bar(range(12),values,color=[teal if i==8 else "#95bac7" for i in range(12)],width=.64)
    ax.set_xticks(range(12),[f"{i+1:02}" for i in range(12)])
    ax.set_yticks([0,.5,1])
    ax.set_ylim(0,1.23)
    ax.tick_params(length=0,pad=5)
    for i in range(12):
        ax.text(i,values[i]+.045,f"{values[i]:.1f}",ha="center",color=teal if i==8 else sub,weight="bold")
    ax.set_ylabel("Cosine score")
    for x,c in zip([1,4,7,10],["Red","Yellow","Blue","Green"]):
        ax.text(x,-.36,c,ha="center",color=ink,weight="bold")
    save(fig,"scores")


def stress():
    results=json.loads(Path("evidence/control.json").read_text())
    fig,axs=plt.subplots(1,2,figsize=(9.4,3),sharey=True)
    for ax,key,name in zip(axs,["i2t","t2i"],["Image to text","Text to image"]):
        ax.set_title(name,loc="left",weight="bold",fontsize=12,color=ink,pad=8)
        for method,label,color,marker in [("moment","Moment",teal,"o"),("box","Bounding box",red,"s")]:
            deg=[0,15,30,45]
            hits=[results[f"both_{i}_{method}"][key]["hits1"] for i in deg]
            ax.plot(deg,hits,marker=marker,color=color,lw=2.3,ms=6,label=label)
            for i,h in zip(deg,hits):
                if method=="box" and i==0:continue
                ax.text(i,h+(.62 if method=="moment" else -1.6),str(h),color=color,ha="center",weight="bold")
        ax.set_xticks(deg,[f"{i}°" for i in deg])
        ax.set_yticks([0,4,8,12])
        ax.set_ylim(0,14)
        ax.tick_params(length=0,pad=5)
        ax.grid(axis="y",color="#e2e9ee")
    axs[0].set_ylabel("Top-1 hits / 12")
    axs[1].legend(frameon=False,ncol=2,loc="upper right",bbox_to_anchor=(1.06,1.38),fontsize=10)
    fig.subplots_adjust(wspace=.15)
    save(fig,"rotation")



def retrieval(data):
    """Show row/column retrieval and the closest competitor for each direction."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    from analyze_course import summarize
    scores = np.array(data["pairwise_cosine"])
    stats = summarize(data)
    fig = plt.figure(figsize=(10.1,4.45))
    ax = fig.add_axes([.045,.145,.405,.785])
    cm = LinearSegmentedColormap.from_list("score",["#f3f7f6","#b6dad5","#439e9b","#00464b"])
    im = ax.imshow(scores, cmap=cm,vmin=.4,vmax=.82,aspect="auto")
    ids = [f"{x:02}" for x in range(1,11)]
    ax.set_xticks(range(10),ids)
    ax.set_yticks(range(10),ids)
    ax.tick_params(length=0, pad=5,labelsize=10.8)
    ax.set_ylabel("Image ID",fontsize=11)
    ax.set_title("A    Cosine similarity by text ID",loc="left",fontsize=12.3,color=ink,weight="bold",pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(10):
        for j in range(10):
            if i==j:
                ax.text(j,i,f"{scores[i,j]:.2f}".lstrip("0"),ha="center",va="center",color="white",fontsize=10,weight="bold")
    ax.add_patch(Rectangle((7.53,8.53),.94,.94,fill=False,edgecolor="#e07b1c",lw=2.6))
    cb=fig.colorbar(im,cax=fig.add_axes([.046,.024,.402,.028]),orientation="horizontal",ticks=[.4,.5,.6,.7,.8])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,pad=2,labelsize=10.5)
    ax=fig.add_axes([.57,.145,.41,.785])
    ax.set_title("B    Top-1 minus Top-2",loc="left",fontsize=12.3,color=ink,weight="bold",pad=10)
    ax.set_xlim(0,.261)
    ax.set_xticks(np.arange(6)*.05)
    ax.set_ylim(9.5,-.5)
    ax.set_yticks(range(10),ids)
    ax.tick_params(length=0,pad=5,labelsize=10.5)
    ax.set_axisbelow(True)
    ax.xaxis.grid(color="#dce8eb")
    for j,(key,name,color) in enumerate([("i2t","Image to text",teal),("t2i","Text to image","#547ca9")]):
        gaps = np.array(stats[key]["margins"])
        y = np.arange(10)+.17*(2*j-1)
        ax.barh(y,gaps,height=.29,color=color,label=name)
        i = int(gaps.argmin())
        ax.text(gaps[i]+.005,y[i],f"{gaps[i]:.4f}",va="center",fontsize=10.6,color=ink,weight="bold")
    ax.legend(loc="upper center",bbox_to_anchor=(.48,-.085),ncol=2,fontsize=10.7,frameon=False,
              handlelength=1.05,columnspacing=1.3,handletextpad=.5)
    save(fig,"retrieval")


def phrases(data):
    """Each phrase uses the same ten images in the same order."""
    fig, axes = plt.subplots(3,1,figsize=(9.8,3.35), sharex=True)
    for ax,(query,v) in zip(axes,data["query_examples"].items()):
        order = np.argsort(-np.asarray(v),kind="stable")
        colors = [teal if j==order[0] else "#d87f27" if j==order[1] else "#b4cbd3" for j in range(10)]
        ax.bar(range(10),v,color=colors,width=.73)
        ax.set_xlim(-.6,9.6)
        ax.set_ylim(0,.96)
        ax.set_yticks([])
        ax.set_ylabel(query,rotation=0,ha="right",va="center",labelpad=9,fontsize=12,weight="bold",color=ink)
        ax.tick_params(length=0,pad=5,labelsize=11.5)
        for j in order[:2]:
            ax.text(j,v[j]+.028,f"{v[j]:.4f}",ha="center",color=ink,weight="bold",fontsize=11.5)
    axes[-1].set_xticks(range(10),[f"{x:02}" for x in range(1,11)])
    fig.subplots_adjust(hspace=.16)
    save(fig,"phrases")


if __name__=="__main__":
    data = json.loads(Path("evidence/clip_scores.json").read_text(encoding="utf-8"))
    pipeline()
    retrieval(data)
    phrases(data)
    # Keep the separate geometric control figures available for teaching.
    scores()
    stress()

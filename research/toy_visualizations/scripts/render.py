"""Regenerate the five explanatory panels from archived tables (CPU only)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "toy_experiments/critical_window_abc"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
INK, EARLY, MID, LATE = "#233844", "#315d8a", "#007f73", "#ac5723"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def rows(file, **filters):
    with (DATA / file).open() as stream:
        return [r for r in csv.DictReader(stream) if all(r[k] == v for k, v in filters.items())]


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def path(ax, r, e, **kwargs):
    s = np.arange(9) / 8
    y = .8*r*(1-abs(2*s-1)) + .25*e*np.maximum(0, 4*s-3)
    ax.plot(2*s-1, y, **kwargs)


def arena(ax):
    ax.add_patch(Rectangle((-.25, -.35), .5, .7, facecolor="#d1d5d7", edgecolor=INK))
    ax.set(xlim=(-1.08, 1.12), ylim=(-.97, .97), aspect="equal",
           xticks=[-1, 0, 1], yticks=[-.8, 0, .8])


def trajectory():
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.1), layout="constrained")
    for ax in axes:
        arena(ax)
        ax.set_xlabel("Horizontal position")
        ax.plot(1, .10, marker="|", ms=8, color=INK)
        ax.plot([1, 1], [.05, .15], lw=6, color="#d9a521", zorder=1)
    ax = axes[0]
    ax.set_ylabel("Vertical position")
    ax.set_title("A   Requested: upper route, landing +0.10", fontsize=11, loc="left")
    for r, e, label, color, style in [(1,.4,"Success",MID,"-"),(.35,.4,"Hits obstacle",LATE,":"),
                                      (.8,-1.3,"Misses landing",EARLY,"--"),(-1,.4,"Wrong side",INK,"-.")]:
        path(ax,r,e,label=label,color=color,ls=style,marker=".",ms=4)
    ax.annotate("Start", (-1,0), (-.94,.42), arrowprops={"arrowstyle":"->"})
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.20), ncol=2, frameon=False, fontsize=9)
    ax = axes[1]
    ax.set_title("B   Change one coefficient at a time", fontsize=11, loc="left")
    path(ax,-1,.4,color=EARLY,ls="--",label="Flip R only")
    path(ax,1,-1.8,color=LATE,ls=":",lw=3,label="Change E only")
    path(ax,1,.4,color=MID,label="Reference: R=1, E=0.4")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.20), frameon=False,fontsize=9)
    ax.annotate("Landing band", (1,.1), (.32,.52), arrowprops={"arrowstyle":"->"})
    fig.suptitle("Eight moves, two constraints", weight="bold")
    save(fig,"01_trajectory_toy")


def window():
    curve = sorted(rows("experiment_a/results/curves.csv",model="route75",K="20",schedule="cosine",
                        clip="False", flow="False", init="normal",actuator="native",budget="1.0",
                        event="safe"),key=lambda r:int(r["k"]))
    assert len(curve)==20
    alpha=np.array([float(r["alpha"]) for r in curve])
    def clean(x,a):
        v=1-.75*a
        return (np.sqrt(a)*.25*x+(1-a)*np.sqrt(.75)*np.tanh(np.sqrt(.75*a)*x/v))/v
    def decode(x,start,stop):
        for k in range(start,stop):
            a=alpha[k]
            b=alpha[k+1] if k<19 else 1.
            m=clean(x,a)
            x=np.sqrt(b)*m+np.sqrt((1-b)/(1-a))*(x-np.sqrt(a)*m)
        return x
    fig=plt.figure(figsize=(7.3,5.4),layout="constrained")
    grid=fig.add_gridspec(2,3,height_ratios=[1,1.4])
    for i,(k,color) in enumerate([(0,EARLY),(8,MID),(14,LATE)]):
        ax=fig.add_subplot(grid[0,i])
        arena(ax)
        seed=1.
        center=np.sqrt(alpha[k])*clean(decode(seed,0,k-1),alpha[k-1]) if k else 0.
        radius=np.sqrt(1-alpha[k]) if k else 1.
        path(ax,decode(seed,0,20),0,color="#858e94",ls="--")
        path(ax,decode(center-radius,k,20),0,color=color,lw=2)
        ax.set(xticks=[], yticks=[], title=f"Step {k}")
        ax.set_xlabel(("Safe reversal", "Flips, hits obstacle", "Stays above")[i], color=color)
    ax=fig.add_subplot(grid[1,:])
    q=[100*float(r["Q_integral"]) for r in curve]
    ax.axvspan(8,11,color="#dbefe9")
    ax.plot(range(20),q,color=INK,marker=".",lw=2)
    for k,color in [(0,EARLY),(8,MID),(11,MID),(14,LATE)]:
        ax.scatter(k,q[k],color=color,zorder=3)
        ax.annotate(f"{q[k]:.1f}%",(k,q[k]),xytext=(4,6),textcoords="offset points")
    ax.set(xlabel="Intervention step  (noisy → clean)",ylabel="Safe reversals (%)",ylim=(-4,115),xticks=[0,4,8,11,14,19])
    fig.suptitle("Same base route (dashed), strongest downward edit (solid)",weight="bold",fontsize=13)
    save(fig,"02_critical_window")


def success():
    tab=rows("experiment_c/per_seed.csv",arm="native",bound="1.0",mode="raw",horizon="32768",ratio="1")
    fig,ax=plt.subplots(figsize=(5.9,3.2),layout="constrained")
    for k,color,y in [(0,EARLY,1),(6,MID,0)]:
        runs=[r for r in tab if int(r["k"])==k]
        assert len(runs)==5
        for field,offset,label in [("arm_U",.16,"Oracle"),("J_untouched",-.16,"Actor")]:
            value=100*np.mean([float(r[field]) for r in runs])
            ax.barh(y+offset,value,height=.25,color=color,alpha=.48 if offset>0 else 1)
            ax.text(2,y+offset,label,va="center",color=INK if offset>0 else "white")
            ax.text(value+1,y+offset,f"{value:.2f}%",va="center")
    ax.set(yticks=[0,1],yticklabels=["Step 6","Step 0"],xlabel="Joint success (%)",xlim=(0,73),ylim=(-.55,1.45))
    ax.set_title("A higher ceiling, but an 11.64-point gap at step 6",weight="bold",fontsize=12)
    save(fig,"03_attainable_vs_learned")


def framework():
    fig,ax=plt.subplots(figsize=(6.4,4.4),layout="constrained")
    ax.set(xlim=(0,1),ylim=(-.7,3.8))
    ax.axis("off")
    for y,(tag,title,detail) in enumerate(reversed([
        ("A","Bounded control authority","Can a bounded command reverse the route safely?"),
        ("B","Task reachability","Can any command satisfy both route and landing?"),
        ("C · D · E","Learned intervention selection","Do exploration, critic ranking, actor objective or inputs limit selection?"),
        ("C · F","Realized task success","Does the one-shot actor succeed on nominal and altered tasks?")])):
        ax.text(.02,y+.15,tag,color=MID,weight="bold")
        ax.text(.22,y+.15,title,weight="bold",fontsize=14)
        ax.text(.22,y-.13,detail,fontsize=9)
        if y: ax.annotate("",(.07,y-.65),(.07,y-.04),arrowprops={"arrowstyle":"->","color":"#89989d"})
    ax.text(.02,-.62,"Arrows order questions, not causal effects or probabilities to multiply.",fontsize=10)
    save(fig,"04_mechanism_framework")


def transfer():
    fig,ax=plt.subplots(figsize=(6,2.8),layout="constrained")
    for y,tol in [(1,"0.05"),(0,"0.035")]:
        r,=rows("experiment_b/contrasts.csv",tol=tol,pop="mix",arm="native",selected="6",against="0")
        lo,v,hi=[100*float(r[k]) for k in ("lower","delta","upper")]
        ax.barh(y,v,color=MID if v>0 else LATE,height=.36)
        ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt="none",ecolor=INK,capsize=5)
        ax.text(v/2,y,f"{v:+.2f}",color="white",va="center",ha="center",weight="bold")
    ax.axvline(0,color=INK,lw=.8)
    ax.set(yticks=[0,1],yticklabels=["Altered","Nominal"],xlabel="Attainable joint success: step 6 minus step 0 (pp)",xlim=(-19,14),ylim=(-.55,1.55))
    ax.set_title("Changing the task reverses the timing advantage",weight="bold",fontsize=12)
    save(fig,"05_timing_counterexample")


if __name__=="__main__":
    trajectory()
    window()
    success()
    framework()
    transfer()
    sheet=Image.new("RGB",(1500,1540),"#e8ecec")
    for i,p in enumerate(sorted(OUT.glob("0[1-5]_*.png"))):
        with Image.open(p) as original:
            tile=ImageOps.contain(original.convert("RGB"),(730,490))
            sheet.paste(tile,((i%2)*750+(750-tile.width)//2,(i//2)*510+(510-tile.height)//2))
    sheet.save(ROOT/"contact_sheet.png")

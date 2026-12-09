"""Static figures for the finite-DDIM adaptive extension."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import ndtri

from adaptive import costs,predictor
from compare import read
from kernel import ROOT
from schedule_axes import top_training_axis

BLUE,ORANGE,GREEN="#2563a4","#b65b26","#177a6f"


def finish(fig,name):
    fig.savefig(ROOT/"figures"/(name+".png"),dpi=180)
    plt.close(fig)


def binary_plot(pred):
    rows=read("adaptive_binary")
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for ax,units in zip(axes,("physical","noise")):
        for r,c in ((.02,BLUE),(.1,ORANGE)):
            data=[v for v in rows if v["units"]==units and v["radius"]==r]
            ax.plot([v["k"] for v in data],[100*v["gain"] for v in data],color=c,label=f"Fixed step, radius {r:.2f}")
            ax.axhline(100*data[0]["oracle"],color=c,ls="--",label=f"Noise-aware oracle, {r:.2f}")
        ax.set(title=f"Fixed {units} budget",xlabel="DDIM input step k",ylim=(0,4.8))
        top_training_axis(ax,pred.mod.ddim_t.numpy())
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Unconditional sign-reward gain (pp)")
    fig.supxlabel("Dashed levels equal the best fixed gains. Physical h = 0.10 at k = 19 is outside the unit noise cap.",fontsize=9)
    finish(fig,"adaptive_binary")


def cost_plot(pred):
    q=np.linspace(.001,.99,1200)
    x=ndtri((1+q)/2)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    for ax,units in zip(axes[:2],("physical","noise")):
        vals=costs(pred,x,units)
        for k,c in ((0,ORANGE),(11,BLUE),(19,GREEN)):
            ax.plot(100*q,vals[k],color=c,label=f"k={k}")
        ax.plot(100*q,vals.min(axis=0),color="#222222",ls="--",label="Adaptive (all steps)")
        ax.set(title=f"Minimum {units} control",ylabel="Control infimum")
        if units=="noise":
            ax.set_yscale("log")
        ax.legend(fontsize=8)
    for units,c in (("physical",BLUE),("noise",ORANGE)):
        axes[2].step(100*q,costs(pred,x,units).argmin(axis=0),where="mid",color=c,label=units)
    axes[2].set(title="Least-cost input step",ylabel="DDIM input step k")
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel("Difficulty percentile among negatives")
    finish(fig,"adaptive_cost")


def context_plot():
    rows=read("adaptive_context")
    fig,ax=plt.subplots(figsize=(7.5,4.2),layout="constrained")
    for scenario,c,label in (("physical",BLUE,"Physical h=0.10"),("physical_feasible_only",GREEN,"Same h; feasible steps only"),
                             ("identical",ORANGE,"Identical contexts")):
        data=[r for r in rows if r["setting"]==scenario]
        ax.plot([100*r["accuracy"] for r in data],[100*r["headroom"] for r in data],
                color=c,label=label,ls="--" if scenario=="physical_feasible_only" else "-")
        if scenario=="physical":
            end=data[-1]
            ax.axhline(100*end["headroom"],color=c,lw=1,ls=":",label="True-context upper bound (all steps)")
            ax.axvline(100*end["threshold"],color="#777777",lw=1,ls=":",
                       label=f"First policy change ({100*end['threshold']:.2f}%)")
    ax.set(xlabel="Accuracy of symmetric context cue (%)",ylabel="Gain over best fixed step (pp)",
           title="Value of a context cue before sampling")
    ax.legend(fontsize=8)
    finish(fig,"adaptive_context")


def noise_information_plot():
    radii=read("noise_information_radii")
    rows=read("noise_information")
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    ax=axes[0]
    for y,(k,name) in enumerate([(11,"primary"),(11,"heldout"),(18,"heldout"),(19,"heldout")]):
        right=radii[k][name]
        ax.hlines(y,0,right,color=BLUE if name=="primary" else GREEN,lw=5)
        ax.plot(right,y,"o",mfc="white",color=BLUE if name=="primary" else GREEN)
    ax.set(yticks=range(4),yticklabels=["P, k=11","H, k=11","H, k=18","H, k=19"],
           xlim=(.105,.125),ylim=(-.6,3.6),xlabel="Negative-base magnitude |Z|",
           title="Rescue interval endpoints")
    ax.axvline(radii[11]["primary"],ls=":",color="#444444")
    for ax,case,title in zip(axes[1:],["all_steps","unit_cap"],["All steps","Unit noise cap"]):
        data=[r for r in rows if r["setting"]==case]
        q=[100*r["accuracy"] for r in data]
        for field,c,ls,label in [("neither","#666666",":","Neither"),
                                  ("cue_only",ORANGE,"-","Cue only"),
                                  ("z_only",BLUE,"--","Z alone = Z + cue")]:
            ax.plot(q,[100*r[field] for r in data],color=c,ls=ls,label=label)
        ax.set(title=title,xlabel="Cue accuracy (%)",ylim=(4.44,4.64))
        ax.legend(fontsize=8,loc="lower right")
    axes[1].set_ylabel("Sign-reward gain (pp)")
    fig.supxlabel("P = primary; H = held-out. Intervals extend left to zero. All gains use the same physical h = 0.10.",fontsize=9)
    finish(fig,"noise_information")


if __name__=="__main__":
    primary=predictor("primary")
    binary_plot(primary)
    cost_plot(primary)
    context_plot()
    noise_information_plot()

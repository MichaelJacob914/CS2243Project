"""Plot saved timing comparisons; no fitting or tuning in the renderer."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from compare import read
from kernel import ROOT


def curves():
    rows=[r for r in read("timing_curves") if r["model"]=="primary" and r["K"]==20
          and r["radius"]==.1]
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout="constrained")
    for ax,units in zip(axes[1:],("physical","noise")):
        data=[r for r in rows if r["units"]==units]
        x=[r["logsnr"] for r in data]
        for key,name,style in (("route_forward","Forward from route R","--"),
                               ("jac_gain","DDIM Jacobian",":"),
                               ("kde_gain","Calibration KDE","-."),
                               ("exact","DDIM inverse","-")):
            ax.plot(x,[100*r[key] for r in data],style,label=name)
        ax.set(title=f"Fixed {units} radius .10",ylabel="Reward gain (pp)")
        ax.legend(fontsize=8)
    data=[r for r in rows if r["units"]=="physical"]
    x=[r["logsnr"] for r in data]
    for key,name in [("route_R","Forward route B"),("sign_R","Forward sign"),("finite_R","DDPM sign")]:
        axes[0].plot(x,[r[key] for r in data],label=name)
    axes[0].set(title="Primary mixture, 20 steps",ylabel="Resolved fraction")
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Input log-SNR (noisy → clean)")
        ax.grid(alpha=.15)
    fig.savefig(ROOT/"figures/timing_curves.png",dpi=180)
    plt.close(fig)


def regrets():
    data=[r for r in read("timing_predictors") if r["unit_cap"]=="False"]
    methods=list(dict.fromkeys(r["method"] for r in data))
    cases=[(name,K) for name in ("primary","heldout","null") for K in (20,8)]
    colors=ListedColormap(["#e9f5f1","#bde2d8","#84c9b9","#f2d29c","#e8a670","#bc6546","#873c43"])
    colors.set_bad("#cccccc")
    norm=BoundaryNorm([0,1e-10,.01,.1,.5,1,3,100],colors.N)
    fig,axes=plt.subplots(2,3,figsize=(11,6.6),layout="constrained",sharey=True)
    for ax,(units,radius) in zip(axes.flat,[(u,r) for u in ("physical","noise") for r in (.02,.10,1.)]):
        lookup={(r["method"],r["model"],r["K"]):100*r["regret"] for r in data
                if r["units"]==units and r["radius"]==radius}
        mat=np.array([[lookup[m,name,K] for name,K in cases] for m in methods])
        ax.imshow(mat,cmap=colors,norm=norm,aspect="auto")
        ax.set(xticks=range(6),xticklabels=["P20","P8","H20","H8","N20","N8"],
               yticks=range(len(methods)),yticklabels=methods,title=f"{units.capitalize()} radius {radius:g}")
        for (i,j),v in np.ndenumerate(mat):
            label="—" if np.isnan(v) else "0" if v==0 else "<.01" if v<.01 else f"{v:.2f}"
            ax.text(j,i,label,ha="center",va="center",fontsize=7,color="white" if v>=1 else "#232323")
    fig.suptitle("Regret vs. finite DDIM oracle (percentage points; no noise cap)")
    fig.supxlabel("P = primary, H = held-out, N = Gaussian null; suffix = number of DDIM steps. Gray = no generating route.",fontsize=9)
    fig.savefig(ROOT/"figures/timing_regret.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    curves()
    regrets()

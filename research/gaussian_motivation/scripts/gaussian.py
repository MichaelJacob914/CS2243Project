"""Exact scalar interval calculations and figures. Run from any directory."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtr, ndtri
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "toy_visualizations/scripts"))
import render as prior
from matplotlib import pyplot as plt

prior.OUT = ROOT / "FIGURES"
prior.OUT.mkdir(exist_ok=True)
curve = sorted(prior.rows("experiment_a/results/curves.csv", model="gaussian", K="20",
                          flow="False", clip="False", schedule="cosine", init="normal",
                          actuator="native", budget="1.0", event="safe"), key=lambda r:int(r["k"]))
a = np.array([float(r["alpha"]) for r in curve])
b = np.r_[a[1:], 1.]
step = np.sqrt(a*b) + np.sqrt((1-a)*(1-b))
suffix = np.cumprod(step[::-1])[::-1]
prefix = np.r_[1., np.cumprod(step)]
center = np.r_[0., suffix[1:]*np.sqrt(a[1:]*a[:-1])*prefix[:-2]]
radius = suffix*np.sqrt(1-a)
radius[0] = suffix[0]
ks = np.arange(len(a))
colors = [prior.EARLY, prior.MID, prior.LATE]


def reach(c, h, goal, tolerance=.05):
    # Physical landing coordinate is E/4. Convert task bounds to E units.
    lo, hi = 4*(goal-tolerance), 4*(goal+tolerance)
    out = np.zeros_like(c)
    moving = c > 0
    out[moving] = ndtr((hi+h[moving])/c[moving])-ndtr((lo-h[moving])/c[moving])
    out[~moving] = (lo <= h[~moving]) & (hi >= -h[~moving])
    return out


def intervals(ax, levels, z, scale=1):
    for y,(k,color) in enumerate(zip(levels,colors)):
        m,h = scale*center[k]*z, scale*radius[k]
        ax.plot([m-h,m+h],[y,y],color=color,lw=4,marker="|")
        ax.scatter(m,y,color=color,s=22)
    ax.set(yticks=range(3),yticklabels=[f"k={k}" for k in levels],ylim=(2.6,-.6))
    ax.set_title(f"One fixed seed: z={z:g}",loc="left",fontsize=11)


def scalar_figures():
    t=7/12
    q=np.r_[float(radius[0]>t), np.maximum(0,2*ndtr((radius[1:]-t)/center[1:])-1)]
    assert max(abs(q-[float(r["Q_integral"]) for r in curve])) < .00013
    fig,(l,r)=plt.subplots(1,2,figsize=(7.8,3.2),layout="constrained")
    intervals(l,[0,8,14],1)
    l.axvline(-t,color="gray",ls="--")
    l.set_xlabel("Final output  (reverse safely to left of dash)")
    r.plot(ks,100*q,color=prior.INK,label="Opposite side + clearance")
    flip=np.r_[1., 2*ndtr(radius[1:]/center[1:])-1]
    r.plot(ks,100*flip,ls="--",color=prior.LATE,label="Sign flip alone")
    r.scatter(ks,[100*float(row["Q_mc"]) for row in curve],s=12,color=prior.MID,label="Archived bank (clearance)")
    r.set(xlabel="Intervention step",ylabel="Seeds permitting change (%)",ylim=(-4,106))
    r.legend(loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False,fontsize=8)
    fig.suptitle("A bounded edit loses authority even in one Gaussian",weight="bold")
    prior.save(fig,"01_gaussian_window")

    fig,(l,r)=plt.subplots(1,2,figsize=(7.8,3.2),layout="constrained")
    intervals(l,[0,6,14],1.5,.25)
    l.axvspan(.26,.36,color="#d6a941",alpha=.35)
    l.set_xlabel("Landing position  (gold = target band)")
    for g,style in [(.25,":"),(.31,"-"),(.35,"--")]:
        r.plot(ks,100*reach(center,radius,g),ls=style,label=f"Goal {g:.2f}")
    r.set(xlabel="Intervention step",ylabel="Reachable landings (%)",ylim=(-4,105))
    r.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=3,frameon=False,fontsize=8)
    fig.suptitle("Retaining part of the seed can bring a distant band into reach",weight="bold",fontsize=12)
    prior.save(fig,"02_target_reachability")
    # Common-rank deterministic check, not independent training replications.
    z=ndtri((np.arange(32768)+.5)/32768)
    for k in ks:
        hits=(center[k]*z+radius[k]>=1.04)&(center[k]*z-radius[k]<=1.44)
        assert abs(hits.mean()-reach(center,radius,.31)[k]) < 2/len(z)
    for g in (.25,.30,.31,.35):
        flow_center=np.r_[0.,a[1:]]
        flow_radius=np.r_[1.,np.sqrt(1-a[1:])]
        print(g, "finite k0/k6", reach(center,radius,g)[[0,6]],
              "clean flow k0/k6",reach(flow_center,flow_radius,g)[[0,6]])
    # Intersect the native interval with a common final-landing displacement cap.
    base = prefix[-1]*z/4
    for k in (0,6):
        lower = np.maximum.reduce([(center[k]*z-radius[k])/4, base-.10, np.full_like(z,.26)])
        upper = np.minimum.reduce([(center[k]*z+radius[k])/4, base+.10, np.full_like(z,.36)])
        print("matched final cap + native",k,(lower<=upper).mean())
    print("landing k6 by W",[(w,reach(center,w*radius,.31)[6]) for w in (.8,1.,1.2)])
    print("window checks",q[[0,7,8,9,11,14]])


def route(x, start, stop):
    for j in range(start,stop):
        clean=posterior(x,a[j])
        x=np.sqrt(b[j])*clean+np.sqrt((1-b[j])/(1-a[j]))*(x-np.sqrt(a[j])*clean)
    return x


def posterior(x,alpha):
    v=1-.75*alpha
    return (np.sqrt(alpha)*.25*x+(1-alpha)*np.sqrt(.75)*np.tanh(np.sqrt(.75*alpha)*x/v))/v


def choice_precision():
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.7),sharey=True,layout="constrained")
    rr,ee=np.meshgrid(np.linspace(-2.4,2.4,180),np.linspace(-2.4,2.4,180))
    density=np.exp(-ee**2/2)*sum(np.exp(-(rr-m)**2/.5) for m in [-np.sqrt(.75),np.sqrt(.75)])
    for ax,(zr,ze) in zip(axes,[(1.,1.5),(-1.,-1.)]):
        ax.contour(rr,ee,density,levels=[.1,.35,.65,.85],colors="#aeb7bc",linewidths=.8)
        ax.add_patch(Rectangle((7/12,1),2.4-7/12,.4,color="#f0ce6b",alpha=.65))
        for k,color,ls in [(0,prior.EARLY,"--"),(6,prior.MID,"-")]:
            c=np.sqrt(a[k])*posterior(route(zr,0,k-1),a[k-1]) if k else 0
            h=np.sqrt(1-a[k]) if k else 1
            left,right=route(np.array([c-h,c+h]),k,20)
            ax.add_patch(Rectangle((left,center[k]*ze-radius[k]),right-left,2*radius[k],
                                   fill=False,edgecolor=color,linewidth=2,ls=ls,label=f"k={k}"))
        ax.set(xlabel="Choice coordinate R",title=f"Seed ({zr:g}, {ze:g})",xlim=(-2.4,2.4),ylim=(-2.3,2.3),aspect="equal")
    axes[0].set_ylabel("Precision coordinate E")
    axes[1].legend(loc="lower right",frameon=False)
    fig.suptitle("Reachable boxes versus the requested success region (gold)",weight="bold",fontsize=12)
    prior.save(fig,"03_choice_precision")


if __name__=="__main__":
    scalar_figures()
    choice_precision()
    prior.success()
    prior.transfer()
    for ext in ("pdf","svg","png"):
        (prior.OUT/f"03_attainable_vs_learned.{ext}").replace(prior.OUT/f"04_attainable_vs_learned.{ext}")

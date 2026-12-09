"""Render all figures from saved curves; only the trajectory and density overlays use the model."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.special import ndtri

from compare import read
from kernel import CFG,ROOT,model,trace,torch
from law import Law
from schedule_axes import top_training_axis

COLORS=["#126782","#c45720","#5c478d","#237948"]
FIG=ROOT/"figures"
VID=ROOT/"videos"


def select(data,**criteria):
    return [r for r in data if all(r[k]==v for k,v in criteria.items())]


def col(rows,key):
    return np.array([r[key] for r in rows])


def gif(fig,draw,frames,name):
    anim=FuncAnimation(fig,draw,frames=frames,repeat=True)
    anim.save(VID/name,writer=PillowWriter(fps=3),dpi=90)
    plt.close(fig)


def budget_chart(rows,mod):
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True,layout="constrained")
    cursors=[]
    for ax,kind in zip(axes,["physical","noise"]):
        data=select(rows,budget=kind,radius=.1)
        k=col(data,"k")
        ax.plot(k,100*col(data,"forward"),"--",color=COLORS[1],label="Forward law")
        ax.plot(k,100*col(data,"prediction"),color=COLORS[0],label="DDIM inverse")
        ax.errorbar(k,100*col(data,"empirical"),196*col(data,"se"),fmt=".",color="#383838",label="MC gain ±1.96 pointwise SE")
        ax.set(title=f"Fixed {kind} radius 0.10",xlabel="DDIM input step",xticks=[0,5,10,15,19])
        over=col(data,"w") > CFG["max_noise_kick"]
        if over.any():
            ax.scatter(k[over],100*col(data,"prediction")[over],facecolors="none",
                       edgecolors=COLORS[1],s=85,zorder=4)
            ax.annotate(f'w={col(data,"w")[over][0]:.2f} > cap',xy=(k[over][0],100*col(data,"prediction")[over][0]),
                        xytext=(-10,-25),textcoords="offset points",ha="right",fontsize=8,
                        arrowprops=dict(arrowstyle="->",lw=.8))
        cursors.append(ax.axvline(0,color="#999999",alpha=.6))
    times = mod.ddim_t.cpu().numpy()
    for ax in axes:
        top_training_axis(ax, times)
    axes[0].axvline(11,color="#778899",ls=":",lw=1,alpha=.75)
    axes[1].axvline(11,color="#778899",ls=":",lw=1,alpha=.75)
    axes[0].set_ylabel("Improvement (percentage points)")
    axes[1].legend(fontsize=8)
    physical=select(rows,budget="physical",radius=.1)
    gain=100*col(physical,"prediction")
    fig.supxlabel(f"Physical h=0.10: best minus first = {gain.max()-gain[0]:.3f} pp.  Bars are not SEs of timing differences.",fontsize=9)
    fig.savefig(FIG/"budgets.png",dpi=150)
    def draw(k):
        for line in cursors:
            line.set_xdata([k,k])
        fig.suptitle(f"Same policy, different actuator units  |  k={k}, t={int(mod.ddim_t[k])}, "
                     f"alpha={float(mod.ddim_alphas[k]):.4f}")
    gif(fig,draw,range(20),"budgets.gif")


def formation(rows,law,mod):
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    x=np.linspace(-2.8,2.8,401)
    # Deterministic normal quantiles for a smooth pushforward density estimate.
    z=ndtri(np.linspace(.0001,.9999,5001))
    prefixes=trace(mod,z)
    null=Law(*CFG["models"]["null"])
    def draw(k):
        ax.clear()
        a=rows[k]["a"]
        for b,c in zip([-1,1],["#add8d3","#edc4ad"]):
            ax.fill_between(x,.5*law.component(x,a,b),color=c,alpha=.7,label=f"Weighted B={b:+d}")
        ax.plot(x,law.pdf(x,a),color=COLORS[0],label="Forward mixture")
        ax.plot(x,null.pdf(x,a),color=COLORS[1],ls="--",label="Forward Gaussian")
        prefix=prefixes[k]
        ax.plot(prefix,np.gradient(np.linspace(.0001,.9999,len(z)),prefix),color=COLORS[2],ls=":",label="Actual DDIM prefix")
        ax.axvline(0,color="#444444",lw=1)
        modal="bimodal" if a*law.m2>law.params(a)[1] else "unimodal"
        ax.set(xlim=(-2.8,2.8),ylim=(0,.58),xlabel="Noisy action coordinate",ylabel="Density",
               title=(f"k={k:02d}, training t={int(mod.ddim_t[k])}, alpha={a:.4f}"
                      f"\nForward {modal}; forward sign resolution {rows[k]['sign_R']:.0%}"))
        ax.legend(fontsize=8,ncol=2,loc="upper left")
        ax.text(.99,.96,"DDIM physical peak: 11\nForward sign R ≥50%: 13\nForward two modes: 14",
                transform=ax.transAxes,ha="right",va="top",fontsize=8)
    gif(fig,draw,range(20),"formation.gif")


def trajectories(mod):
    fig,axes=plt.subplots(1,3,figsize=(9,3.8),sharey=True,layout="constrained")
    z=np.array([-.12,-.095,-.05])
    ks=[-1,0,11,19]
    paths=[trace(mod,z,k,.1) for k in ks]
    def draw(j):
        for i,ax in enumerate(axes):
            ax.clear()
            ax.axhline(0,color="#999999",lw=1)
            for k,path,c in zip(ks,paths,COLORS):
                name="Baseline" if k<0 else f"Kick {k}" + (" (over cap)" if k>0 and .1/np.sqrt(1-float(mod.ddim_alphas[k]))>CFG["max_noise_kick"] else "")
                line=ax.plot(range(j+1),path[:j+1,i],label=name,color=c,ls="--" if k<0 else "-")[0]
                if 0<=k<=j:
                    ax.plot(k,path[k,i],"o",color=c,ms=4)
                if j==20:
                    ax.scatter(20,path[-1,i],marker="^" if path[-1,i]>0 else "x",color=line.get_color())
            ax.set(title=f"Initial noise {z[i]:+.3f}",xlabel="Step (20 = output)",xlim=(-.6,20.6),ylim=(-.18,.1))
        axes[0].set_ylabel("Latent / final action")
        axes[-1].legend(fontsize=8)
        state_label = (f"input k={j}, training t={int(mod.ddim_t[j])}, "
                       f"alpha={float(mod.ddim_alphas[j]):.4f}"
                       if j < len(mod.ddim_t) else "final clean output (after last DDIM update)")
        fig.suptitle("DDIM: fixed physical +0.10 (step 19 needs w=3.98 > 1)"
                     f"\n{state_label}; dots = injection; final ▲ = rescue, × = no rescue")
    gif(fig,draw,range(21),"trajectories.gif")


def diagnostics(data,mod):
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,layout="constrained")
    for name,c in zip(["primary","null"],COLORS):
        rows=select(data,model=name,K=20)
        x=col(rows,"logsnr")
        axes[0,0].plot(x,col(rows,"sign_R"),color=c,label=name+" sign")
        axes[0,1].plot(x,col(rows,"finite_R"),color=c,label=name)
        axes[0,1].fill_between(x,col(rows,"R_lo"),col(rows,"R_hi"),alpha=.18,color=c)
        for key,ls in [("plan","-"),("steer","--")]:
            axes[1,0].plot(x,col(rows,key),color=c,ls=ls,label=name+" "+key)
        if name=="primary":
            axes[0,0].plot(x,col(rows,"component_R"),":",color=COLORS[2],label="Latent B")
            axes[1,1].plot(x,col(rows,"entropy"),color=COLORS[2])
    for ax,title in zip(axes.flat,["Forward law: exact resolved fraction","DDPM regeneration: resolved fraction","DDIM openness: re-noised plan vs. prefix","Forward law: component entropy (nats)"]):
        ax.set_title(title,fontsize=11)
        if ax!=axes[1,1]:
            ax.legend(fontsize=8)
    timed=select(data,model="primary",K=20)
    loc=[0,5,11,15,19]
    for ax in axes[0]:
        top=ax.twiny()
        top.set_xlim(ax.get_xlim())
        top.set_xticks([timed[j]["logsnr"] for j in loc])
        top.set_xticklabels([str(int(mod.ddim_t[j])) for j in loc],fontsize=7)
        top.set_xlabel("Diffusion training index t",fontsize=8,labelpad=3)
    for ax in axes[1]:
        ax.set_xlabel("Input log-SNR (noisy → clean)")
    fig.supxlabel("DDPM shading: pointwise 95% bootstrap intervals across bases, not timing contrasts.",fontsize=9)
    fig.savefig(FIG/"diagnostics.png",dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    FIG.mkdir(exist_ok=True)
    VID.mkdir(exist_ok=True)
    data=read("diagnostics")
    law=Law(*CFG["models"]["primary"])
    mod=model(law,20)
    diagnostics(data,mod)
    formation(select(data,model="primary",K=20),law,mod)
    trajectories(mod)
    budget_chart(select(read("steering"),model="primary",K=20,clip="off"), mod)


if __name__=="__main__":
    main()


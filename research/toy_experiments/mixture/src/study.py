"""Run gates first, preserve numeric curves, then render using visualize.py."""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
import torch

from kernel import CFG, ROOT, W, Predictor, execute, model, tensor
from law import Law
import measure

OUT = ROOT/"results"


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def steering(label,law,K,clip,z,cal):
    mod = model(law,K,False if clip=="off" else clip)
    pred = Predictor(law,mod)
    base = W.ddim_sample(mod,{},tensor(z)).flatten().numpy()
    cal_base = pred.transport(cal,0,K)
    rows = []
    for k,a in enumerate(pred.a):
        scale = pred.scale[k]
        assert np.array_equal(execute(mod,z,k,0),base)
        prefix = pred.transport(cal,0,k)
        def rms(w):
            final = pred.transport(prefix+scale*w,k,K)
            return np.sqrt(np.mean((final-cal_base)**2))
        cap = CFG["max_noise_kick"]
        target = CFG["rms_target"]
        matched = brentq(lambda w:rms(w)-target,0,cap) if rms(cap)>=target else np.nan
        budgets = [(kind,r,r if kind=="noise" else r/scale)
                   for kind in ("physical","noise") for r in CFG["radii"]]
        budgets.append(("rms",target,matched))
        for kind,r,w in budgets:
            row = dict(model=label,K=K,clip=clip,k=k,t=int(mod.ddim_t[k]),a=a,
                       budget=kind,radius=r,w=w,h=w*scale,max_rms=rms(cap))
            fields = dict.fromkeys(("forward","prediction","threshold","rescue","empirical","se","eval_rms",
                                    "near_zero_rms","action_at_limit","prefix_density"),np.nan)
            if np.isfinite(w):
                h = w*scale
                cut = pred.threshold(k,h)
                gain = .5-ndtr(cut)
                final = execute(mod,z,k,w)
                delta = (final>0).astype(int)-(base>0)
                assert np.array_equal(delta,((z>cut)&(z<0)).astype(int))
                se = np.sqrt(gain*(1-gain)/len(z))
                assert abs(delta.mean()-gain)<5*se+1/len(z)
                movement = (final-base)**2
                fields.update(forward=law.gain(a,h),prediction=gain,threshold=cut,rescue=2*gain,
                              empirical=delta.mean(),se=se,eval_rms=np.sqrt(movement.mean()),
                              near_zero_rms=np.sqrt(movement[abs(base)<.1].mean()),
                              action_at_limit=(abs(final)>=1).mean() if clip!="off" else np.nan,
                              prefix_density=pred.gain(k,1e-5)/1e-5)
            rows.append(row|fields)
    return rows


def diagnostics(label,law,K,seed):
    mod = model(law,K)
    P,M = CFG["points"],CFG["regenerations"]
    gen = torch.Generator().manual_seed(seed)
    obs = torch.zeros(1)
    draw = lambda *shape: torch.randn(shape,generator=gen,dtype=torch.float64)
    feature = lambda x: {"sign": np.where(x[:,0,:]>0,1.,-1.)}
    clean = W.ddpm_sample(mod,{"state":obs[None]},P,gen)[0]
    levels = mod.ddim_t.numpy()
    sums,_ = measure.stage2a_policy(mod,obs,clean,draw(P,1,1),levels,M,gen,feature)
    res = measure.curves_from_summary(sums,M,200,np.random.default_rng(seed))["sign"]
    z = draw(P,1,1)
    opens,_,_ = measure.stage2b_policy(mod,obs,z,draw(P,M,1,1),range(K),feature,draw(P,M,1,1))
    # Under every symmetric sign-preserving baseline the population variance of +/-1 is 1.
    curves = {key:W.open_fraction(val["sign"],1.) for key,val in opens.items()}
    open_se = {key:val["sign"].var(axis=2,ddof=1)[:,:,0].std(axis=1,ddof=1)/np.sqrt(P)
               for key,val in opens.items()}
    rows = []
    ls = W.logsnr(mod,levels)
    for k,a in enumerate(mod.ddim_alphas.numpy()):
        lo,hi=np.quantile(res["boot"][:,k],[.025,.975])
        rows.append(dict(model=label,K=K,k=k,a=a,logsnr=ls[k],**law.features(a),
                         finite_R=res["R"][k],R_lo=lo,R_hi=hi,plan=curves["plan"][k],
                         steer=curves["steer"][k],plan_se=open_se["plan"][k],steer_se=open_se["steer"][k]))
    stats = []
    for field in ("sign_R","component_R","finite_R","plan","steer"):
        raw = np.array([r[field] for r in rows])
        if np.isnan(raw).all():
            continue
        # Open falls; measure crossings of closed=1-open, not of a reversed timestep axis.
        rising = 1-raw if field in curves else raw
        s = W.curve_stats(ls,rising)
        record = dict(model=label,K=K,feature=field,**s)
        for num in (.1,.5,.9):
            _,left,right=W.crossing(ls,W.monotone(rising),num)
            record[str(num)]="left" if left else "missing" if right else "observed"
        if field=="finite_R":
            boot_stats=W.curve_stats(ls,res["boot"])
            for key in ("mid","width"):
                vals=boot_stats[key]
                record[key+"_complete"]=np.isfinite(vals).mean()
                record[key+"_lo"],record[key+"_hi"]=np.nanquantile(vals,[.025,.975])
        else:
            for key in ("mid","width"):
                record.update({key+s:np.nan for s in ("_complete","_lo","_hi")})
        stats.append(record)
    return rows,stats


def main():
    torch.set_num_threads(1)
    seed = CFG["seeds"]
    z = np.random.default_rng(seed["evaluation"]).normal(size=CFG["evaluation_size"])
    cal = np.random.default_rng(seed["calibration"]).normal(size=CFG["calibration_size"])
    rows,diag,stats = [],[],[]
    for label,params in CFG["models"].items():
        law = Law(*params)
        for K in CFG["steps"]:
            for clip in (("off","clean","all") if label=="primary" else ("off",)):
                rows.extend(steering(label,law,K,clip,z,cal))
            d,s = diagnostics(label,law,K,seed["diagnostics"])
            diag.extend(d)
            stats.extend(s)
    d,s = diagnostics("null_repeat",Law(*CFG["models"]["null"]),20,seed["null_repeat"])
    # Radius-response curves parametrized by exact conditional rescue quantiles.
    # For any q, the threshold initial normal is Phi^-1((1-q)/2).
    from scipy.special import ndtri
    response=[]
    for label,params in CFG["models"].items():
        pred=Predictor(Law(*params),model(Law(*params),20))
        for k in range(20):
            for q in np.linspace(0,.95,96):
                h=-pred.transport(ndtri((1-q)/2),0,k)
                response.append(dict(model=label,k=k,rescue=q,physical_radius=h,noise_radius=h/pred.scale[k]))
    save("radius_response",response)
    save("steering",rows)
    save("diagnostics",diag+d)
    save("windows",stats+s)


if __name__ == "__main__":
    main()


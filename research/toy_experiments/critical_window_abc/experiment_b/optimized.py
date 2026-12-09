"""Physical diagnostics of task-optimized commands, not random calibration directions."""
import csv
import numpy as np
from oracle import HERE, p, save


def main():
    data=np.load(HERE/"paired_0.05.npz")
    z,d,g=data["z"],data["side"],data["goal"]
    r,e=z.T
    grid=p.Grid(20)
    base_r=grid.route(r,0,20)
    base_e=grid.prefix_e[-1]*e
    start_good=abs(.25*base_e-g)<=p.TOL
    rows=[]
    with (HERE.parent/"experiment_a/results/calibrated_authority.csv").open() as stream:
        matched={(int(row["k"]),row["actuator"]):float(row["calibrated_gamma"])
                 for row in csv.DictReader(stream)}
    for k,a in enumerate(grid.a):
        h=np.sqrt(1-a) if k else 1.
        ur=grid.center(r,k,False)
        ue=grid.prefix_e[k]*e
        cr=grid.center(r,k,True)
        ce=np.sqrt(a*grid.a[k-1])*grid.prefix_e[k-1]*e if k else np.zeros_like(e)
        J=grid.suffix_e[k]
        t=p.inverse(lambda x:grid.route(x,k,grid.K),p.R_MIN)
        arms=[("native",cr,ce,h,None),("kick",ur,ue,h,None),
              ("physical25",ur,ue,.25,None),("physical50",ur,ue,.50,None),
              ("zero",cr,ce*0,h,None),("permute",cr,ce[data["perm"]],h,None)]
        for name,x,y,scale in (("native",cr,ce,h),("kick",ur,ue,h),("physical",ur,ue,1.)):
            gamma=matched[k,name]
            if np.isfinite(gamma):
                arms.append((name+"_RMS",x,y,scale*gamma,None))
            if name!="physical":
                for H in (.25,.50):
                    arms.append((name+"_and_H"+str(H),x,y,scale,H))
        for name,x,y,radius,H in arms:
            rlo,rhi=d*x-radius,d*x+radius
            elo,ehi=y-radius,y+radius
            if H is not None:
                rlo,rhi=np.maximum(rlo,d*ur-H),np.minimum(rhi,d*ur+H)
                elo,ehi=np.maximum(elo,ue-H),np.minimum(ehi,ue+H)
            box=(rlo<=rhi)&(elo<=ehi)
            route=(rhi>t)
            L,U=(g-p.TOL)/(.25*J),(g+p.TOL)/(.25*J)
            endpoint=(elo<=U)&(ehi>=L)
            exact=box&route&endpoint
            # Ordered projection: least componentwise violation, then closest
            # input to the uncontrolled prefix. Inward nudges avoid open edges.
            lower=np.minimum(rhi,np.maximum(rlo,t+1e-9))
            yr=d*np.clip(d*ur,lower,rhi)
            low=np.clip(L,elo,ehi)
            high=np.clip(U,elo,ehi)
            margin=np.minimum(np.maximum(0.,high-low)/2,1e-10)
            ye=np.clip(ue,low+margin,high-margin)
            out_r=grid.route(yr,k,grid.K)
            out_e=J*ye
            dr,de=out_r-base_r,out_e-base_e
            delta_path=p.trajectory(np.column_stack((dr,de)))[:,:,1]
            clear=.6*d*out_r-.35
            attained=box&(clear>0)&(abs(.25*out_e-g)<=p.TOL+1e-13)
            w=np.maximum(abs(yr-cr),abs(ye-ce))/h
            kick=np.maximum(abs(yr-ur),abs(ye-ue))
            for mag in ("mix",*p.TARGETS):
                group=np.isin(abs(g),(.1,.3)) if mag=="mix" else abs(g)==mag
                for label,sub in (("all",group),("wrong_sign_good_endpoint",group&(d*r<0)&start_good),
                                  ("wrong_sign_bad_endpoint",group&(d*r<0)&~start_good),
                                  ("initially_bad_endpoint",group&~start_good)):
                    ix=sub&box
                    def avg(v):
                        return v[ix].mean() if ix.any() else np.nan
                    rows.append(dict(k=k,arm=name,mag=mag,stratum=label,n=sub.sum(),
                                     box_fraction=box[sub].mean(),joint=exact[sub].mean(),
                                     attained=attained[sub].mean(),endpoint_success=(box&endpoint)[sub].mean(),
                                     mean_signed_clearance=avg(clear),mean_abs_endpoint_error=avg(abs(.25*out_e-g)),
                                     mean_abs_peak_route_shift=avg(.8*abs(dr)),
                                     mean_abs_landing_shift=avg(.25*abs(de)),
                                     landing_segment_rms=np.sqrt(avg(np.mean(delta_path[:,6:]**2,axis=1))),
                                     vertex_rms=np.sqrt(avg(np.mean(delta_path**2,axis=1))),
                                     mean_w_inf=avg(w),mean_w_minus_e_inf=avg(kick/h),mean_y_minus_u_inf=avg(kick)))
    save("optimized.csv",rows)


if __name__=="__main__":
    main()

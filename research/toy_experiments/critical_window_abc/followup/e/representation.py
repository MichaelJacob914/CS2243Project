"""Candidate selection uses only prefix RMS and the independently frozen A authority."""
import json
import numpy as np
from scipy.special import ndtri
from ecoordinates import E,STUDY,Decoder,read,write


def main():
    g=Decoder(0,"cpu").grid
    def primary(r):
        return r["model"]=="route75" and r["K"]=="20" and r["schedule"]=="cosine" and r["clip"]==r["flow"]=="False" and r["init"]=="normal"
    def authority(r):
        return primary(r) and r["actuator"]=="native" and r["event"]=="safe" and float(r["budget"])==1.
    A=STUDY/"experiment_a/results"
    reversal={int(r["k"]):float(r["Q_integral"]) for r in read(A/"curves.csv") if authority(r)}
    post={int(r["k"]):float(r["posterior_actual"]) for r in read(A/"posterior.csv") if primary(r)}
    onset=int(next(r["onset_k"] for r in read(A/"windows.csv") if authority(r)))
    # Deterministic 65536 midpoint normal ranks per coordinate, independent product.
    z=ndtri((np.arange(65536)+.5)/65536)
    table=read(STUDY/"experiment_b/curves.csv")
    rows=[]
    for k in range(g.K):
        u=g.center(z,k,False)
        e=g.prefix_e[k]*z
        h=np.sqrt(1-g.a[k]) if k else 1.
        c=g.center(z,k,True)
        ce=np.sqrt(g.a[k]*g.a[k-1])*g.prefix_e[k-1]*z if k else np.zeros_like(z)
        dr=(g.center(z+1e-5,k,False)-g.center(z-1e-5,k,False))/2e-5
        slope=np.dot(z,u)/np.dot(z,z)
        row=dict(k=k,alpha=g.a[k],prefix_rms=np.sqrt(np.mean((u-z)**2+(e-z)**2)/2),
                 route_rms=np.sqrt(np.mean((u-z)**2)),endpoint_rms=np.sqrt(np.mean((e-z)**2)),
                 route_sd=u.std(),endpoint_sd=e.std(),route_abs_lt_05=np.mean(abs(u)<.5),
                 route_linear_slope=slope,route_nonlinear_residual_rms=np.sqrt(np.mean((u-slope*z)**2)),
                 route_excess_kurtosis=np.mean(u**4)/np.mean(u**2)**2-3,
                 posterior_clean_sign_agreement=post[k],prefix_dr_dz_median=np.median(dr),
                 prefix_dr_dz_p10=np.quantile(dr,.1),prefix_dr_dz_p90=np.quantile(dr,.9),
                 prefix_de_dz=g.prefix_e[k],safe_reversal=reversal[k])
        # Uniform command in [-1,1]^2, not SAC Gaussian-tanh exploration.
        from pilot import inverse,R_MIN
        t=inverse(lambda x:g.route(x,k,g.K),R_MIN)
        route=np.clip((c+h-t)/(2*h),0,1).mean()
        for label,mag in (("easy",.1),("hard",.3)):
            lo=(mag-.05)/(.25*g.suffix_e[k]); hi=(mag+.05)/(.25*g.suffix_e[k])
            end=np.maximum(0,np.minimum(ce+h,hi)-np.maximum(ce-h,lo)).mean()/(2*h)
            row["random_uniform_"+label]=route*end
            row["oracle_"+label]=float(next(r["joint_exact"] for r in table if r["d"]=="0.25" and
                r["arm"]=="native" and int(r["k"])==k and float(r["mag"])==mag))
        for m in ("random_uniform","oracle"):
            row[m+"_all"]=(row[m+"_easy"]+row[m+"_hard"])/2
        rows.append(row)
    write(E/"representation.csv",rows)
    eligible=[r for r in rows if r["k"] in (4,5,6) and r["k"]<onset and r["safe_reversal"]>=.95]
    k=max(eligible,key=lambda r:(r["prefix_rms"],-r["k"]))["k"]
    result=dict(selected_k=k,eligible=[r["k"] for r in eligible],
        onset=onset,rule="maximize RMS(prefix-z) among k4/5/6 with k<onset and Qsafe>=.95; earlier tie",
        easy_U_difference=rows[k]["oracle_easy"]-rows[0]["oracle_easy"],comparable_easy=
        bool(abs(rows[k]["oracle_easy"]-rows[0]["oracle_easy"])<=.02))
    path=E/"selection.json"
    if path.exists():
        assert json.loads(path.read_text())==result, "Selection differs from the frozen specification"
    else:
        path.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

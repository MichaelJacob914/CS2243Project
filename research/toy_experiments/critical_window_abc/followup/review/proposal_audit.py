"""Independent proposal-volume calculation: integrate over normal ranks, not stored MC."""
from base_audit import *
from factorial_audit import suffix_cut

def main():
    aa=levels(); k=6; s=np.sqrt(1-aa[k]); jr=np.sqrt(aa[1:]*aa[:-1])+np.sqrt((1-aa[1:])*(1-aa[:-1]))
    beta=np.sqrt(aa[k]*aa[k-1])*np.prod(jr[:k-1]);J=jr[k:].prod()
    z=ndtri((np.arange(2**20)+.5)/(2**20)); c=prefix(z,k,aa)[1];threshold=suffix_cut(aa,k,.25,.35)
    cases=[]
    for mag in (.1,.3):
        l,h=(mag-.05)/(.25*J),(mag+.05)/(.25*J)
        for name,wlo in (("uniform",-1),("directed",.75)):
            rfrac=np.clip((c+s-threshold)/((1-wlo)*s),0,1)
            efrac=np.maximum(0,np.minimum(beta*z+s,h)-np.maximum(beta*z+wlo*s,l))/((1-wlo)*s)
            cases.append(dict(mag=mag,law=name,hit=rfrac.mean()*efrac.mean(),reachable=(rfrac>0).mean()*(efrac>0).mean()))
    print(cases)
    (HERE/"proposal_audit.json").write_text(json.dumps(cases,indent=2)+"\n")

if __name__=="__main__":main()

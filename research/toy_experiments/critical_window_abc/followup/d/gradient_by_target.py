"""Terminal policy-gradient signal by replay target; no additional training or reward calls."""
import torch
from study_d import CELLS,HERE,SEEDS,Learner,configure,contexts,location,write_rows
from diagnostics import gradient_snr


if __name__=="__main__":
    rows=[]
    for seed in SEEDS["training"]:
        obs=contexts(seed)
        hard=obs[:,1].abs()>.8
        for cell in CELLS:
            path=location(seed,cell)
            if not (path/"final.json").exists():
                continue
            configure(2243407)
            saved=torch.load(path/"latest.pt",weights_only=True)["learner"]
            learner=Learner("cpu")
            learner.restore(saved)
            for target,mask in (("easy",~hard),("hard",hard)):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(2243407)
                    result=gradient_snr(learner,obs[mask],saved)
                rows.append(dict(seed=seed,cell=cell,target=target,batches=64,batch_size=256,
                                 temperature=saved["log_alpha"].exp().item(),**result))
    write_rows(HERE/"gradient_snr_by_target.csv",rows)

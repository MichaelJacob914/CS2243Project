"""Exercise real C optimizer/replay/RNG resume using a tiny CPU-only unit fixture."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"experiment_c"))
import train

def compare(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
        return 1
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return sum(compare(a[key],b[key]) for key in a)
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        return sum(compare(x,y) for x,y in zip(a,b))
    assert a==b
    return 0

def main():
    # Only the fixture uses twelve labels. No study runs or source files are changed.
    train.WARM=4
    seed=train.SEEDS["unit_test"]
    kwargs=dict(k=2,seed=seed,arm="native",bound=1.,mode="raw",ratio=1,device="cpu")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        tmp=Path(tmp)
        train.ROOT=tmp/"straight"
        regular=train.run(**kwargs,horizon=12)
        reference=next((train.ROOT/"runs").glob("*/latest.pt"))
        train.ROOT=tmp/"resumed"
        train.run(**kwargs,horizon=8)
        partial=next((train.ROOT/"runs").glob("*/latest.pt"))
        resume=partial.parent.with_name(partial.parent.name.replace("_n8_","_n12_"))
        resume.mkdir()
        shutil.copy2(partial,resume/partial.name)
        result=train.run(**kwargs,horizon=12)
        with_ref=torch.load(reference,weights_only=True)
        with_restore=torch.load(resume/"latest.pt",weights_only=True)
        count=0
        for key in ("learner","rng","actions","rewards","n"):
            count+=compare(with_ref[key],with_restore[key])
        equal_test=regular["untouched"]==result["untouched"] and regular["held_out"]==result["held_out"]
        assert equal_test
        report=dict(device="cpu",warm_fixture=4,labels_fixture=12,checkpoint_after_labels=8,updates=8,matching_tensor_fields=count,
                    replay_optimizers_networks_rng_bitwise_equal=True,untouched_evaluations_equal=equal_test)
        (HERE/"resume_check.json").write_text(json.dumps(report,indent=2)+"\n")
        print(report)

if __name__=="__main__": main()

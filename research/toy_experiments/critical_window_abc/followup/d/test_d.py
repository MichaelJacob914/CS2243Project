import unittest
import numpy as np
import torch
from study_d import ObservedReplay,collector,contexts,masks,SEEDS,WARM


class TreatmentContracts(unittest.TestCase):
    def test_only_observed_hard_labels_reweighted_without_task_or_rng_change(self):
        ids=np.array([-1,0,0,0,1,1,1,2,2,2,3,3,3])
        y=np.array([0,0,1,0,0,1,0,0,1,0,0,0,1])
        p=ObservedReplay(ids,123)
        for i in range(12): # stratum 3 has no visible success yet
            p.see(i,y[i])
        ix=np.tile(np.arange(12),4)
        rng=torch.get_rng_state()
        out=p.enrich(ix)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(np.array_equal(ids[ix],ids[out]))
        self.assertTrue(np.array_equal(ix[ids[ix]==3],out[ids[ix]==3]))
        self.assertTrue(np.array_equal(ix[ids[ix]<0],out[ids[ix]<0]))
        self.assertLess(out.max(),12)
        for s in (0,1,2):
            self.assertEqual(y[out[ids[ix]==s]].sum(),(ids[ix]==s).sum()//2)

    def test_corner_uses_only_known_task_and_preserves_original_torch_stream(self):
        seed=SEEDS["training"][0]
        o=contexts(seed)
        rng=torch.get_rng_state()
        src,cmd=collector(seed,o,True)
        random_z=o.clone()
        random_z[:,-2:]*=-5
        src2,cmd2=collector(seed,random_z,True)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(cmd,cmd2))
        self.assertTrue(np.array_equal(src,src2))
        self.assertFalse((src[:WARM]==2).any())
        hard,_=masks(o)
        self.assertFalse((src[~hard]==2).any())
        mask=src==2
        self.assertTrue(torch.equal(cmd[mask].sign(),o[mask,:2].sign()))
        self.assertGreaterEqual(cmd[mask].abs().min().item(),.75)
        self.assertLessEqual(cmd[mask].abs().max().item(),1.)


if __name__=="__main__":
    unittest.main()

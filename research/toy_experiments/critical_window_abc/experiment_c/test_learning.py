"""Fast numerical contracts, no science runs or feedback from evaluation banks."""
import unittest
import numpy as np
import torch
from analyze import crossing
from environment import SEEDS, make_contexts
from learner import Learner
from train import configure, FeatureMap


class LearningContracts(unittest.TestCase):
    def test_distillation_detached_and_updates_all_modules(self):
        configure(SEEDS["unit_test"])
        model=Learner("cpu")
        obs=make_contexts(SEEDS["unit_test"],256)
        action=torch.linspace(-1,1,len(obs))[:,None].repeat(1,2)
        reward=torch.arange(len(obs)).remainder(2).float()
        class DetachedDecoder:
            def decode(self, prepared, command):
                if torch.is_grad_enabled() or command.requires_grad:
                    raise AssertionError("Distillation sampler participated in autograd")
                self.proposals=command
                return command+prepared
        dec=DetachedDecoder()
        before={key:next(getattr(model,key).parameters()).detach().clone() for key in ("actor","qa","qw")}
        metrics=model.update(obs[:,:5],obs,action,reward,obs,obs[:,:5],torch.zeros_like(action),dec)
        self.assertTrue(torch.isfinite(metrics).all())
        self.assertGreater(dec.proposals.abs().max().item(),1.)
        self.assertEqual(model.updates,1)
        self.assertNotEqual(model.log_alpha.item(),0.)
        for key,param in before.items():
            self.assertFalse(torch.equal(param,next(getattr(model,key).parameters())))

    def test_two_checkpoint_crossing(self):
        n=np.arange(5)*1024
        tm=np.arange(5)*2.
        self.assertEqual(crossing(n,tm,np.array([0.,.5,.1,.4,.5]),.3),(True,3072,6.))
        self.assertEqual(crossing(n,tm,np.array([0.,.3,.4,.1,.5]),.3),(False,4096,8.))

    def test_all_steps_expose_same_primary_information(self):
        obs=make_contexts(SEEDS["unit_test"],256)
        self.assertTrue(torch.equal(FeatureMap("raw",obs,"cpu")(obs),obs))
        a=FeatureMap("duplicate",obs,"cpu")(obs)
        b=FeatureMap("prefix",obs,"cpu")(obs)
        self.assertEqual(a.shape,b.shape)
        self.assertEqual(a.shape[1],9)
        self.assertTrue(torch.equal(a[:,:7],b[:,:7]))
        self.assertTrue(torch.equal(b[:,:7],obs))


if __name__=="__main__":
    unittest.main()

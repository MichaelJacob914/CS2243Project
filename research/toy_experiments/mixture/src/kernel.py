"""Repository executor with an exact epsilon oracle; independent NumPy map for inversion."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/exp14"))
from adsrl.sampler import ddim_step, steered_ddim_sample
import windows as W

CFG = json.loads((ROOT/"config.json").read_text())


def model(law, K, clipped=False):
    T = CFG["training_levels"]
    offset = CFG["cosine_offset"]
    grid = torch.arange(T+1, dtype=torch.float64)/T
    curve = torch.cos((grid+offset)/(1+offset)*np.pi/2)**2
    beta = (1-curve[1:]/curve[:-1]).clamp(0,.999)
    beta = beta.float()
    alpha = (1-beta).cumprod(0).double()
    beta = beta.double()
    prev = torch.cat((alpha.new_ones(1),alpha[:-1]))
    # Exactly K input levels (K=8 uses stride 12, not nine range(0,100,12) levels).
    times = torch.arange(K-1,-1,-1)*(T//K)
    a = alpha[times]
    def epsilon(x,t,cond=None):
        level = alpha[t].reshape_as(x)
        v = 1-level+level*law.tau2
        u = (level*law.m2).sqrt()
        return (1-level).sqrt()*(x-u*torch.tanh(u*x/v))/v
    clips = CFG["clipped"] if clipped else dict.fromkeys(CFG["clipped"])
    if clipped == "clean":
        clips = dict(clean=1, epsilon=None, action=None)
    return SimpleNamespace(network=epsilon, use_ddim=True, ddim_t=times, ddim_alphas=a,
        ddim_alphas_prev=torch.cat((a[1:],a.new_ones(1))), ddim_sqrt_one_minus_alphas=(1-a).sqrt(),
        denoised_clip_value=clips["clean"],eps_clip_value=clips["epsilon"],final_action_clip_value=clips["action"],
        denoising_steps=T,horizon_steps=1,action_dim=1,alphas_cumprod=alpha,
        sqrt_recip_alphas_cumprod=alpha.rsqrt(),sqrt_recipm1_alphas_cumprod=(1/alpha-1).sqrt(),
        ddpm_mu_coef1=beta*prev.sqrt()/(1-alpha),ddpm_mu_coef2=(1-prev)*(1-beta).sqrt()/(1-alpha),
        ddpm_var=beta*(1-prev)/(1-alpha))


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float64).reshape(-1,1,1)


def execute(mod,z,k,w,kick=True):
    x = tensor(z)
    return steered_ddim_sample(mod,{},x,k,torch.full_like(x,float(w)),kick=kick).flatten().numpy()


def trace(mod,z,k=-1,h=0):
    x = tensor(z)
    states = []
    for j in range(len(mod.ddim_t)):
        if j == k:
            x = x+h
        states.append(x.flatten().numpy())
        x = ddim_step(mod,x,j,{})[0]
    if mod.final_action_clip_value is not None:
        x = x.clamp(-mod.final_action_clip_value,mod.final_action_clip_value)
    return np.array([*states,x.flatten().numpy()])


class Predictor:
    def __init__(self,law,mod):
        self.law = law
        self.mod = mod
        self.a = mod.ddim_alphas.numpy()
        self.b = mod.ddim_alphas_prev.numpy()
        self.scale = np.r_[1,np.sqrt(1-self.a[1:])]

    def transport(self,x,start,stop):
        for j in range(start,stop):
            a,b = self.a[j], self.b[j]
            clean = self.law.clean(x,a)
            if self.mod.denoised_clip_value is not None:
                clean = np.clip(clean,-self.mod.denoised_clip_value,self.mod.denoised_clip_value)
            eps = (x-np.sqrt(a)*clean)/np.sqrt(1-a)
            if self.mod.eps_clip_value is not None:
                eps = np.clip(eps,-self.mod.eps_clip_value,self.mod.eps_clip_value)
            x = np.sqrt(b)*clean + np.sqrt(1-b)*eps
        if stop == len(self.a) and self.mod.final_action_clip_value is not None:
            x = np.clip(x,-self.mod.final_action_clip_value,self.mod.final_action_clip_value)
        return x

    def threshold(self,k,h):
        return brentq(lambda z:self.transport(z,0,k)+h,-12,0) if h else 0.

    def gain(self,k,h):
        return 0.5-ndtr(self.threshold(k,h))


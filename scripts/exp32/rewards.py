"""exp32 reward models, all differentiable in the image (B, 3, H, W) in [0, 1].

Standard text-to-image reward / alignment scorers used by the test-time steering literature (DNO, ReNO, DAS, FK
steering):
  aesthetic   LAION improved aesthetic predictor (MLP on normalized CLIP ViT-L/14 image embeddings), score ~1-10
  clip        CLIPScore, 100 * cos(image, text) with OpenAI CLIP ViT-L/14 (prompt fidelity)
  pickscore   PickScore_v1 (CLIP-H fine-tuned on Pick-a-Pic), logit_scale * cos(image, text)
  hps         HPSv2.1 (open_clip ViT-H-14), cos(image, text)
  imagereward ImageReward-v1.0 (BLIP + MLP), standardized score
Each scorer: score(img, prompt) -> (B,) tensor, higher = better. Weights load from the HF cache filled by prepare.py.
Preprocessing follows each model's own (resize short side to 224 bicubic, center crop, its normalization), done in
torch so gradients flow.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def clip_preprocess(img: torch.Tensor, size: int = 224) -> torch.Tensor:
    h, w = img.shape[-2:]
    s = size / min(h, w)
    x = F.interpolate(img, size=(round(h * s), round(w * s)), mode="bicubic", align_corners=False, antialias=True)
    t, l = (x.shape[-2] - size) // 2, (x.shape[-1] - size) // 2
    x = x[..., t:t + size, l:l + size]
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


class _TextCache:
    def __init__(self):
        self._c = {}

    def get(self, prompt, fn):
        if prompt not in self._c:
            with torch.no_grad():
                self._c[prompt] = fn(prompt)
        return self._c[prompt]


class ClipL14:
    """OpenAI CLIP ViT-L/14, shared by CLIPScore and the aesthetic predictor."""

    def __init__(self, device):
        from transformers import CLIPModel, CLIPTokenizer
        self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.bfloat16).to(device).eval()
        self.tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        self.model.requires_grad_(False)
        self.device = device
        self.text = _TextCache()

    def image_emb(self, img):
        e = self.model.get_image_features(pixel_values=clip_preprocess(img).to(torch.bfloat16)).float()
        return F.normalize(e, dim=-1)

    def text_emb(self, prompt):
        def f(p):
            t = self.tok([p], padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(self.device)
            return F.normalize(self.model.get_text_features(**t).float(), dim=-1)
        return self.text.get(prompt, f)


class ClipScore:
    def __init__(self, clip: ClipL14):
        self.clip = clip

    def score(self, img, prompt):
        return 100.0 * (self.clip.image_emb(img) * self.clip.text_emb(prompt)).sum(-1)


class Aesthetic:
    """github.com/christophschuhmann/improved-aesthetic-predictor (sac+logos+ava1-l14-linearMSE)."""

    def __init__(self, clip: ClipL14, mlp_path: str):
        self.clip = clip
        self.mlp = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                                 nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
        sd = torch.load(mlp_path, map_location="cpu", weights_only=True)
        self.mlp.load_state_dict({k.replace("layers.", ""): v for k, v in sd.items()})
        self.mlp.to(clip.device).eval().requires_grad_(False)

    def score(self, img, prompt=None):
        return self.mlp(self.clip.image_emb(img)).squeeze(-1)


class PickScore:
    def __init__(self, device):
        from transformers import AutoProcessor, CLIPModel
        self.model = CLIPModel.from_pretrained("yuvalkirstain/PickScore_v1", torch_dtype=torch.bfloat16).to(device).eval()
        self.model.requires_grad_(False)
        self.tok = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K").tokenizer
        self.device = device
        self.text = _TextCache()

    def score(self, img, prompt):
        def f(p):
            t = self.tok([p], padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(self.device)
            return F.normalize(self.model.get_text_features(**t).float(), dim=-1)
        te = self.text.get(prompt, f)
        ie = F.normalize(self.model.get_image_features(pixel_values=clip_preprocess(img).to(torch.bfloat16)).float(), dim=-1)
        return self.model.logit_scale.exp().float() * (ie * te).sum(-1)


class HPSv21:
    """HPSv2.1 (Wu et al. 2023): open_clip ViT-H-14 with the HPS_v2.1 checkpoint; score = cos(image, text)."""

    def __init__(self, device):
        import open_clip
        self.model = open_clip.create_model("ViT-H-14", pretrained=None)
        ckpt = torch.load(hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt"), map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model = self.model.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.tok = open_clip.get_tokenizer("ViT-H-14")
        self.device = device
        self.text = _TextCache()

    def score(self, img, prompt):
        def f(p):
            return F.normalize(self.model.encode_text(self.tok([p]).to(self.device)).float(), dim=-1)
        te = self.text.get(prompt, f)
        ie = F.normalize(self.model.encode_image(clip_preprocess(img).to(torch.bfloat16)).float(), dim=-1)
        return (ie * te).sum(-1)


def _import_imagereward():
    """ImageReward's model class, used unchanged, without running the package __init__: that also imports its ReFL
    training code and the HF `datasets` dependency, which scoring does not need. A bare package module with the real
    search path stands in for the package, so `ImageReward.ImageReward` and its relative imports load from the install."""
    import importlib.util
    import sys
    import types
    if "ImageReward" not in sys.modules:
        pkg = types.ModuleType("ImageReward")
        pkg.__path__ = list(importlib.util.find_spec("ImageReward").submodule_search_locations)
        sys.modules["ImageReward"] = pkg
    from ImageReward.ImageReward import ImageReward
    return ImageReward


class ImageRewardScore:
    """ImageReward-v1.0 (Xu et al. 2023), differentiable path as in ReNO (BLIP ViT-L -> cross-attn BERT -> MLP)."""

    def __init__(self, device):
        IR = _import_imagereward()
        cfg = hf_hub_download("THUDM/ImageReward", "med_config.json")
        self.model = IR(device=device, med_config=cfg).to(device)
        sd = torch.load(hf_hub_download("THUDM/ImageReward", "ImageReward.pt"), map_location="cpu", weights_only=False)
        self.model.load_state_dict(sd, strict=False)
        self.model.eval().requires_grad_(False)
        self.device = device
        self.text = _TextCache()

    def score(self, img, prompt):
        def f(p):
            return self.model.blip.tokenizer(p, padding="max_length", truncation=True, max_length=35,
                                             return_tensors="pt").to(self.device)
        t = self.text.get(prompt, f)
        B = img.shape[0]
        emb = self.model.blip.visual_encoder(clip_preprocess(img))
        att = torch.ones(emb.shape[:-1], dtype=torch.long, device=self.device)
        out = self.model.blip.text_encoder(t.input_ids.expand(B, -1), attention_mask=t.attention_mask.expand(B, -1),
                                           encoder_hidden_states=emb, encoder_attention_mask=att, return_dict=True)
        r = self.model.mlp(out.last_hidden_state[:, 0, :].float()).squeeze(-1)
        return (r - self.model.mean) / self.model.std


def load_rewards(names: list[str], device, aesthetic_mlp: str) -> dict:
    """Load the named scorers (any of aesthetic, clip, pickscore, hps, imagereward)."""
    out = {}
    clip = ClipL14(device) if {"aesthetic", "clip"} & set(names) else None
    for n in names:
        if n == "aesthetic":
            out[n] = Aesthetic(clip, aesthetic_mlp)
        elif n == "clip":
            out[n] = ClipScore(clip)
        elif n == "pickscore":
            out[n] = PickScore(device)
        elif n == "hps":
            out[n] = HPSv21(device)
        elif n == "imagereward":
            out[n] = ImageRewardScore(device)
        else:
            raise ValueError(n)
    return out

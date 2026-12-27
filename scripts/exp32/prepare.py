"""exp32 setup (CPU job with internet): reward-model weights, prompt sets and an ImageNet-val subset.

Everything goes to a new folder of ours on scratch (OUT); the shared ImageNet tree is only read.
  python scripts/exp32/prepare.py --out $SCRATCH/exp32_image_bench
Writes OUT/prepare_report.json listing what was fetched; any failed download raises.
"""
import argparse
import io
import json
import os
import random
import tarfile
import urllib.request

import torch
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
from PIL import Image

IMAGENET = "/n/holylfs06/LABS/kempner_shared/Everyone/testbed/vision/imagenet_1k"
PARTI_URL = "https://raw.githubusercontent.com/google-research/parti/main/PartiPrompts.tsv"
AESTHETIC_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
                 "sac%2Blogos%2Bava1-l14-linearMSE.pth")


def fetch(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def drawbench(out_dir):
    """DrawBench (Saharia et al. 2022, 200 prompts, 11 categories), from the HF dataset sayakpaul/drawbench."""
    import pandas as pd
    files = list_repo_files("sayakpaul/drawbench", repo_type="dataset")
    data = [f for f in files if f.endswith((".parquet", ".csv", ".tsv"))]
    assert data, f"no data file in sayakpaul/drawbench: {files}"
    p = hf_hub_download("sayakpaul/drawbench", data[0], repo_type="dataset")
    df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, sep="\t" if p.endswith(".tsv") else ",")
    cols = {c.lower(): c for c in df.columns}
    rows = [{"prompt": str(r[cols["prompts"]]), "category": str(r[cols.get("category", cols["prompts"])])}
            for _, r in df.iterrows()]
    assert len(rows) == 200, f"DrawBench should have 200 prompts, got {len(rows)} from {data[0]}"
    json.dump(rows, open(os.path.join(out_dir, "drawbench.json"), "w"), indent=1)
    return {"source": f"hf:sayakpaul/drawbench/{data[0]}", "n": len(rows)}


def parti(out_dir):
    """PartiPrompts (Yu et al. 2022, 1632 prompts), the TSV from google-research/parti."""
    p = fetch(PARTI_URL, os.path.join(out_dir, "PartiPrompts.tsv"))
    lines = open(p).read().strip().split("\n")
    head = lines[0].split("\t")
    rows = [dict(zip(head, l.split("\t"))) for l in lines[1:]]
    json.dump([{"prompt": r["Prompt"], "category": r["Category"], "challenge": r["Challenge"]} for r in rows],
              open(os.path.join(out_dir, "parti.json"), "w"), indent=1)
    return {"source": PARTI_URL, "n": len(rows)}


def imagenet_val(out_dir, n, seed):
    """Seeded sample of n ImageNet val images (all 50k eligible), resized (short side 256, bicubic) and center-cropped
    to 256 as in DPS / DiT; labels from torchvision's meta.bin (class index = sorted wnid order, DiT's convention)."""
    wnid_to_classes, val_wnids = torch.load(os.path.join(IMAGENET, "meta.bin"), weights_only=False)
    wnids = sorted(wnid_to_classes)
    idx = sorted(random.Random(seed).sample(range(len(val_wnids)), n))
    want = {f"ILSVRC2012_val_{i + 1:08d}.JPEG": i for i in idx}
    img_dir = os.path.join(out_dir, "imagenet_val256")
    os.makedirs(img_dir, exist_ok=True)
    meta = []
    with tarfile.open(os.path.join(IMAGENET, "ILSVRC2012_img_val.tar"), "r:") as tf:
        for m in tf:
            name = os.path.basename(m.name)
            if name not in want:
                continue
            i = want[name]
            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            s = 256 / min(im.size)
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
            l, t = (im.size[0] - 256) // 2, (im.size[1] - 256) // 2
            im = im.crop((l, t, l + 256, t + 256))
            fn = name.replace(".JPEG", ".png")
            im.save(os.path.join(img_dir, fn))
            meta.append({"file": fn, "val_index": i, "wnid": val_wnids[i], "class": wnids.index(val_wnids[i]),
                         "name": wnid_to_classes[val_wnids[i]][0]})
    assert len(meta) == n, f"found {len(meta)} of {n} val images"
    meta.sort(key=lambda r: r["val_index"])
    json.dump(meta, open(os.path.join(out_dir, "imagenet_val256.json"), "w"), indent=1)
    json.dump([wnid_to_classes[w][0] for w in wnids], open(os.path.join(out_dir, "imagenet_classnames.json"), "w"))
    return {"n": n, "seed": seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_val", type=int, default=200)
    args = ap.parse_args()
    data = os.path.join(args.out, "data")
    os.makedirs(data, exist_ok=True)
    rep = {}
    # reward models (HF cache = $HF_HOME)
    rep["clip_l14"] = snapshot_download("openai/clip-vit-large-patch14",
                                        allow_patterns=["*.json", "*.txt", "model.safetensors"])
    rep["pickscore"] = snapshot_download("yuvalkirstain/PickScore_v1",
                                         allow_patterns=["*.json", "*.txt", "model.safetensors"])
    rep["pickscore_processor"] = snapshot_download("laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
                                                   allow_patterns=["*.json", "*.txt"])
    rep["hpsv21"] = hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt")
    rep["imagereward"] = hf_hub_download("THUDM/ImageReward", "ImageReward.pt")
    rep["imagereward_cfg"] = hf_hub_download("THUDM/ImageReward", "med_config.json")
    rep["bert_base_uncased"] = snapshot_download("bert-base-uncased", allow_patterns=["*.json", "*.txt"])
    rep["aesthetic_mlp"] = fetch(AESTHETIC_URL, os.path.join(data, "sac+logos+ava1-l14-linearMSE.pth"))
    import lpips  # noqa: F401  (weights ship with the package; the AlexNet backbone downloads to $TORCH_HOME)
    lpips.LPIPS(net="alex")
    rep["drawbench"] = drawbench(data)
    rep["parti"] = parti(data)
    rep["imagenet_val"] = imagenet_val(data, args.n_val, seed=32)
    json.dump(rep, open(os.path.join(args.out, "prepare_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

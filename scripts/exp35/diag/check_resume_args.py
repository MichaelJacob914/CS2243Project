"""Check that each run's checkpoint args still pass train_adsrl_gr00t's resume check under the current parser.

Usage: python check_resume_args.py <logdir> [...]   (reads run_info-independent checkpoint.pt args; no env, no GPU)
"""
import sys

import torch

import train_adsrl_gr00t as T

for logdir in sys.argv[1:]:
    s = torch.load(f"{logdir}/checkpoint.pt", weights_only=False, map_location="cpu")
    old = s["args"]
    argv = []
    for k, v in old.items():
        argv += [f"--{k}"] + ([str(x) for x in v] if isinstance(v, list) else [str(v)])
    sys.argv = ["train_adsrl_gr00t.py"] + argv
    a, parser = T.parse()
    added = {k: v for k, v in vars(a).items() if k not in old}
    ok = old == {k: v for k, v in vars(a).items() if k in old} and all(
        v == parser.get_default(k) for k, v in added.items())
    print(logdir.rstrip("/").split("/")[-1], "resume OK" if ok else "MISMATCH", "added:", added)

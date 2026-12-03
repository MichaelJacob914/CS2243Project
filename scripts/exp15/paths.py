"""exp15 paths. Every cluster path is a default that an environment variable overrides.

Scripts are run from the repository root (`python scripts/exp15/<script>.py ...`); importing this module puts the
repository, exp14's estimators (scripts/exp14/windows.py, measure.py) and the DSRL/DPPO submodule on sys.path.
"""

from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))

# DPPO checkpoints and datasets (DPPO's own log layout: robomimic/<task>/train.npz, zoo/<run>/..., dp_zoo/, dp_data/)
DPPO_LOG = os.environ.get("EXP15_DPPO_LOG", "/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/log")
# Diffusion Policy (Chi et al. 2023, github.com/real-stanford/diffusion_policy) checkout, used for its networks/envs
DP_CODE = os.environ.get("EXP15_DP_CODE", "/n/home12/mgjacob/steering-timing-poc-20261021/third_party/diffusion_policy")
DP_ZOO = os.path.join(DPPO_LOG, "dp_zoo")  # slimmed Diffusion Policy checkpoints written by dp_fetch.py
DP_DATA = os.path.join(DPPO_LOG, "dp_data")  # Diffusion Policy low-dim datasets
# pi0.5 / LIBERO (venv and caches as in requirements-lock-pi05.txt)
PI05_ROOT = os.environ.get("EXP15_PI05_ROOT", "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05")

sys.path[:0] = [p for p in (REPO, os.path.join(REPO, "scripts", "exp14"), os.path.join(REPO, "dsrl", "dppo"),
                            os.path.join(REPO, "dsrl"), HERE) if p not in sys.path]
if DP_CODE not in sys.path:
    sys.path.append(DP_CODE)
os.environ.setdefault("DPPO_LOG_DIR", DPPO_LOG)
os.environ.setdefault("DPPO_DATA_DIR", DPPO_LOG)

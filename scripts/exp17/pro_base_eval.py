"""Base pi0/pi0.5 success on LIBERO-PRO perturbed suites (exp17): Charles's scripts/pi0/base_eval.py, unchanged,
with its LiberoVecEnv swapped for adsrl_pi0.env_pro.ProLiberoVecEnv. Same arguments, e.g.
    python scripts/exp17/pro_base_eval.py --model pi05 --query_freq 10 --suite libero_10_swap --tasks 0 1 2 \
        --episodes 50 --n_envs 8 --out <csv>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), os.path.join(os.path.dirname(HERE), "pi0")]

import adsrl_pi0.env as E  # noqa: E402
from adsrl_pi0.env_pro import ProLiberoVecEnv  # noqa: E402

E.LiberoVecEnv = ProLiberoVecEnv  # base_eval.main imports LiberoVecEnv from adsrl_pi0.env at call time

import base_eval  # noqa: E402

if __name__ == "__main__":
    base_eval.main()

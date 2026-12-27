"""exp38 N1 follow-up: are pi0.5 RoboCasa's unsteered action chunks multimodal where the window comes early?
Per state (k0 samples of control_authority.py --k0_samples): project the executed chunk on its top principal component
and compute Sarle's bimodality coefficient BC = (g1^2 + 1) / (g2 + 3 (n-1)^2 / ((n-2)(n-3))) (g1 skewness, g2 excess
kurtosis; BC > 5/9 = 0.555 suggests bimodality), and correlate BC with the state's (null - measured) midpoint gap.
    python scripts/exp38/modality_check.py <task> [...]"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from null_summary import EXEC, K, ROOT, measured, midpoint, null_open_fraction  # noqa: E402


def bimodality(p):
    n = len(p)
    z = (p - p.mean()) / p.std()
    g1, g2 = (z ** 3).mean(), (z ** 4).mean() - 3
    return (g1 ** 2 + 1) / (g2 + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def main(tasks):
    for task in tasks:
        meas = measured(task)
        bc, gap = [], []
        for f in sorted(glob.glob(os.path.join(ROOT, f"k0null_{task}", "k0_*.npy"))):
            seed, chunk = map(int, os.path.basename(f)[3:-4].split("_"))
            x = np.load(f).astype(np.float64)[:, :EXEC].reshape(len(np.load(f)), -1)
            x = x - x.mean(0)
            lam, vec = np.linalg.eigh(np.cov(x.T))
            b = bimodality(x @ vec[:, -1])
            bc.append(b)
            if (seed, chunk) in meas:
                gap.append((b, midpoint(null_open_fraction(lam[::-1], K)) - midpoint(meas[(seed, chunk)])))
        bc = np.array(bc)
        g = np.array(gap)
        ok = np.isfinite(g).all(1)
        r = np.corrcoef(g[ok, 0], g[ok, 1])[0, 1] if ok.sum() > 2 else float("nan")
        print(f"{task}: {len(bc)} states, BC median {np.median(bc):.3f}, share BC > .555: {(bc > 5 / 9).mean():.2f}, "
              f"corr(BC, null - measured midpoint) {r:+.2f} (n {ok.sum()})")


if __name__ == "__main__":
    main(sys.argv[1:])

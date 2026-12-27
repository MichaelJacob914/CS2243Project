"""Is the best-of-8 half-gain point biased EARLY at small sample sizes?

It is a first-crossing statistic: the first k where the mean gain curve falls below half its k=0 value. Noise in
the curve can trigger a spurious early crossing, which would bias the estimate low when n is small -- and every
A10 and A11 cell at n = 50 would then read earlier than the truth.

Test it without new compute: take the one cell measured at n = 200 (SD3.5 512 px), subsample it down to smaller n
many times, and compare the distribution of the estimate with the full-sample value.
"""
import random
import sys

from bench_tables import E32
from half_gain_bootstrap import half_of, per_item_gains

D = f"{E32}/a11/a11_sd35_pickscore_res512"
K, B = 20, 2000


def main():
    rng = random.Random(0)
    gains = per_item_gains(D, "pickscore", "r_pickscore")
    items = sorted(gains)
    full = half_of(items, gains) / K
    print(f"SD3.5 512 px, n = {len(items)}: full-sample half-gain f = {full:.3f}")
    print(f"{'n':>5} {'median':>8} {'mean':>8} {'bias':>8} {'5th':>7} {'95th':>7}")
    for n in (25, 50, 100, 150):
        draws = []
        for _ in range(B):
            h = half_of(rng.sample(items, n), gains)
            if h is not None:
                draws.append(h / K)
        draws.sort()
        med = draws[len(draws) // 2]
        mean = sum(draws) / len(draws)
        print(f"{n:>5} {med:>8.3f} {mean:>8.3f} {mean - full:>+8.3f} "
              f"{draws[int(.05 * len(draws))]:>7.3f} {draws[int(.95 * len(draws))]:>7.3f}")


if __name__ == "__main__":
    sys.exit(main())

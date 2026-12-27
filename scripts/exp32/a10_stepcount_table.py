"""A10: does the steering window sit at a fixed chain FRACTION when the sampling step count K changes?

Two cells (a latent preference reward and a pixel inverse problem) at K = 10, 20 and 50, with the k grid placed
at the same chain fractions at every K (run_bench.grids_for_K). Reports, in fractions k/K: the best-of-8 peak
and its half-gain point, and the best single guidance step at relative strength .15.
Shared reader and printer: bench_tables.py.
"""
import sys

from bench_tables import E32, report

# cell -> (task, metric, {K: results directory})
CELLS = {
    "dit_pickscore": ("pickscore", "r_pickscore", {
        10: f"{E32}/a10/a10_dit_pickscore_K10",
        20: f"{E32}/runs/dit_t2i",
        50: f"{E32}/a10/a10_dit_pickscore_K50",
    }),
    "adm_sr4": ("sr4", "psnr", {
        10: f"{E32}/a10/a10_adm_sr4_K10",
        20: f"{E32}/runs/adm_inverse",
        50: f"{E32}/a10/a10_adm_sr4_K50",
    }),
}


def main():
    report(CELLS, axis_name="K", K_of=lambda K: K)


if __name__ == "__main__":
    sys.exit(main())

"""A11: does the steering window sit at a fixed chain FRACTION when the STATE DIMENSION changes?

SD3.5-Medium with PickScore at three generation resolutions, same checkpoint, same K = 20 schedule (the
scheduler's timestep shift is held at its 512 px default, so only the dimension moves), same DrawBench prompts.
The latent is 16 x (res/8)^2, so 512 / 768 / 1024 px = 65,536 / 147,456 / 262,144 dimensions.
Shared reader and printer: bench_tables.py.
"""
import sys

from bench_tables import E32, report

K = 20
# resolution px -> results directory. All three cells are matched: same reduced grid, same n. The original
# benchmark run at 512 px (runs/sd35_t2i, n = 100, full grid) is a cross-check, not the reference.
CELLS = {
    "sd35_pickscore": ("pickscore", "r_pickscore", {
        512: f"{E32}/a11/a11_sd35_pickscore_res512",
        768: f"{E32}/a11/a11_sd35_pickscore_res768",
        1024: f"{E32}/a11/a11_sd35_pickscore_res1024",
    }),
}


def main():
    print(f"latent dimension: " + ", ".join(f"{r} px = {16 * (r // 8) ** 2:,}" for r in (512, 768, 1024)))
    report(CELLS, axis_name="res px", K_of=lambda res: K)


if __name__ == "__main__":
    sys.exit(main())

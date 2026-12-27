"""A12: does the steering window move when the model's CONDITIONING is removed?

ADM at 256 px, class-conditional (`adm`) against the unconditional checkpoint (`admu`) of the same release, on
the same five tasks, the same K = 20 schedule, the same k grid, the same items and the same rewards. The only
difference between the two columns is whether the denoiser sees an ImageNet class label.

This is the conditioning axis of the same question A10 asked of the step count and A11 of the state dimension:
if the window is a property of the chain, the half-gain fraction should move little; if it is a property of how
early the *conditioning* pins the sample down, removing the condition should push the window later, because an
unconditional chain has more left to decide further along.

No new compute: both runs are from the original exp32 benchmark. Shared reader and printer: bench_tables.py.
"""
import sys

from bench_tables import E32, report

K = 20
COND, UNCOND = "class-cond", "uncond"
INV, T2I = f"{E32}/runs/adm_inverse", f"{E32}/runs/adm_t2i"
INV_U, T2I_U = f"{E32}/runs/admu_inverse", f"{E32}/runs/admu_t2i"

# cell -> (task, metric, {conditioning: results directory})
CELLS = {
    "adm_sr4": ("sr4", "psnr", {COND: INV, UNCOND: INV_U}),
    "adm_deblur": ("deblur", "psnr", {COND: INV, UNCOND: INV_U}),
    "adm_box": ("box", "psnr", {COND: INV, UNCOND: INV_U}),
    "adm_pickscore": ("pickscore", "r_pickscore", {COND: T2I, UNCOND: T2I_U}),
    "adm_aesthetic": ("aesthetic", "r_aesthetic", {COND: T2I, UNCOND: T2I_U}),
}


def main():
    report(CELLS, axis_name="cond", K_of=lambda _: K)


if __name__ == "__main__":
    sys.exit(main())

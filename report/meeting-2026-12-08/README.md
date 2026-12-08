# Meeting page 2026-12-08

Open `index.html` in a browser; the videos and figures load from `videos/` and `figs/` beside it (11 MB total).
Copy the whole folder to a laptop, e.g. `scp -r <cluster>:~/steering-timing-poc-20261021/adsrl_window/report/meeting-2026-12-08 .`

Rebuild:
- Avoid videos: `scripts/demo/slurm/avoid_demo.sbatch` (replays logged episodes exactly; `RENDER_ONLY=1` re-renders).
- LIBERO videos: `scripts/demo/libero_demo.py` via `scripts/exp19/slurm/pi05_pack.sbatch` with `CMDS_FILE=logs/demo/libero_demo.txt`.
- Figures: copied from `figures/exp21`, `figures/exp24`, `figures/exp26`.

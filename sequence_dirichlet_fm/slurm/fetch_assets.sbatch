#!/bin/bash
#SBATCH --job-name=dfm_fetch
#SBATCH --account=hankyang_lab
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Public assets of Dirichlet Flow Matching (Stark et al., ICML 2024) for the Fly Brain enhancer experiments.
#   sbatch sequence_dirichlet_fm/slurm/fetch_assets.sbatch        (from the repository root)
# 1. workdir.zip (1.2 GB, all released checkpoints): kept as downloaded, only the DNA_* and cls* folders unpacked.
# 2. Zenodo 10184648 (one 26 GB tar.gz): we need one pickle from it (DeepFlyBrain_data.pkl). The archive is read
#    as a stream in order and the download stops as soon as that file has been saved; nothing else is kept.
# Both hosts deliver about 0.3-0.8 MB/s per connection from here (measured 2026-12-09; other hosts 90 MB/s), so
# the files are fetched as byte ranges over several connections (8 for S3, 16 for Zenodo, 64 MB per range,
# about 5 requests per minute). Nothing is unpacked with its archive timestamp (unzip -DD; own copy loop).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
DFM=$DATA_ROOT/dfm
mkdir -p "$DFM/dl" "$DFM/workdir" "$DFM/data"
CH=$((64 * 1024 * 1024))
rc=0

fetch_part() {   # fetch_part <index>; uses URL SIZE CH PARTS
    local i=$1 a b f n
    a=$((i * CH)); b=$((a + CH - 1)); [ "$b" -ge "$SIZE" ] && b=$((SIZE - 1))
    f=$PARTS/part_$(printf %05d "$i")
    [ -f "$f" ] && return 0
    for n in $(seq 1 40); do
        if curl -sSL --fail --connect-timeout 30 --max-time 3000 -r "$a-$b" -o "$f.tmp" "$URL" \
           && [ "$(stat -c %s "$f.tmp")" = "$((b - a + 1))" ]; then
            mv "$f.tmp" "$f"; return 0
        fi
        sleep 15
    done
    echo "part $i failed" >&2; return 1
}
export -f fetch_part
export CH

start_pool() {   # start_pool <url> <size> <parts dir> <connections>
    export URL=$1 SIZE=$2 PARTS=$3
    mkdir -p "$PARTS"
    NPARTS=$(( (SIZE + CH - 1) / CH ))
    seq 0 $((NPARTS - 1)) | xargs -P "$4" -I{} bash -c 'fetch_part {}' &
    POOL=$!
}

in_order() {     # print the parts in order as they arrive, deleting each after it has been passed on
    local i f
    for i in $(seq 0 $((NPARTS - 1))); do
        f=$PARTS/part_$(printf %05d "$i")
        while [ ! -f "$f" ]; do
            kill -0 "$POOL" 2>/dev/null || { [ -f "$f" ] || { echo "pool ended without part $i" >&2; return 1; }; }
            sleep 5
        done
        cat "$f" || return 0          # the reader closed the stream: it has what it needs
        rm -f "$f"
    done
}

stop_pool() {
    kill "$POOL" 2>/dev/null
    pkill -u "$USER" -f "fetch_part" 2>/dev/null
    pkill -u "$USER" -f "curl -sSL --fail --connect-timeout 30" 2>/dev/null
    wait "$POOL" 2>/dev/null
    rm -rf "$PARTS"
}

# ---- 1. checkpoints ----
WSIZE=1195451792
if [ ! -f "$DFM/dl/workdir.zip" ] || [ "$(stat -c %s "$DFM/dl/workdir.zip")" != "$WSIZE" ]; then
    rm -f "$DFM/dl/workdir.zip" "$DFM/dl/workdir.zip.part"
    start_pool https://publbuck.s3.us-east-2.amazonaws.com/workdir.zip "$WSIZE" "$DFM/dl/workdir_parts" 8
    in_order > "$DFM/dl/workdir.zip.part"
    stop_pool
    [ "$(stat -c %s "$DFM/dl/workdir.zip.part")" = "$WSIZE" ] && mv "$DFM/dl/workdir.zip.part" "$DFM/dl/workdir.zip" || rc=1
fi
ls -l "$DFM/dl/"
if [ -f "$DFM/dl/workdir.zip" ]; then
    unzip -l "$DFM/dl/workdir.zip" > "$DFM/dl/workdir_listing.txt" || rc=1
    tail -1 "$DFM/dl/workdir_listing.txt"
    unzip -DD -o -q "$DFM/dl/workdir.zip" '*DNA_*' '*cls*' -d "$DFM" \
        || echo "unzip returned $? (patterns without a match are reported here)"
    du -sh "$DFM/workdir"; ls "$DFM/workdir"
fi
echo "WORKDIR_DONE rc=$rc $(date +%T)"

# ---- 2. Fly Brain data ----
if [ ! -f "$DFM/data/DeepFlyBrain_data.pkl" ]; then
    start_pool "https://zenodo.org/records/10184648/files/Taskiran_et_al_code_models_data.tar.gz?download=1" \
        26046234555 "$DFM/dl/zenodo_parts" 16
    in_order | python3 -I sequence_dirichlet_fm/slurm/fetch_member.py "$DFM/data" DeepFlyBrain_data.pkl
    st=("${PIPESTATUS[@]}")
    stop_pool
    echo "stream ${st[0]}, extract ${st[1]}"
    [ "${st[1]}" = 0 ] || rc=1
fi
ls -l "$DFM/data"
echo "DATA_DONE rc=$rc $(date +%T)"
echo "exit $rc"
exit $rc

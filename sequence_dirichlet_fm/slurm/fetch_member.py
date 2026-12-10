"""Read a .tar.gz stream on stdin and save the members whose base names are listed, then stop reading.

The Zenodo archive is 26 GB and we need one 1-2 GB pickle from it, so nothing else is written to disk.
Members are copied to <out_dir>/<base name> (the archive's own paths are not used).

    curl -sL <url> | python3 -I fetch_member.py <out_dir> DeepFlyBrain_data.pkl [more base names]
"""
import os
import shutil
import sys
import tarfile

out_dir, wanted = sys.argv[1], set(sys.argv[2:])
os.makedirs(out_dir, exist_ok=True)
seen = 0
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tar:
    for m in tar:
        seen += 1
        if seen <= 40 or seen % 2000 == 0:
            print(f"member {seen}: {m.name} ({m.size} B)", flush=True)
        base = os.path.basename(m.name)
        if m.isfile() and base in wanted:
            dst = os.path.join(out_dir, base)
            with tar.extractfile(m) as src, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(src, f, 16 << 20)
            os.replace(dst + ".part", dst)
            print(f"saved {m.name} -> {dst} ({os.path.getsize(dst)} B)", flush=True)
            wanted.discard(base)
            if not wanted:
                break
print("missing:", sorted(wanted), "members read:", seen, flush=True)
sys.exit(1 if wanted else 0)
